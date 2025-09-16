import torch
import triton
import triton.language as tl
import torch.nn.functional as F


@triton.jit
def fused_qkv_norm_kernel(
    x_ptr, weight_ptr, bias_ptr,
    q_norm_weight_ptr, k_norm_weight_ptr,
    output_ptr,
    N, D, HEAD_DIM,
    NUM_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Fused QKV projection + Q/K normalization kernel for Qwen3 8B"""
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N

    # Load input
    x = tl.load(x_ptr + offsets * D, mask=mask[:, None], other=0.0)

    # QKV projection
    q_size = NUM_HEADS * HEAD_DIM
    kv_size = NUM_KV_HEADS * HEAD_DIM

    # Q projection and normalization
    q_weight = tl.load(weight_ptr + tl.arange(0, q_size)[:, None] * D + tl.arange(0, D)[None, :])
    q = tl.dot(x, tl.trans(q_weight))

    # Reshape Q for normalization: [N, NUM_HEADS, HEAD_DIM]
    q_reshaped = tl.reshape(q, (BLOCK_SIZE, NUM_HEADS, HEAD_DIM))

    # RMS normalization for Q
    for head in range(NUM_HEADS):
        q_head = q_reshaped[:, head, :]
        var = tl.sum(q_head * q_head, axis=1, keep_dims=True) / HEAD_DIM
        q_head = q_head * tl.rsqrt(var + EPS)
        q_norm_weight = tl.load(q_norm_weight_ptr + tl.arange(0, HEAD_DIM))
        q_head = q_head * q_norm_weight[None, :]
        q_reshaped = tl.store(q_reshaped, q_head, (tl.arange(0, BLOCK_SIZE)[:, None], head, tl.arange(0, HEAD_DIM)[None, :]))

    # K projection and normalization (similar to Q)
    k_weight = tl.load(weight_ptr + (q_size + tl.arange(0, kv_size))[:, None] * D + tl.arange(0, D)[None, :])
    k = tl.dot(x, tl.trans(k_weight))
    k_reshaped = tl.reshape(k, (BLOCK_SIZE, NUM_KV_HEADS, HEAD_DIM))

    for head in range(NUM_KV_HEADS):
        k_head = k_reshaped[:, head, :]
        var = tl.sum(k_head * k_head, axis=1, keep_dims=True) / HEAD_DIM
        k_head = k_head * tl.rsqrt(var + EPS)
        k_norm_weight = tl.load(k_norm_weight_ptr + tl.arange(0, HEAD_DIM))
        k_head = k_head * k_norm_weight[None, :]
        k_reshaped = tl.store(k_reshaped, k_head, (tl.arange(0, BLOCK_SIZE)[:, None], head, tl.arange(0, HEAD_DIM)[None, :]))

    # V projection (no normalization)
    v_weight = tl.load(weight_ptr + (q_size + kv_size + tl.arange(0, kv_size))[:, None] * D + tl.arange(0, D)[None, :])
    v = tl.dot(x, tl.trans(v_weight))

    # Store results
    q_flat = tl.reshape(q_reshaped, (BLOCK_SIZE, NUM_HEADS * HEAD_DIM))
    output_offset = offsets * (q_size + 2 * kv_size)
    tl.store(output_ptr + output_offset + tl.arange(0, q_size)[None, :], q_flat, mask=mask[:, None])
    tl.store(output_ptr + output_offset + q_size + tl.arange(0, kv_size)[None, :], k, mask=mask[:, None])
    tl.store(output_ptr + output_offset + q_size + kv_size + tl.arange(0, kv_size)[None, :], v, mask=mask[:, None])


@triton.jit
def fused_gate_up_silu_kernel(
    x_ptr, gate_weight_ptr, up_weight_ptr, output_ptr,
    N, D, INTERMEDIATE_SIZE,
    BLOCK_SIZE: tl.constexpr,
):
    """Fused gate_up projection + SiLU activation for Qwen3 8B MLP"""
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N

    # Load input
    x = tl.load(x_ptr + offsets * D, mask=mask[:, None], other=0.0)

    # Gate projection
    gate_weight = tl.load(gate_weight_ptr + tl.arange(0, INTERMEDIATE_SIZE)[:, None] * D + tl.arange(0, D)[None, :])
    gate = tl.dot(x, tl.trans(gate_weight))

    # Up projection
    up_weight = tl.load(up_weight_ptr + tl.arange(0, INTERMEDIATE_SIZE)[:, None] * D + tl.arange(0, D)[None, :])
    up = tl.dot(x, tl.trans(up_weight))

    # SiLU activation: silu(gate) * up
    gate_silu = gate * tl.sigmoid(gate)
    result = gate_silu * up

    # Store result
    output_offset = offsets * INTERMEDIATE_SIZE
    tl.store(output_ptr + output_offset + tl.arange(0, INTERMEDIATE_SIZE)[None, :], result, mask=mask[:, None])


def fused_qkv_norm(
    x: torch.Tensor,
    qkv_weight: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    num_heads: int = 32,
    num_kv_heads: int = 32,
    head_dim: int = 128,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Fused QKV projection with Q/K normalization optimized for Qwen3 8B"""
    N, D = x.shape
    q_size = num_heads * head_dim
    kv_size = num_kv_heads * head_dim

    output = torch.empty(N, q_size + 2 * kv_size, device=x.device, dtype=x.dtype)

    grid = lambda meta: (triton.cdiv(N, meta['BLOCK_SIZE']),)
    fused_qkv_norm_kernel[grid](
        x, qkv_weight, None,  # No bias for Qwen3
        q_norm_weight, k_norm_weight,
        output,
        N, D, head_dim,
        NUM_HEADS=num_heads,
        NUM_KV_HEADS=num_kv_heads,
        EPS=eps,
        BLOCK_SIZE=64,
    )

    return output


def fused_gate_up_silu(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    up_weight: torch.Tensor,
    intermediate_size: int = 22016,
) -> torch.Tensor:
    """Fused gate_up projection + SiLU activation for Qwen3 8B"""
    N, D = x.shape

    output = torch.empty(N, intermediate_size, device=x.device, dtype=x.dtype)

    grid = lambda meta: (triton.cdiv(N, meta['BLOCK_SIZE']),)
    fused_gate_up_silu_kernel[grid](
        x, gate_weight, up_weight, output,
        N, D, intermediate_size,
        BLOCK_SIZE=64,
    )

    return output


@triton.jit
def fused_rms_residual_kernel(
    x_ptr, residual_ptr, weight_ptr, output_ptr, new_residual_ptr,
    N, D, eps: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Fused RMSNorm + residual addition kernel"""
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N

    # Load inputs
    x = tl.load(x_ptr + offsets * D, mask=mask[:, None], other=0.0)
    residual = tl.load(residual_ptr + offsets * D, mask=mask[:, None], other=0.0)
    weight = tl.load(weight_ptr + tl.arange(0, D))

    # Add residual
    x_plus_residual = x + residual

    # RMS normalization
    var = tl.sum(x_plus_residual * x_plus_residual, axis=1, keep_dims=True) / D
    normalized = x_plus_residual * tl.rsqrt(var + eps)
    output = normalized * weight[None, :]

    # Store results
    tl.store(output_ptr + offsets * D, output, mask=mask[:, None])
    tl.store(new_residual_ptr + offsets * D, x_plus_residual, mask=mask[:, None])


def fused_rms_residual(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused RMSNorm + residual addition"""
    N, D = x.shape

    output = torch.empty_like(x)
    new_residual = torch.empty_like(x)

    grid = lambda meta: (triton.cdiv(N, meta['BLOCK_SIZE']),)
    fused_rms_residual_kernel[grid](
        x, residual, weight, output, new_residual,
        N, D, eps,
        BLOCK_SIZE=128,
    )

    return output, new_residual


class FusedQwen3Attention(torch.nn.Module):
    """Qwen3 8B attention with fused QKV + normalization"""

    def __init__(self):
        super().__init__()
        self.hidden_size = 4096
        self.num_heads = 32
        self.num_kv_heads = 32
        self.head_dim = 128
        self.scaling = self.head_dim ** -0.5

        # Combined QKV weight
        self.qkv_weight = torch.nn.Parameter(torch.empty(
            (self.num_heads + 2 * self.num_kv_heads) * self.head_dim,
            self.hidden_size
        ))

        # Normalization weights
        self.q_norm_weight = torch.nn.Parameter(torch.ones(self.head_dim))
        self.k_norm_weight = torch.nn.Parameter(torch.ones(self.head_dim))

        # Output projection
        self.o_proj = torch.nn.Linear(self.hidden_size, self.hidden_size, bias=False)

    @torch.compile
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Fused QKV + normalization
        qkv = fused_qkv_norm(
            x, self.qkv_weight, self.q_norm_weight, self.k_norm_weight
        )

        # Split Q, K, V
        q_size = self.num_heads * self.head_dim
        kv_size = self.num_kv_heads * self.head_dim
        q, k, v = qkv.split([q_size, kv_size, kv_size], dim=-1)

        # Reshape for attention
        q = q.view(-1, self.num_heads, self.head_dim)
        k = k.view(-1, self.num_kv_heads, self.head_dim)
        v = v.view(-1, self.num_kv_heads, self.head_dim)

        # Flash attention (placeholder - would use actual flash attention)
        attn_output = F.scaled_dot_product_attention(q, k, v, scale=self.scaling)

        # Output projection
        output = self.o_proj(attn_output.flatten(1, -1))
        return output


class FusedQwen3MLP(torch.nn.Module):
    """Qwen3 8B MLP with fused gate_up + SiLU"""

    def __init__(self):
        super().__init__()
        self.hidden_size = 4096
        self.intermediate_size = 22016

        self.gate_weight = torch.nn.Parameter(torch.empty(self.intermediate_size, self.hidden_size))
        self.up_weight = torch.nn.Parameter(torch.empty(self.intermediate_size, self.hidden_size))
        self.down_proj = torch.nn.Linear(self.intermediate_size, self.hidden_size, bias=False)

    @torch.compile
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Fused gate_up + SiLU
        gate_up_output = fused_gate_up_silu(x, self.gate_weight, self.up_weight)

        # Down projection
        output = self.down_proj(gate_up_output)
        return output