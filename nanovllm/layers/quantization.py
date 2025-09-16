import torch
from torch import nn
import triton
import triton.language as tl


@triton.jit
def int8_matmul_kernel(
    a_ptr, b_ptr, c_ptr,
    scale_a_ptr, scale_b_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n

    offs_am = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % M
    offs_bn = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_K, other=0.0)
        b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_K, other=0.0)
        accumulator += tl.dot(a, b, allow_tf32=False)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    # Apply scales
    scale_a = tl.load(scale_a_ptr + offs_am)
    scale_b = tl.load(scale_b_ptr + offs_bn)
    c = accumulator * scale_a[:, None] * scale_b[None, :]

    offs_cm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    tl.store(c_ptrs, c, mask=c_mask)


def int8_matmul(a: torch.Tensor, b: torch.Tensor, scale_a: torch.Tensor, scale_b: torch.Tensor) -> torch.Tensor:
    """INT8 matrix multiplication with per-channel scaling"""
    assert a.dtype == torch.int8 and b.dtype == torch.int8
    M, K = a.shape
    K_, N = b.shape
    assert K == K_

    c = torch.empty((M, N), device=a.device, dtype=torch.float16)

    grid = lambda META: (triton.cdiv(M, META['BLOCK_M']) * triton.cdiv(N, META['BLOCK_N']), )
    int8_matmul_kernel[grid](
        a, b, c, scale_a, scale_b,
        M, N, K,
        a.stride(0), a.stride(1),
        b.stride(0), b.stride(1),
        c.stride(0), c.stride(1),
        BLOCK_M=64, BLOCK_N=64, BLOCK_K=32,
    )
    return c


class QuantizedLinear(nn.Module):
    """INT8 quantized linear layer optimized for Qwen3 8B"""

    def __init__(self, in_features: int, out_features: int, bias: bool = False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Store quantized weights and scales
        self.register_buffer('weight_int8', torch.empty(out_features, in_features, dtype=torch.int8))
        self.register_buffer('weight_scale', torch.empty(out_features, dtype=torch.float16))

        if bias:
            self.bias = nn.Parameter(torch.empty(out_features, dtype=torch.float16))
        else:
            self.register_parameter('bias', None)

        # Activation quantization parameters
        self.input_scale = nn.Parameter(torch.ones(1, dtype=torch.float16))

    def quantize_weight(self, weight: torch.Tensor):
        """Quantize FP16 weights to INT8 with per-channel scaling"""
        # Per-channel quantization for better accuracy
        weight_max = weight.abs().amax(dim=1, keepdim=True)
        scale = weight_max / 127.0
        weight_int8 = torch.clamp(torch.round(weight / scale), -128, 127).to(torch.int8)

        self.weight_int8.copy_(weight_int8)
        self.weight_scale.copy_(scale.squeeze())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Dynamic quantization of inputs
        x_max = x.abs().amax(dim=-1, keepdim=True)
        input_scale = x_max / 127.0
        x_int8 = torch.clamp(torch.round(x / input_scale), -128, 127).to(torch.int8)

        # INT8 matrix multiplication
        output = int8_matmul(
            x_int8.view(-1, self.in_features),
            self.weight_int8.t(),
            input_scale.view(-1),
            self.weight_scale
        )

        if self.bias is not None:
            output = output + self.bias

        return output.view(*x.shape[:-1], self.out_features)


class Qwen3QuantizedLinear(QuantizedLinear):
    """Optimized quantized linear for Qwen3 8B specific dimensions"""

    # Qwen3 8B specific dimensions for compile-time optimization
    HIDDEN_SIZE = 4096
    INTERMEDIATE_SIZE = 22016
    NUM_HEADS = 32
    HEAD_DIM = 128

    def __init__(self, in_features: int, out_features: int, bias: bool = False):
        super().__init__(in_features, out_features, bias)

        # Pre-allocate common tensor shapes for Qwen3 8B
        if (in_features, out_features) == (self.HIDDEN_SIZE, self.HIDDEN_SIZE):
            # Attention output projection
            self.tensor_shape_hint = "attn_out"
        elif (in_features, out_features) == (self.HIDDEN_SIZE, self.INTERMEDIATE_SIZE * 2):
            # MLP gate_up projection
            self.tensor_shape_hint = "mlp_gate_up"
        elif (in_features, out_features) == (self.INTERMEDIATE_SIZE, self.HIDDEN_SIZE):
            # MLP down projection
            self.tensor_shape_hint = "mlp_down"
        else:
            self.tensor_shape_hint = "general"

    @torch.compile
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x)