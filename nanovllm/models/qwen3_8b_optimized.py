import torch
from torch import nn
import torch.distributed as dist
from transformers import Qwen3Config

from nanovllm.layers.activation import SiluAndMul
from nanovllm.layers.attention import Attention
from nanovllm.layers.layernorm import RMSNorm
from nanovllm.layers.quantization import Qwen3QuantizedLinear
from nanovllm.layers.rotary_embedding import get_rope
from nanovllm.layers.embed_head import VocabParallelEmbedding, ParallelLMHead


# Qwen3 8B Constants - Hardcoded for maximum performance
class Qwen3_8B_Constants:
    HIDDEN_SIZE = 4096
    INTERMEDIATE_SIZE = 22016
    NUM_ATTENTION_HEADS = 32
    NUM_KEY_VALUE_HEADS = 32  # Full attention for 8B
    NUM_HIDDEN_LAYERS = 32
    HEAD_DIM = 128  # HIDDEN_SIZE // NUM_ATTENTION_HEADS
    MAX_POSITION_EMBEDDINGS = 131072
    VOCAB_SIZE = 152064
    RMS_NORM_EPS = 1e-6
    ROPE_THETA = 1000000.0


class OptimizedQwen3Attention(nn.Module):
    """Qwen3 8B optimized attention with hardcoded dimensions"""

    def __init__(self, use_quantization: bool = True):
        super().__init__()

        # Hardcoded for Qwen3 8B
        self.hidden_size = Qwen3_8B_Constants.HIDDEN_SIZE
        self.num_heads = Qwen3_8B_Constants.NUM_ATTENTION_HEADS
        self.num_kv_heads = Qwen3_8B_Constants.NUM_KEY_VALUE_HEADS
        self.head_dim = Qwen3_8B_Constants.HEAD_DIM
        self.scaling = self.head_dim ** -0.5

        # Use quantized linear layers for massive speedup
        linear_cls = Qwen3QuantizedLinear if use_quantization else nn.Linear

        # QKV projection - optimized layout for 8B model
        self.qkv_proj = linear_cls(
            self.hidden_size,
            (self.num_heads + 2 * self.num_kv_heads) * self.head_dim,
            bias=False
        )

        self.o_proj = linear_cls(
            self.hidden_size,
            self.hidden_size,
            bias=False
        )

        # Pre-computed sizes for splitting
        self.q_size = self.num_heads * self.head_dim  # 32 * 128 = 4096
        self.kv_size = self.num_kv_heads * self.head_dim  # 32 * 128 = 4096

        # RoPE with Qwen3 8B specific parameters
        self.rotary_emb = get_rope(
            self.head_dim,
            rotary_dim=self.head_dim,
            max_position=Qwen3_8B_Constants.MAX_POSITION_EMBEDDINGS,
            base=Qwen3_8B_Constants.ROPE_THETA,
        )

        # Optimized attention mechanism
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            self.num_kv_heads,
        )

        # Q/K normalization
        self.q_norm = RMSNorm(self.head_dim, eps=Qwen3_8B_Constants.RMS_NORM_EPS)
        self.k_norm = RMSNorm(self.head_dim, eps=Qwen3_8B_Constants.RMS_NORM_EPS)

    @torch.compile
    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        qkv = self.qkv_proj(hidden_states)

        # Split QKV with hardcoded sizes for better performance
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)

        # Reshape with compile-time known dimensions
        q = self.q_norm(q.view(-1, 32, 128))  # Hardcoded: 32 heads, 128 head_dim
        k = self.k_norm(k.view(-1, 32, 128))
        v = v.view(-1, 32, 128)

        q, k = self.rotary_emb(positions, q, k)
        o = self.attn(q, k, v)

        # Flatten and project output
        output = self.o_proj(o.flatten(1, -1))
        return output


class OptimizedQwen3MLP(nn.Module):
    """Qwen3 8B optimized MLP with hardcoded dimensions"""

    def __init__(self, use_quantization: bool = True):
        super().__init__()

        linear_cls = Qwen3QuantizedLinear if use_quantization else nn.Linear

        # Gate and up projections fused - hardcoded sizes
        self.gate_up_proj = linear_cls(
            Qwen3_8B_Constants.HIDDEN_SIZE,  # 4096
            Qwen3_8B_Constants.INTERMEDIATE_SIZE * 2,  # 22016 * 2 = 44032
            bias=False,
        )

        self.down_proj = linear_cls(
            Qwen3_8B_Constants.INTERMEDIATE_SIZE,  # 22016
            Qwen3_8B_Constants.HIDDEN_SIZE,  # 4096
            bias=False,
        )

        self.act_fn = SiluAndMul()

    @torch.compile
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up = self.gate_up_proj(x)
        x = self.act_fn(gate_up)
        x = self.down_proj(x)
        return x


class OptimizedQwen3DecoderLayer(nn.Module):
    """Qwen3 8B optimized decoder layer"""

    def __init__(self, use_quantization: bool = True):
        super().__init__()

        self.self_attn = OptimizedQwen3Attention(use_quantization)
        self.mlp = OptimizedQwen3MLP(use_quantization)

        # Layer normalization with hardcoded size
        self.input_layernorm = RMSNorm(
            Qwen3_8B_Constants.HIDDEN_SIZE,
            eps=Qwen3_8B_Constants.RMS_NORM_EPS
        )
        self.post_attention_layernorm = RMSNorm(
            Qwen3_8B_Constants.HIDDEN_SIZE,
            eps=Qwen3_8B_Constants.RMS_NORM_EPS
        )

    @torch.compile
    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            hidden_states, residual = self.input_layernorm(hidden_states), hidden_states
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)

        hidden_states = self.self_attn(positions, hidden_states)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)

        return hidden_states, residual


class OptimizedQwen3Model(nn.Module):
    """Qwen3 8B optimized model with hardcoded layer count"""

    def __init__(self, use_quantization: bool = True):
        super().__init__()

        self.embed_tokens = VocabParallelEmbedding(
            Qwen3_8B_Constants.VOCAB_SIZE,
            Qwen3_8B_Constants.HIDDEN_SIZE
        )

        # Pre-allocate all 32 layers for Qwen3 8B
        self.layers = nn.ModuleList([
            OptimizedQwen3DecoderLayer(use_quantization)
            for _ in range(Qwen3_8B_Constants.NUM_HIDDEN_LAYERS)
        ])

        self.norm = RMSNorm(
            Qwen3_8B_Constants.HIDDEN_SIZE,
            eps=Qwen3_8B_Constants.RMS_NORM_EPS
        )

    @torch.compile
    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)
        residual = None

        # Unroll layer loop for potential optimization
        for layer in self.layers:
            hidden_states, residual = layer(positions, hidden_states, residual)

        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states


class OptimizedQwen3ForCausalLM(nn.Module):
    """Optimized Qwen3 8B for maximum inference speed"""

    packed_modules_mapping = {
        "q_proj": ("qkv_proj", "q"),
        "k_proj": ("qkv_proj", "k"),
        "v_proj": ("qkv_proj", "v"),
        "gate_proj": ("gate_up_proj", 0),
        "up_proj": ("gate_up_proj", 1),
    }

    def __init__(self, config: Qwen3Config = None, use_quantization: bool = True):
        super().__init__()

        # Validate that this is indeed Qwen3 8B
        if config is not None:
            assert config.hidden_size == Qwen3_8B_Constants.HIDDEN_SIZE, "This optimized model is only for Qwen3 8B"
            assert config.num_hidden_layers == Qwen3_8B_Constants.NUM_HIDDEN_LAYERS, "Wrong layer count for Qwen3 8B"

        self.model = OptimizedQwen3Model(use_quantization)
        self.lm_head = ParallelLMHead(
            Qwen3_8B_Constants.VOCAB_SIZE,
            Qwen3_8B_Constants.HIDDEN_SIZE
        )

        # Tie embeddings if specified
        if config and config.tie_word_embeddings:
            self.lm_head.weight.data = self.model.embed_tokens.weight.data

    @torch.compile
    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids, positions)

    @torch.compile
    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden_states)

    def quantize_model(self):
        """Convert the model to use INT8 quantization"""
        for name, module in self.named_modules():
            if isinstance(module, Qwen3QuantizedLinear):
                # Find the corresponding FP16 weight and quantize it
                if hasattr(module, 'weight') and module.weight.dtype == torch.float16:
                    module.quantize_weight(module.weight.data)
                    print(f"Quantized layer: {name}")

    def get_memory_footprint(self) -> dict:
        """Get memory usage statistics for the optimized model"""
        total_params = sum(p.numel() for p in self.parameters())
        quantized_params = sum(
            p.numel() for p in self.parameters()
            if p.dtype == torch.int8
        )

        return {
            "total_parameters": total_params,
            "quantized_parameters": quantized_params,
            "memory_reduction": f"{quantized_params / total_params * 100:.1f}%",
            "estimated_memory_gb": total_params * 2 / (1024**3),  # FP16 baseline
            "optimized_memory_gb": (total_params - quantized_params) * 2 / (1024**3) + quantized_params / (1024**3),
        }