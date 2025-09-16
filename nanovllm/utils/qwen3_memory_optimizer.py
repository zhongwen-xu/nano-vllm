import torch
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class Qwen3MemoryConfig:
    """Memory configuration optimized for Qwen3 8B"""
    # Model constants
    HIDDEN_SIZE = 4096
    INTERMEDIATE_SIZE = 22016
    NUM_HEADS = 32
    HEAD_DIM = 128
    NUM_LAYERS = 32

    # Optimized block sizes for Qwen3 8B
    KV_CACHE_BLOCK_SIZE = 512  # Optimized for head_dim=128
    ATTENTION_BLOCK_SIZE = 64   # For attention computation
    MLP_BLOCK_SIZE = 128       # For MLP computation

    # Memory alignment (critical for performance)
    MEMORY_ALIGNMENT = 512     # 512-byte alignment for optimal memory access
    TENSOR_CORE_ALIGNMENT = 16 # For tensor core utilization


class Qwen3MemoryPool:
    """Optimized memory pool for Qwen3 8B specific tensor shapes"""

    def __init__(self, max_batch_size: int = 32, max_seq_len: int = 4096, device: str = "cuda"):
        self.max_batch_size = max_batch_size
        self.max_seq_len = max_seq_len
        self.device = device
        self.config = Qwen3MemoryConfig()

        # Pre-allocated tensor pools
        self.tensor_pools: Dict[str, List[torch.Tensor]] = {}
        self.pool_usage: Dict[str, int] = {}

        self._initialize_pools()

    def _initialize_pools(self):
        """Pre-allocate commonly used tensor shapes for Qwen3 8B"""
        common_shapes = {
            # Attention intermediates
            "qkv_proj": (self.max_batch_size * self.max_seq_len,
                        self.config.HIDDEN_SIZE * 3),
            "attention_scores": (self.max_batch_size, self.config.NUM_HEADS,
                               self.max_seq_len, self.max_seq_len),
            "attention_output": (self.max_batch_size * self.max_seq_len,
                               self.config.HIDDEN_SIZE),

            # MLP intermediates
            "mlp_gate_up": (self.max_batch_size * self.max_seq_len,
                           self.config.INTERMEDIATE_SIZE * 2),
            "mlp_intermediate": (self.max_batch_size * self.max_seq_len,
                               self.config.INTERMEDIATE_SIZE),

            # Hidden states
            "hidden_states": (self.max_batch_size * self.max_seq_len,
                            self.config.HIDDEN_SIZE),
            "residual": (self.max_batch_size * self.max_seq_len,
                        self.config.HIDDEN_SIZE),

            # KV Cache blocks
            "kv_cache_block": (self.config.KV_CACHE_BLOCK_SIZE,
                              self.config.NUM_HEADS, self.config.HEAD_DIM),
        }

        # Pre-allocate pools for each shape
        for name, shape in common_shapes.items():
            pool_size = 8  # Keep 8 pre-allocated tensors per shape
            self.tensor_pools[name] = []

            for _ in range(pool_size):
                tensor = torch.empty(shape, device=self.device, dtype=torch.float16)
                # Align memory for optimal access
                if tensor.numel() * 2 % self.config.MEMORY_ALIGNMENT == 0:
                    self.tensor_pools[name].append(tensor)

            self.pool_usage[name] = 0

    def get_tensor(self, shape: Tuple[int, ...], dtype: torch.dtype = torch.float16) -> torch.Tensor:
        """Get optimally aligned tensor from pool or allocate new one"""
        # Try to find matching tensor in pools
        for pool_name, tensors in self.tensor_pools.items():
            if self.pool_usage[pool_name] < len(tensors):
                tensor = tensors[self.pool_usage[pool_name]]
                if tensor.shape == shape and tensor.dtype == dtype:
                    self.pool_usage[pool_name] += 1
                    return tensor

        # Allocate new aligned tensor
        tensor = torch.empty(shape, device=self.device, dtype=dtype)
        return self._align_tensor(tensor)

    def _align_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        """Ensure tensor is optimally aligned for memory access"""
        # Check if tensor is already properly aligned
        if tensor.data_ptr() % self.config.MEMORY_ALIGNMENT == 0:
            return tensor

        # Reallocate with proper alignment
        numel = tensor.numel()
        aligned_size = ((numel * tensor.element_size()) + self.config.MEMORY_ALIGNMENT - 1) // self.config.MEMORY_ALIGNMENT * self.config.MEMORY_ALIGNMENT
        aligned_tensor = torch.empty(aligned_size // tensor.element_size(),
                                   device=tensor.device, dtype=tensor.dtype)
        return aligned_tensor[:numel].view(tensor.shape)

    def reset_pools(self):
        """Reset pool usage counters"""
        for name in self.pool_usage:
            self.pool_usage[name] = 0


class Qwen3KVCacheManager:
    """Optimized KV cache manager for Qwen3 8B"""

    def __init__(self, max_blocks: int, block_size: int = 512, device: str = "cuda"):
        self.max_blocks = max_blocks
        self.block_size = block_size
        self.device = device
        self.config = Qwen3MemoryConfig()

        # Pre-allocate KV cache with optimal layout
        self.k_cache = torch.empty(
            max_blocks, block_size, self.config.NUM_HEADS, self.config.HEAD_DIM,
            device=device, dtype=torch.float16
        )
        self.v_cache = torch.empty(
            max_blocks, block_size, self.config.NUM_HEADS, self.config.HEAD_DIM,
            device=device, dtype=torch.float16
        )

        # Block management
        self.free_blocks = list(range(max_blocks))
        self.allocated_blocks: Dict[int, List[int]] = {}  # seq_id -> block_ids

        # Optimize memory layout for Qwen3 8B
        self._optimize_cache_layout()

    def _optimize_cache_layout(self):
        """Optimize KV cache memory layout for Qwen3 8B access patterns"""
        # Ensure cache tensors are contiguous and aligned
        self.k_cache = self.k_cache.contiguous()
        self.v_cache = self.v_cache.contiguous()

        # Pre-touch memory pages to avoid page faults during inference
        self.k_cache.zero_()
        self.v_cache.zero_()
        torch.cuda.synchronize()

    def allocate_blocks(self, seq_id: int, num_blocks: int) -> List[int]:
        """Allocate contiguous blocks for better cache performance"""
        if len(self.free_blocks) < num_blocks:
            raise RuntimeError("Not enough free blocks")

        # Try to allocate contiguous blocks for better memory access
        allocated = []
        for i in range(len(self.free_blocks) - num_blocks + 1):
            candidate_blocks = self.free_blocks[i:i + num_blocks]
            if candidate_blocks == list(range(candidate_blocks[0], candidate_blocks[-1] + 1)):
                # Found contiguous blocks
                allocated = candidate_blocks
                for block_id in allocated:
                    self.free_blocks.remove(block_id)
                break

        if not allocated:
            # Fall back to non-contiguous allocation
            allocated = self.free_blocks[:num_blocks]
            for block_id in allocated:
                self.free_blocks.remove(block_id)

        self.allocated_blocks[seq_id] = allocated
        return allocated

    def free_blocks(self, seq_id: int):
        """Free blocks allocated to a sequence"""
        if seq_id in self.allocated_blocks:
            blocks = self.allocated_blocks.pop(seq_id)
            self.free_blocks.extend(blocks)
            self.free_blocks.sort()  # Keep free blocks sorted for contiguous allocation


class Qwen3WeightLayout:
    """Optimized weight layout for Qwen3 8B"""

    @staticmethod
    def optimize_qkv_layout(qkv_weight: torch.Tensor) -> torch.Tensor:
        """Optimize QKV weight layout for better memory access"""
        # Qwen3 8B: 32 heads, 128 head_dim
        hidden_size = 4096
        num_heads = 32
        head_dim = 128

        # Reshape to separate Q, K, V for better access patterns
        q_size = num_heads * head_dim
        kv_size = num_heads * head_dim  # Full attention, not GQA

        q_weight = qkv_weight[:q_size]
        k_weight = qkv_weight[q_size:q_size + kv_size]
        v_weight = qkv_weight[q_size + kv_size:]

        # Interleave Q, K, V by heads for better cache utilization
        optimized_weight = torch.empty_like(qkv_weight)
        for head in range(num_heads):
            head_start = head * head_dim
            head_end = (head + 1) * head_dim

            output_offset = head * (head_dim * 3)
            optimized_weight[output_offset:output_offset + head_dim] = q_weight[head_start:head_end]
            optimized_weight[output_offset + head_dim:output_offset + 2 * head_dim] = k_weight[head_start:head_end]
            optimized_weight[output_offset + 2 * head_dim:output_offset + 3 * head_dim] = v_weight[head_start:head_end]

        return optimized_weight.contiguous()

    @staticmethod
    def optimize_mlp_layout(gate_weight: torch.Tensor, up_weight: torch.Tensor) -> torch.Tensor:
        """Optimize MLP gate/up weight layout for fused operations"""
        # Interleave gate and up weights for better memory access in fused kernels
        intermediate_size = 22016
        hidden_size = 4096

        fused_weight = torch.empty(intermediate_size * 2, hidden_size,
                                 device=gate_weight.device, dtype=gate_weight.dtype)

        # Interleave gate and up weights
        fused_weight[0::2] = gate_weight
        fused_weight[1::2] = up_weight

        return fused_weight.contiguous()


class Qwen3MemoryOptimizer:
    """Main memory optimizer for Qwen3 8B"""

    def __init__(self, model, device: str = "cuda"):
        self.model = model
        self.device = device
        self.config = Qwen3MemoryConfig()

        # Initialize optimizers
        self.memory_pool = Qwen3MemoryPool(device=device)
        self.kv_cache_manager = None  # Initialized when needed

    def optimize_model_memory_layout(self):
        """Optimize the entire model's memory layout"""
        print("Optimizing Qwen3 8B memory layout...")

        # Optimize attention weights
        for layer_idx, layer in enumerate(self.model.model.layers):
            if hasattr(layer.self_attn, 'qkv_proj'):
                original_weight = layer.self_attn.qkv_proj.weight.data
                optimized_weight = Qwen3WeightLayout.optimize_qkv_layout(original_weight)
                layer.self_attn.qkv_proj.weight.data = optimized_weight
                print(f"Optimized attention weights for layer {layer_idx}")

            # Optimize MLP weights
            if hasattr(layer.mlp, 'gate_up_proj'):
                gate_weight = layer.mlp.gate_up_proj.weight.data[:22016]  # First half
                up_weight = layer.mlp.gate_up_proj.weight.data[22016:]   # Second half
                optimized_weight = Qwen3WeightLayout.optimize_mlp_layout(gate_weight, up_weight)
                layer.mlp.gate_up_proj.weight.data = optimized_weight
                print(f"Optimized MLP weights for layer {layer_idx}")

        # Optimize embedding and head weights
        if hasattr(self.model.model, 'embed_tokens'):
            self.model.model.embed_tokens.weight.data = self.model.model.embed_tokens.weight.data.contiguous()

        if hasattr(self.model, 'lm_head'):
            self.model.lm_head.weight.data = self.model.lm_head.weight.data.contiguous()

        print("Memory layout optimization completed!")

    def get_memory_stats(self) -> Dict:
        """Get comprehensive memory statistics"""
        if not torch.cuda.is_available():
            return {"error": "CUDA not available"}

        torch.cuda.synchronize()

        # Model memory
        model_memory = sum(p.numel() * p.element_size() for p in self.model.parameters())

        # GPU memory
        allocated = torch.cuda.memory_allocated()
        reserved = torch.cuda.memory_reserved()

        return {
            "model_memory_gb": model_memory / (1024**3),
            "gpu_allocated_gb": allocated / (1024**3),
            "gpu_reserved_gb": reserved / (1024**3),
            "memory_efficiency": allocated / reserved if reserved > 0 else 0,
            "estimated_inference_memory_gb": (model_memory + allocated) / (1024**3),
        }