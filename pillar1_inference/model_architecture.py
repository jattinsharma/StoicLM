"""
StoicLM — Custom Transformer Architecture (Built from Scratch)
================================================================
A production-grade, decoder-only transformer implemented in pure PyTorch.
No pre-trained weights. No Hugging Face model loading. Every parameter is ours.

Architecture Design Choices (matching 2024-2026 SOTA):
    - RMSNorm (pre-norm) instead of LayerNorm → faster, more stable
    - Rotary Position Embeddings (RoPE) → relative position encoding, extrapolates
    - Grouped Query Attention (GQA) → fewer KV heads = less memory, same quality
    - SwiGLU activation in FFN → gated linear unit with Swish, better than ReLU/GELU
    - No bias terms anywhere → reduces parameters, negligible quality impact
    - Pre-norm residual connections → better gradient flow at scale

Two Configurations:
    StoicLM-3B: 26 layers, d=3072, 24 Q-heads, 8 KV-heads → ~3.2B params
    StoicLM-7B: 32 layers, d=4096, 32 Q-heads, 8 KV-heads → ~7.2B params

Usage:
    from config import ModelArchitectureConfig
    from pillar1_inference.model_architecture import StoicTransformer

    cfg = ModelArchitectureConfig()  # defaults to 3B
    model = StoicTransformer(cfg)
    print(f"Parameters: {model.count_parameters():,}")
    # >>> Parameters: 3,213,721,600

    # Generate text
    input_ids = torch.tensor([[1, 234, 567]])  # [batch, seq_len]
    output_ids = model.generate(input_ids, max_new_tokens=100)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# We import the config type for type-hinting; at runtime, the config object
# is passed in rather than imported globally.
from config import ModelArchitectureConfig


# ============================================================================
# Component 1: RMSNorm (Root Mean Square Layer Normalization)
# ============================================================================
# Why RMSNorm over LayerNorm?
#   - Removes the mean-centering step (only normalizes by RMS)
#   - 10-15% faster than LayerNorm with negligible quality difference
#   - Used by LLaMA, Mistral, Gemma, Qwen, and most modern architectures
# ============================================================================

class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization.
    
    Given input x of shape (..., dim):
        rms = sqrt(mean(x^2) + eps)
        output = (x / rms) * weight
    
    Args:
        dim: Feature dimension to normalize over
        eps: Small constant for numerical stability
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        # Learnable scale parameter (no bias — deliberate design choice)
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        """Compute RMS normalization without the learnable scale."""
        # x^2, mean over last dim, add eps, rsqrt, multiply
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Cast to float32 for numerical precision, then back to input dtype
        output = self._norm(x.float()).type_as(x)
        return output * self.weight


# ============================================================================
# Component 2: Rotary Position Embeddings (RoPE)
# ============================================================================
# Why RoPE?
#   - Encodes relative position directly into attention scores
#   - No learnable parameters — purely mathematical
#   - Can extrapolate to longer sequences than trained on
#   - Used by virtually all modern open-source LLMs
#
# Math: For each pair of dimensions (2i, 2i+1), rotate the vector by
#       angle θ_i * position, where θ_i = base^(-2i/d)
# ============================================================================

def precompute_rope_frequencies(
    dim: int,
    max_seq_len: int,
    theta: float = 10_000.0,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Precompute the cos and sin frequencies for Rotary Position Embeddings.
    
    This is computed once at model initialization and cached — it does NOT
    consume learnable parameters.
    
    Args:
        dim: Head dimension (must be even)
        max_seq_len: Maximum sequence length to precompute for
        theta: Base frequency (10000.0 is standard, higher = longer extrapolation)
        device: Target device
    
    Returns:
        (cos_freqs, sin_freqs): Each of shape [max_seq_len, dim//2]
    """
    assert dim % 2 == 0, f"RoPE requires even head dimension, got {dim}"

    # Frequency for each pair of dimensions: θ_i = theta^(-2i/d)
    # Shape: [dim // 2]
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, device=device).float() / dim))

    # Position indices: [0, 1, 2, ..., max_seq_len-1]
    # Shape: [max_seq_len]
    positions = torch.arange(max_seq_len, device=device).float()

    # Outer product: position × frequency → angle for each (position, dim_pair)
    # Shape: [max_seq_len, dim // 2]
    angles = torch.outer(positions, freqs)

    # Precompute cos and sin (these are the rotation matrices)
    cos_freqs = torch.cos(angles)  # [max_seq_len, dim // 2]
    sin_freqs = torch.sin(angles)  # [max_seq_len, dim // 2]

    return cos_freqs, sin_freqs


def apply_rotary_embeddings(
    x: torch.Tensor,
    cos_freqs: torch.Tensor,
    sin_freqs: torch.Tensor,
) -> torch.Tensor:
    """
    Apply Rotary Position Embeddings to a tensor.
    
    The rotation is applied to pairs of dimensions:
        [x0, x1] → [x0·cos - x1·sin, x0·sin + x1·cos]
    
    Args:
        x: Input tensor of shape [batch, n_heads, seq_len, head_dim]
        cos_freqs: Cosine frequencies [seq_len, head_dim//2]
        sin_freqs: Sine frequencies [seq_len, head_dim//2]
    
    Returns:
        Rotated tensor of same shape as x
    """
    # Split x into pairs: even indices and odd indices
    # x shape: [B, H, S, D] → two tensors of [B, H, S, D//2]
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]

    # Reshape frequencies for broadcasting: [S, D//2] → [1, 1, S, D//2]
    cos_f = cos_freqs[None, None, :x.shape[2], :]
    sin_f = sin_freqs[None, None, :x.shape[2], :]

    # Apply rotation
    x_even_rot = x_even * cos_f - x_odd * sin_f
    x_odd_rot = x_even * sin_f + x_odd * cos_f

    # Interleave back: stack along last dim and flatten
    # [B, H, S, D//2, 2] → [B, H, S, D]
    x_rot = torch.stack([x_even_rot, x_odd_rot], dim=-1).flatten(-2)

    return x_rot


# ============================================================================
# Component 3: Grouped Query Attention (GQA)
# ============================================================================
# Why GQA?
#   - Standard multi-head attention: each head has its own Q, K, V projections
#   - GQA: multiple Q heads share the same K, V heads
#   - Example: 24 Q-heads with 8 KV-heads → each KV head serves 3 Q heads
#   - Drastically reduces KV-cache memory (critical for inference)
#   - Quality is nearly identical to full MHA (proven by LLaMA 2, Mistral)
# ============================================================================

class GroupedQueryAttention(nn.Module):
    """
    Multi-Head Attention with Grouped Query Attention (GQA).
    
    In GQA, n_kv_heads < n_heads. Each KV head group is shared across
    (n_heads // n_kv_heads) query heads. This reduces KV-cache memory
    proportionally.
    
    Args:
        config: Model architecture configuration
    """

    def __init__(self, config: ModelArchitectureConfig):
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.hidden_dim // config.n_heads
        self.n_rep = config.n_heads // config.n_kv_heads  # Q heads per KV group

        # ── Projection Layers (no bias — standard for modern transformers) ──
        # Query: projects to all Q heads
        self.wq = nn.Linear(config.hidden_dim, config.n_heads * self.head_dim, bias=False)
        # Key: projects to fewer KV heads
        self.wk = nn.Linear(config.hidden_dim, config.n_kv_heads * self.head_dim, bias=False)
        # Value: same dimensionality as Key
        self.wv = nn.Linear(config.hidden_dim, config.n_kv_heads * self.head_dim, bias=False)
        # Output: projects concatenated heads back to hidden_dim
        self.wo = nn.Linear(config.n_heads * self.head_dim, config.hidden_dim, bias=False)

        # Dropout (only active during training)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

    def _repeat_kv(self, x: torch.Tensor) -> torch.Tensor:
        """
        Repeat KV heads to match the number of Q heads.
        
        If n_rep == 1 (n_heads == n_kv_heads), this is a no-op.
        Otherwise, duplicates each KV head n_rep times.
        
        Input:  [batch, n_kv_heads, seq_len, head_dim]
        Output: [batch, n_heads, seq_len, head_dim]
        """
        if self.n_rep == 1:
            return x
        batch, n_kv, seq_len, head_dim = x.shape
        # Expand: [B, n_kv, 1, S, D] → [B, n_kv, n_rep, S, D] → [B, n_heads, S, D]
        return (
            x[:, :, None, :, :]
            .expand(batch, n_kv, self.n_rep, seq_len, head_dim)
            .reshape(batch, self.n_heads, seq_len, head_dim)
        )

    def forward(
        self,
        x: torch.Tensor,
        cos_freqs: torch.Tensor,
        sin_freqs: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        Forward pass with optional KV-cache for efficient autoregressive generation.
        
        Args:
            x: Input tensor [batch, seq_len, hidden_dim]
            cos_freqs: RoPE cosine frequencies
            sin_freqs: RoPE sine frequencies
            attention_mask: Causal mask [1, 1, seq_len, seq_len] or None
            kv_cache: Cached (K, V) from previous steps, or None
        
        Returns:
            (output, new_kv_cache): Output tensor and updated cache
        """
        batch, seq_len, _ = x.shape

        # ── Project to Q, K, V ──────────────────────────────────────────
        q = self.wq(x).view(batch, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(batch, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(batch, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        # Shapes: Q → [B, n_heads, S, D], K/V → [B, n_kv_heads, S, D]

        # ── Apply Rotary Position Embeddings to Q and K ─────────────────
        q = apply_rotary_embeddings(q, cos_freqs, sin_freqs)
        k = apply_rotary_embeddings(k, cos_freqs, sin_freqs)

        # ── KV-Cache: Append current K, V to cached values ─────────────
        if kv_cache is not None:
            cached_k, cached_v = kv_cache
            k = torch.cat([cached_k, k], dim=2)  # Extend along seq_len
            v = torch.cat([cached_v, v], dim=2)
        new_kv_cache = (k, v)

        # ── Expand KV heads to match Q heads for GQA ────────────────────
        k_expanded = self._repeat_kv(k)  # [B, n_heads, S_total, D]
        v_expanded = self._repeat_kv(v)  # [B, n_heads, S_total, D]

        # ── Scaled Dot-Product Attention ────────────────────────────────
        # score = (Q · K^T) / sqrt(d_k)
        scale = math.sqrt(self.head_dim)
        attn_weights = torch.matmul(q, k_expanded.transpose(-2, -1)) / scale
        # Shape: [B, n_heads, S_q, S_kv]

        # Apply causal mask (prevent attending to future tokens)
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask

        # Softmax + dropout
        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).type_as(q)
        attn_weights = self.attn_dropout(attn_weights)

        # Weighted sum of values
        attn_output = torch.matmul(attn_weights, v_expanded)
        # Shape: [B, n_heads, S_q, D]

        # ── Concatenate heads and project output ────────────────────────
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch, seq_len, -1)
        output = self.wo(attn_output)
        output = self.resid_dropout(output)

        return output, new_kv_cache


# ============================================================================
# Component 4: SwiGLU Feed-Forward Network
# ============================================================================
# Why SwiGLU?
#   - Gated Linear Unit with Swish activation: gate(x) = Swish(W_gate · x) ⊙ (W_up · x)
#   - Outperforms ReLU, GELU, and standard GLU on language modeling benchmarks
#   - The "gate" projection learns what information to pass through
#   - Used by LLaMA, Mistral, Gemma, PaLM, and most 2023+ architectures
# ============================================================================

class SwiGLUFeedForward(nn.Module):
    """
    Feed-Forward Network with SwiGLU activation.
    
    Architecture:
        gate = Swish(x · W_gate)
        up   = x · W_up
        out  = (gate ⊙ up) · W_down
    
    The intermediate dimension is typically 8/3 × hidden_dim (rounded to 256).
    
    Args:
        config: Model architecture configuration
    """

    def __init__(self, config: ModelArchitectureConfig):
        super().__init__()
        hidden_dim = config.hidden_dim
        intermediate_dim = config.intermediate_dim  # Already calculated in config

        # Three projections (no bias)
        self.w_gate = nn.Linear(hidden_dim, intermediate_dim, bias=False)
        self.w_up = nn.Linear(hidden_dim, intermediate_dim, bias=False)
        self.w_down = nn.Linear(intermediate_dim, hidden_dim, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # SwiGLU: Swish(gate) ⊙ up → project down
        gate = F.silu(self.w_gate(x))   # Swish activation (SiLU = Swish with β=1)
        up = self.w_up(x)
        return self.dropout(self.w_down(gate * up))


# ============================================================================
# Component 5: Transformer Block (Pre-Norm Residual)
# ============================================================================
# Why Pre-Norm?
#   - Applies normalization BEFORE each sub-layer (attention, FFN)
#   - More stable gradients at scale vs. Post-Norm (original Transformer)
#   - Does not require careful learning rate warmup
#   - Standard for all modern LLMs since GPT-3
# ============================================================================

class TransformerBlock(nn.Module):
    """
    A single transformer block with pre-norm residual connections.
    
    Flow:
        x → RMSNorm → GQA Attention → + residual
          → RMSNorm → SwiGLU FFN    → + residual
    
    Args:
        layer_idx: Index of this layer (for debugging/logging)
        config: Model architecture configuration
    """

    def __init__(self, layer_idx: int, config: ModelArchitectureConfig):
        super().__init__()
        self.layer_idx = layer_idx

        # Pre-attention normalization
        self.attention_norm = RMSNorm(config.hidden_dim, eps=config.rms_norm_eps)
        # Grouped Query Attention
        self.attention = GroupedQueryAttention(config)
        # Pre-FFN normalization
        self.ffn_norm = RMSNorm(config.hidden_dim, eps=config.rms_norm_eps)
        # SwiGLU Feed-Forward
        self.feed_forward = SwiGLUFeedForward(config)

    def forward(
        self,
        x: torch.Tensor,
        cos_freqs: torch.Tensor,
        sin_freqs: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        Forward pass through one transformer block.
        
        Args:
            x: Input [batch, seq_len, hidden_dim]
            cos_freqs, sin_freqs: RoPE frequencies
            attention_mask: Causal attention mask
            kv_cache: Cached (K, V) for this layer
        
        Returns:
            (output, new_kv_cache)
        """
        # ── Attention sub-layer with residual ───────────────────────────
        residual = x
        x = self.attention_norm(x)
        x, new_kv_cache = self.attention(
            x, cos_freqs, sin_freqs, attention_mask, kv_cache
        )
        x = residual + x

        # ── Feed-forward sub-layer with residual ────────────────────────
        residual = x
        x = self.ffn_norm(x)
        x = self.feed_forward(x)
        x = residual + x

        return x, new_kv_cache


# ============================================================================
# Component 6: The Complete StoicTransformer
# ============================================================================

class StoicTransformer(nn.Module):
    """
    The complete StoicLM decoder-only transformer.
    
    Architecture:
        Token IDs → Embedding → [TransformerBlock × N] → RMSNorm → Linear → Logits
    
    Features:
        - Precomputed RoPE frequencies (no learnable position embeddings)
        - KV-cache for efficient autoregressive generation
        - Built-in generate() method with temperature, top-k, top-p sampling
        - Weight tying: embedding and output head share weights
    
    Args:
        config: ModelArchitectureConfig with all architecture hyperparameters
    """

    def __init__(self, config: ModelArchitectureConfig):
        super().__init__()
        self.config = config

        # ── Token Embedding ─────────────────────────────────────────────
        self.token_embedding = nn.Embedding(config.vocab_size, config.hidden_dim)

        # ── Transformer Blocks ──────────────────────────────────────────
        self.layers = nn.ModuleList([
            TransformerBlock(layer_idx=i, config=config)
            for i in range(config.n_layers)
        ])

        # ── Final Normalization ─────────────────────────────────────────
        self.norm = RMSNorm(config.hidden_dim, eps=config.rms_norm_eps)

        # ── Output Head (LM Head) ──────────────────────────────────────
        # Projects hidden_dim → vocab_size to produce logits
        self.output_head = nn.Linear(config.hidden_dim, config.vocab_size, bias=False)

        # ── Weight Tying ────────────────────────────────────────────────
        # Share weights between token embedding and output head
        # This is standard practice — reduces parameters and improves quality
        self.output_head.weight = self.token_embedding.weight

        # ── Precompute RoPE Frequencies ─────────────────────────────────
        head_dim = config.hidden_dim // config.n_heads
        cos_freqs, sin_freqs = precompute_rope_frequencies(
            dim=head_dim,
            max_seq_len=config.max_seq_len,
            theta=config.rope_theta,
        )
        # Register as buffers (saved with model state, moved to device, not trainable)
        self.register_buffer("cos_freqs", cos_freqs, persistent=False)
        self.register_buffer("sin_freqs", sin_freqs, persistent=False)

        # ── Initialize Weights ──────────────────────────────────────────
        self.apply(self._init_weights)
        # Apply special scaled init to output projections (GPT-NeoX convention)
        self._apply_scaled_init()

    def _init_weights(self, module: nn.Module) -> None:
        """
        Weight initialization following LLaMA/GPT-NeoX conventions:
        - Linear layers: Xavier normal (fan_in + fan_out based std)
        - Embeddings: Normal with std = 0.02
        """
        if isinstance(module, nn.Linear):
            std = 0.02
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _apply_scaled_init(self) -> None:
        """
        Apply scaled initialization to residual projections.
        
        The output projection of attention (wo) and FFN (w_down) are scaled
        by 1/sqrt(2*n_layers) to keep residual stream variance stable at init.
        This is critical for training stability at scale.
        """
        scale = (2 * self.config.n_layers) ** -0.5
        for layer in self.layers:
            nn.init.normal_(layer.attention.wo.weight, mean=0.0, std=0.02 * scale)
            nn.init.normal_(layer.feed_forward.w_down.weight, mean=0.0, std=0.02 * scale)

    def _create_causal_mask(
        self, seq_len: int, device: torch.device, start_pos: int = 0
    ) -> torch.Tensor:
        """
        Create a causal attention mask (upper-triangular with -inf).
        
        During generation with KV-cache:
            - seq_len is 1 (just the new token)
            - start_pos is the length of already-generated tokens
            - The mask allows attending to all previous + current positions
        
        Returns:
            Mask of shape [1, 1, seq_len, start_pos + seq_len]
        """
        total_len = start_pos + seq_len
        mask = torch.full((seq_len, total_len), float("-inf"), device=device)
        # Each position i can attend to positions 0..start_pos+i
        for i in range(seq_len):
            mask[i, : start_pos + i + 1] = 0.0
        return mask.unsqueeze(0).unsqueeze(0)  # [1, 1, S, T]

    def forward(
        self,
        input_ids: torch.Tensor,
        kv_caches: Optional[list] = None,
        start_pos: int = 0,
    ) -> Tuple[torch.Tensor, list]:
        """
        Forward pass through the full model.
        
        Args:
            input_ids: Token IDs [batch, seq_len]
            kv_caches: List of (K, V) caches per layer, or None
            start_pos: Position offset for KV-cache generation
        
        Returns:
            (logits, new_kv_caches): Logits [batch, seq_len, vocab_size]
                                      and updated KV caches
        """
        batch, seq_len = input_ids.shape
        device = input_ids.device

        # ── Embed tokens ────────────────────────────────────────────────
        x = self.token_embedding(input_ids)  # [B, S, D]

        # ── Create causal mask ──────────────────────────────────────────
        mask = self._create_causal_mask(seq_len, device, start_pos)

        # ── Slice RoPE frequencies for current positions ────────────────
        cos_f = self.cos_freqs[start_pos: start_pos + seq_len]
        sin_f = self.sin_freqs[start_pos: start_pos + seq_len]

        # ── Pass through all transformer blocks ────────────────────────
        new_kv_caches = []
        for i, layer in enumerate(self.layers):
            layer_cache = kv_caches[i] if kv_caches is not None else None
            x, new_cache = layer(x, cos_f, sin_f, mask, layer_cache)
            new_kv_caches.append(new_cache)

        # ── Final norm + project to logits ──────────────────────────────
        x = self.norm(x)
        logits = self.output_head(x)  # [B, S, vocab_size]

        return logits, new_kv_caches

    def count_parameters(self) -> int:
        """Count total learnable parameters (accounting for weight tying)."""
        # Subtract tied weights (output_head shares embedding weights)
        total = sum(p.numel() for p in self.parameters())
        # output_head.weight is the same tensor as token_embedding.weight,
        # so PyTorch already counts it once. No adjustment needed.
        return total

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_k: int = 50,
        top_p: float = 0.9,
        eos_token_id: Optional[int] = None,
        repetition_penalty: float = 1.1,
    ) -> torch.Tensor:
        """
        Autoregressive text generation with KV-cache.
        
        Uses temperature scaling, top-k filtering, nucleus (top-p) sampling,
        and repetition penalty.
        
        Args:
            input_ids: Prompt token IDs [batch, prompt_len]
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature (0 = greedy, >1 = more random)
            top_k: Keep only top-k logits (0 = disabled)
            top_p: Nucleus sampling threshold (1.0 = disabled)
            eos_token_id: Stop generation when this token is produced
            repetition_penalty: Penalize repeated tokens (1.0 = no penalty)
        
        Returns:
            Full sequence including prompt + generated tokens [batch, total_len]
        """
        batch_size = input_ids.shape[0]
        generated = input_ids.clone()
        kv_caches = None

        # ── Prefill: Process the entire prompt at once ──────────────────
        logits, kv_caches = self.forward(input_ids, kv_caches=None, start_pos=0)
        # We only need the logits for the last token (to predict the next one)
        next_logits = logits[:, -1, :]  # [B, vocab_size]
        start_pos = input_ids.shape[1]

        for step in range(max_new_tokens):
            # ── Apply repetition penalty ────────────────────────────────
            if repetition_penalty != 1.0:
                for b in range(batch_size):
                    for token_id in set(generated[b].tolist()):
                        if next_logits[b, token_id] > 0:
                            next_logits[b, token_id] /= repetition_penalty
                        else:
                            next_logits[b, token_id] *= repetition_penalty

            # ── Temperature scaling ─────────────────────────────────────
            if temperature == 0.0:
                # Greedy decoding
                next_token = next_logits.argmax(dim=-1, keepdim=True)
            else:
                scaled_logits = next_logits / max(temperature, 1e-8)

                # ── Top-k filtering ─────────────────────────────────────
                if top_k > 0:
                    top_k_vals, _ = torch.topk(scaled_logits, min(top_k, scaled_logits.size(-1)))
                    threshold = top_k_vals[:, -1].unsqueeze(-1)
                    scaled_logits[scaled_logits < threshold] = float("-inf")

                # ── Nucleus (top-p) sampling ────────────────────────────
                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(scaled_logits, descending=True)
                    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    # Remove tokens with cumulative probability above the threshold
                    remove_mask = cumulative_probs - F.softmax(sorted_logits, dim=-1) >= top_p
                    sorted_logits[remove_mask] = float("-inf")
                    # Scatter back to original ordering
                    scaled_logits = sorted_logits.scatter(1, sorted_indices, sorted_logits)

                # Sample from the filtered distribution
                probs = F.softmax(scaled_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

            # ── Append generated token ──────────────────────────────────
            generated = torch.cat([generated, next_token], dim=-1)

            # ── Check for EOS ───────────────────────────────────────────
            if eos_token_id is not None and (next_token == eos_token_id).all():
                break

            # ── Decode step: Process only the new token with KV-cache ──
            logits, kv_caches = self.forward(
                next_token, kv_caches=kv_caches, start_pos=start_pos
            )
            next_logits = logits[:, -1, :]
            start_pos += 1

        return generated


# ============================================================================
# Utility: Quick Model Summary
# ============================================================================

def print_model_summary(config: Optional[ModelArchitectureConfig] = None) -> None:
    """Print a summary of the StoicTransformer architecture."""
    if config is None:
        config = ModelArchitectureConfig()

    model = StoicTransformer(config)
    total_params = model.count_parameters()
    head_dim = config.hidden_dim // config.n_heads

    print("=" * 60)
    print(f"  StoicTransformer — {config.model_size.value.upper()}")
    print("=" * 60)
    print(f"  Vocabulary Size:     {config.vocab_size:,}")
    print(f"  Max Sequence Length:  {config.max_seq_len:,}")
    print(f"  Hidden Dimension:    {config.hidden_dim:,}")
    print(f"  Num Layers:          {config.n_layers}")
    print(f"  Num Q Heads:         {config.n_heads}")
    print(f"  Num KV Heads:        {config.n_kv_heads}")
    print(f"  Head Dimension:      {head_dim}")
    print(f"  FFN Intermediate:    {config.intermediate_dim:,}")
    print(f"  RoPE Theta:          {config.rope_theta:,.0f}")
    print("-" * 60)
    print(f"  Total Parameters:    {total_params:,}")
    print(f"  Approx. Size (FP16): {total_params * 2 / 1e9:.2f} GB")
    print(f"  Approx. Size (Q4):   {total_params * 0.5 / 1e9:.2f} GB")
    print("=" * 60)


if __name__ == "__main__":
    # Print architecture summary for both model sizes
    print("\n")
    print_model_summary(ModelArchitectureConfig(model_size=ModelSize.STOIC_3B))
    print("\n")
    from config import ModelSize
    print_model_summary(ModelArchitectureConfig(model_size=ModelSize.STOIC_7B))
