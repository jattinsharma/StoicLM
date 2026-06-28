"""
StoicLM — Centralized Configuration
====================================
All tunables for the three pillars live here. Uses Pydantic for validation
and sensible defaults. Override via environment variables or direct instantiation.

Usage:
    from config import get_config
    cfg = get_config()  # singleton, loads defaults
    cfg.model.n_layers  # 26 (StoicLM-3B default)
"""

from __future__ import annotations

import os
from enum import Enum
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field


# ── Project Root ─────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent.resolve()
DATA_DIR = PROJECT_ROOT / "data"


class ModelSize(str, Enum):
    """Pre-defined model configurations."""
    STOIC_3B = "stoic-3b"
    STOIC_7B = "stoic-7b"


# ============================================================================
# PILLAR 1 — Model Architecture & Inference
# ============================================================================

class ModelArchitectureConfig(BaseModel):
    """
    Defines the StoicTransformer architecture.
    Two pre-baked sizes: 3B (~3.2 billion params) and 7B (~7.2 billion params).
    All parameters are tunable — these defaults match modern decoder-only
    transformer best practices (RoPE, GQA, SwiGLU, RMSNorm, no bias).
    """
    model_size: ModelSize = Field(
        default=ModelSize.STOIC_3B,
        description="Pre-defined model size preset"
    )
    vocab_size: int = Field(
        default=32_000,
        description="Vocabulary size for the BPE tokenizer"
    )
    max_seq_len: int = Field(
        default=4096,
        description="Maximum sequence length (context window)"
    )
    # ── Transformer Dimensions ───────────────────────────────────────────
    hidden_dim: int = Field(
        default=3072,
        description="Hidden dimension (d_model). 3072 for 3B, 4096 for 7B"
    )
    n_layers: int = Field(
        default=26,
        description="Number of transformer blocks. 26 for 3B, 32 for 7B"
    )
    n_heads: int = Field(
        default=24,
        description="Number of query attention heads. 24 for 3B, 32 for 7B"
    )
    n_kv_heads: int = Field(
        default=8,
        description="Number of key-value heads for GQA. Fewer = more memory efficient"
    )
    # ── Feed-Forward ─────────────────────────────────────────────────────
    intermediate_dim: Optional[int] = Field(
        default=None,
        description="FFN intermediate dim. Auto-calculated as 8/3 * hidden_dim if None"
    )
    # ── Normalization & Regularization ───────────────────────────────────
    rms_norm_eps: float = Field(
        default=1e-6,
        description="Epsilon for RMSNorm numerical stability"
    )
    rope_theta: float = Field(
        default=10_000.0,
        description="Base frequency for Rotary Position Embeddings"
    )
    dropout: float = Field(
        default=0.0,
        description="Dropout rate (0.0 for inference, >0 for training)"
    )

    def model_post_init(self, __context) -> None:
        """Apply model size presets and calculate derived dimensions."""
        if self.model_size == ModelSize.STOIC_7B:
            # Override dimensions for the 7B configuration
            if self.hidden_dim == 3072:  # only override if still at 3B default
                self.hidden_dim = 4096
                self.n_layers = 32
                self.n_heads = 32
                self.n_kv_heads = 8
        # Auto-calculate FFN intermediate dim using SwiGLU sizing rule:
        # intermediate = 2/3 * 4 * hidden = 8/3 * hidden, rounded to nearest 256
        if self.intermediate_dim is None:
            raw = int(8 / 3 * self.hidden_dim)
            self.intermediate_dim = ((raw + 255) // 256) * 256


class TrainingConfig(BaseModel):
    """
    Pre-training and fine-tuning hyperparameters.
    Designed for single-node multi-GPU or single-GPU training with DeepSpeed.
    """
    # ── Data ─────────────────────────────────────────────────────────────
    train_data_path: str = Field(
        default=str(DATA_DIR / "train_corpus"),
        description="Path to training data directory (text/jsonl files)"
    )
    # ── Optimization ─────────────────────────────────────────────────────
    learning_rate: float = Field(default=3e-4, description="Peak learning rate")
    min_learning_rate: float = Field(default=3e-5, description="Minimum LR (cosine schedule)")
    weight_decay: float = Field(default=0.1, description="AdamW weight decay")
    adam_beta1: float = Field(default=0.9)
    adam_beta2: float = Field(default=0.95)
    adam_epsilon: float = Field(default=1e-8)
    max_grad_norm: float = Field(default=1.0, description="Gradient clipping norm")
    # ── Batching ─────────────────────────────────────────────────────────
    batch_size_per_gpu: int = Field(default=4, description="Micro-batch size per GPU")
    gradient_accumulation_steps: int = Field(default=8, description="Gradient accumulation")
    # ── Schedule ─────────────────────────────────────────────────────────
    warmup_steps: int = Field(default=2000, description="Linear warmup steps")
    max_steps: int = Field(default=100_000, description="Total training steps")
    # ── Precision ────────────────────────────────────────────────────────
    mixed_precision: str = Field(default="bf16", description="bf16 or fp16")
    # ── Checkpointing ────────────────────────────────────────────────────
    checkpoint_dir: str = Field(
        default=str(DATA_DIR / "checkpoints"),
        description="Directory for model checkpoints"
    )
    save_every_n_steps: int = Field(default=5000, description="Checkpoint interval")
    log_every_n_steps: int = Field(default=50, description="Logging interval")


class InferenceConfig(BaseModel):
    """Runtime inference settings."""
    model_checkpoint: str = Field(
        default=str(DATA_DIR / "checkpoints" / "latest"),
        description="Path to trained model checkpoint"
    )
    # ── GGUF Quantized Model (Primary — fits in 16GB RAM) ────────────
    use_gguf: bool = Field(
        default=False,
        description="Use llama.cpp with a 4-bit quantized GGUF model (recommended)"
    )
    gguf_repo_id: str = Field(
        default="bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
        description="Hugging Face repo containing the GGUF model"
    )
    gguf_filename: str = Field(
        default="Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
        description="Specific GGUF file to download (Q4_K_M = best quality/size ratio)"
    )
    gguf_n_ctx: int = Field(
        default=4096,
        description="Context window size for GGUF model"
    )
    gguf_n_threads: int = Field(
        default=0,
        description="CPU threads for inference (0 = auto-detect)"
    )
    gguf_n_gpu_layers: int = Field(
        default=0,
        description="Number of layers to offload to GPU (0 = CPU only)"
    )
    # ── Ollama Local API Backend (Primary) ───────────────────────────
    use_ollama: bool = Field(
        default=True,
        description="Use the local Ollama service for Inference (hardware-safe)"
    )
    ollama_model: str = Field(
        default="llama3.1",
        description="The model downloaded in Ollama"
    )
    # ── Hugging Face Fallback (Legacy) ───────────────────────────────
    use_hf_fallback: bool = Field(
        default=False,
        description="Temporarily use a Hugging Face pre-trained model for testing"
    )
    hf_model_id: str = Field(
        default="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        description="Hugging Face model ID if fallback is enabled"
    )
    # ── General Inference Settings ───────────────────────────────────
    device: str = Field(
        default="auto",
        description="Device: 'auto', 'cuda', 'cpu', 'mps'"
    )
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_k: int = Field(default=40, ge=0)
    top_p: float = Field(default=0.9, ge=0.0, le=1.0)
    repetition_penalty: float = Field(default=1.1, ge=1.0)
    max_new_tokens: int = Field(default=2048, ge=1)


# ============================================================================
# PILLAR 1 — Anti-Sycophancy Alignment
# ============================================================================

class AntiSycophancyConfig(BaseModel):
    """
    Controls the multi-layered anti-sycophancy alignment system.
    
    Strictness Levels:
        1 — System prompt only (zero overhead)
        2 — System prompt + lightweight pattern check
        3 — System prompt + full output filter (~50ms overhead)
        4 — Above + hedge detection + scoring
        5 — Full pipeline with claim verification (2x latency)
    """
    strictness_level: int = Field(
        default=3, ge=1, le=5,
        description="Anti-sycophancy strictness (1=minimal, 5=maximum)"
    )
    # Patterns that trigger sycophancy detection
    flattery_patterns: list[str] = Field(
        default=[
            r"(?i)^(great|excellent|wonderful|fantastic|brilliant|amazing)\s+(question|idea|point|thought|observation)",
            r"(?i)^that'?s\s+(a\s+)?(great|excellent|wonderful|fantastic|brilliant|really\s+good)",
            r"(?i)^(absolutely|definitely|certainly)[!.]?\s",
            r"(?i)^(you'?re\s+(absolutely\s+)?right)",
            r"(?i)^(i\s+love\s+(that|this|your))",
            r"(?i)^(what\s+a\s+(great|fantastic|wonderful))",
        ],
        description="Regex patterns for sycophantic openers to strip"
    )
    sycophancy_score_threshold: float = Field(
        default=0.4,
        description="Score above which a response is flagged as sycophantic"
    )
    max_verification_retries: int = Field(
        default=2,
        description="Max claim verification re-generation attempts (Level 5)"
    )


# ============================================================================
# PILLAR 2 — Memory Engine
# ============================================================================

class MemoryConfig(BaseModel):
    """Configuration for the temporal memory system."""
    # ── Storage Paths ────────────────────────────────────────────────────
    chroma_db_path: str = Field(
        default=str(DATA_DIR / "chroma_db"),
        description="ChromaDB persistent storage directory"
    )
    sqlite_db_path: str = Field(
        default=str(DATA_DIR / "stoic.db"),
        description="SQLite database for structured metadata"
    )
    # ── Embedding ────────────────────────────────────────────────────────
    embedding_model: str = Field(
        default="all-MiniLM-L6-v2",
        description="Sentence-transformers model for memory embeddings"
    )
    # ── Retrieval ────────────────────────────────────────────────────────
    max_memory_results: int = Field(
        default=10, ge=1,
        description="Max memories to retrieve per query"
    )
    max_context_tokens: int = Field(
        default=1024,
        description="Max tokens of memory context to inject into system prompt"
    )
    # ── Cross-Chat ───────────────────────────────────────────────────────
    prior_sessions_to_load: int = Field(
        default=3, ge=1,
        description="Number of prior sessions to consider for context injection"
    )
    # ── Decay ────────────────────────────────────────────────────────────
    enable_memory_decay: bool = Field(
        default=True,
        description="Dampen stale memories and boost recently-accessed ones"
    )
    decay_half_life_days: float = Field(
        default=30.0,
        description="Half-life in days for memory relevance decay"
    )


# ============================================================================
# PILLAR 3 — Multi-Agent Orchestrator
# ============================================================================

class OrchestratorConfig(BaseModel):
    """Configuration for the dynamic multi-agent system."""
    max_workers: int = Field(
        default=8, ge=1,
        description="Maximum number of concurrent worker agents"
    )
    max_worker_iterations: int = Field(
        default=3, ge=1,
        description="Max ReAct iterations per worker before forced completion"
    )
    max_critic_retries: int = Field(
        default=0, ge=0,
        description="Max times a worker can be sent back for revision by the critic (0 = single-shot)"
    )
    enable_parallel_execution: bool = Field(
        default=False,
        description="Execute independent tasks in parallel (requires async)"
    )


# ============================================================================
# Top-Level Config
# ============================================================================

class StoicConfig(BaseModel):
    """
    Master configuration object for StoicLM.
    
    Usage:
        cfg = StoicConfig()                    # all defaults (StoicLM-3B)
        cfg = StoicConfig(model=ModelArchitectureConfig(model_size="stoic-7b"))
    """
    model: ModelArchitectureConfig = Field(default_factory=ModelArchitectureConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    inference: InferenceConfig = Field(default_factory=InferenceConfig)
    anti_sycophancy: AntiSycophancyConfig = Field(default_factory=AntiSycophancyConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    orchestrator: OrchestratorConfig = Field(default_factory=OrchestratorConfig)


# ── Singleton Access ─────────────────────────────────────────────────────
_global_config: Optional[StoicConfig] = None


def get_config() -> StoicConfig:
    """Get or create the global StoicLM configuration singleton."""
    global _global_config
    if _global_config is None:
        _global_config = StoicConfig()
    return _global_config


def set_config(config: StoicConfig) -> None:
    """Override the global configuration (e.g., for testing or custom setups)."""
    global _global_config
    _global_config = config
