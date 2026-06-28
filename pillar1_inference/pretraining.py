"""
StoicLM — Distributed Pre-Training Pipeline
=============================================
Full pre-training loop for the StoicTransformer using DeepSpeed ZeRO
optimization. Trains the model from randomly initialized weights on a
text corpus.

Architecture:
    - DeepSpeed ZeRO Stage 2 (optimizer state + gradient partitioning)
    - Mixed precision training (bf16/fp16)
    - Cosine learning rate schedule with linear warmup
    - Gradient accumulation for effective large batch sizes
    - Automatic checkpointing with resume support
    - Streaming dataset (memory-efficient, handles large corpora)

Usage:
    # Single GPU:
    python -m pillar1_inference.pretraining

    # Multi-GPU with DeepSpeed:
    deepspeed --num_gpus=4 -m pillar1_inference.pretraining

    # Resume from checkpoint:
    python -m pillar1_inference.pretraining --resume
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# ── Conditional Imports (graceful degradation without DeepSpeed) ─────────
try:
    import deepspeed
    HAS_DEEPSPEED = True
except ImportError:
    HAS_DEEPSPEED = False
    print("[Warning] DeepSpeed not installed. Training will use standard PyTorch.")

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import StoicConfig, get_config
from pillar1_inference.model_architecture import StoicTransformer
from pillar1_inference.tokenizer_trainer import StoicTokenizerTrainer


# ============================================================================
# Streaming Text Dataset
# ============================================================================

class TextDataset(Dataset):
    """
    Memory-efficient streaming dataset for pre-training.
    
    Reads text files, tokenizes them, and chunks into fixed-length sequences.
    Uses memory-mapping for large files to avoid loading everything into RAM.
    
    The dataset produces (input_ids, labels) pairs where:
        - input_ids = tokens[:-1]  (the context)
        - labels    = tokens[1:]   (the prediction targets, shifted by 1)
    
    Args:
        corpus_dir: Path to directory containing training text files
        tokenizer_path: Path to trained tokenizer JSON
        seq_len: Sequence length for each training example
        stride: Step size between consecutive chunks (seq_len = no overlap)
    """

    def __init__(
        self,
        corpus_dir: str,
        tokenizer_path: str,
        seq_len: int = 4096,
        stride: Optional[int] = None,
    ):
        self.seq_len = seq_len
        self.stride = stride or seq_len  # Default: no overlap

        # Load tokenizer
        self.tokenizer = StoicTokenizerTrainer.load(tokenizer_path)
        
        # Tokenize the entire corpus into one long token sequence
        # For production: use memory-mapped files or streaming. This
        # implementation loads into RAM for simplicity with moderate corpora.
        print(f"[Dataset] Tokenizing corpus from {corpus_dir}...")
        all_tokens = []

        corpus_path = Path(corpus_dir)
        extensions = {".txt", ".md"}
        files = sorted(corpus_path.rglob("*"))
        text_files = [f for f in files if f.suffix.lower() in extensions and f.is_file()]

        # Also handle JSONL files (extract 'text' field)
        jsonl_files = [f for f in files if f.suffix.lower() == ".jsonl" and f.is_file()]

        for filepath in text_files:
            try:
                text = filepath.read_text(encoding="utf-8", errors="ignore")
                encoded = self.tokenizer.encode(text)
                all_tokens.extend(encoded.ids)
            except Exception as e:
                print(f"[Dataset] Warning: Could not read {filepath}: {e}")

        for filepath in jsonl_files:
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    for line in f:
                        try:
                            record = json.loads(line.strip())
                            text = record.get("text", "")
                            if text:
                                encoded = self.tokenizer.encode(text)
                                all_tokens.extend(encoded.ids)
                        except json.JSONDecodeError:
                            continue
            except Exception as e:
                print(f"[Dataset] Warning: Could not read {filepath}: {e}")

        self.tokens = torch.tensor(all_tokens, dtype=torch.long)
        self.num_tokens = len(self.tokens)

        # Calculate number of chunks
        # Each chunk is seq_len + 1 tokens (input + 1 shifted target)
        self.num_chunks = max(0, (self.num_tokens - self.seq_len - 1) // self.stride + 1)

        print(f"[Dataset] Total tokens: {self.num_tokens:,}")
        print(f"[Dataset] Num training chunks: {self.num_chunks:,}")
        print(f"[Dataset] Sequence length: {self.seq_len}")

    def __len__(self) -> int:
        return self.num_chunks

    def __getitem__(self, idx: int) -> dict:
        start = idx * self.stride
        end = start + self.seq_len + 1  # +1 for the target shift

        chunk = self.tokens[start:end]

        # input_ids: all tokens except the last
        # labels: all tokens except the first (shifted by 1)
        input_ids = chunk[:-1]  # [seq_len]
        labels = chunk[1:]      # [seq_len]

        return {"input_ids": input_ids, "labels": labels}


# ============================================================================
# Learning Rate Schedule
# ============================================================================

class CosineWarmupScheduler:
    """
    Cosine annealing with linear warmup.
    
    Learning rate profile:
        Steps 0..warmup_steps:     linear increase from 0 → peak_lr
        Steps warmup_steps..max:   cosine decay from peak_lr → min_lr
    
    This is the standard LR schedule for transformer pre-training.
    """

    def __init__(
        self,
        peak_lr: float,
        min_lr: float,
        warmup_steps: int,
        max_steps: int,
    ):
        self.peak_lr = peak_lr
        self.min_lr = min_lr
        self.warmup_steps = warmup_steps
        self.max_steps = max_steps

    def get_lr(self, step: int) -> float:
        """Calculate learning rate for a given step."""
        if step < self.warmup_steps:
            # Linear warmup
            return self.peak_lr * step / max(1, self.warmup_steps)
        elif step >= self.max_steps:
            return self.min_lr
        else:
            # Cosine annealing
            progress = (step - self.warmup_steps) / max(1, self.max_steps - self.warmup_steps)
            cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
            return self.min_lr + (self.peak_lr - self.min_lr) * cosine_factor


# ============================================================================
# Training Loop
# ============================================================================

class PreTrainer:
    """
    Orchestrates the pre-training of a StoicTransformer.
    
    Supports both standard PyTorch training and DeepSpeed-accelerated
    training with ZeRO optimization.
    
    Args:
        config: StoicConfig with model and training hyperparameters
    """

    def __init__(self, config: Optional[StoicConfig] = None):
        self.config = config or get_config()
        self.model_config = self.config.model
        self.train_config = self.config.training
        self.device = self._resolve_device()

    def _resolve_device(self) -> torch.device:
        """Determine the best available device."""
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    def _build_model(self) -> StoicTransformer:
        """Initialize the StoicTransformer with random weights."""
        print("[Trainer] Building StoicTransformer...")
        model = StoicTransformer(self.model_config)
        param_count = model.count_parameters()
        print(f"[Trainer] Model parameters: {param_count:,}")
        print(f"[Trainer] Approx. memory (FP16): {param_count * 2 / 1e9:.2f} GB")
        return model

    def _build_optimizer(self, model: nn.Module) -> torch.optim.Optimizer:
        """
        Build AdamW optimizer with weight decay applied only to 2D parameters.
        
        Convention: Don't apply weight decay to biases, norms, or embeddings.
        Since our model has no biases, we split on parameter dimensionality.
        """
        # Separate parameters into decay and no-decay groups
        decay_params = []
        nodecay_params = []

        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            # Weight decay on 2D+ params (linear weights), not on 1D (norms)
            if param.dim() >= 2:
                decay_params.append(param)
            else:
                nodecay_params.append(param)

        param_groups = [
            {"params": decay_params, "weight_decay": self.train_config.weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ]

        optimizer = torch.optim.AdamW(
            param_groups,
            lr=self.train_config.learning_rate,
            betas=(self.train_config.adam_beta1, self.train_config.adam_beta2),
            eps=self.train_config.adam_epsilon,
        )
        return optimizer

    def _build_dataset(self, tokenizer_path: str) -> TextDataset:
        """Build the training dataset."""
        return TextDataset(
            corpus_dir=self.train_config.train_data_path,
            tokenizer_path=tokenizer_path,
            seq_len=self.model_config.max_seq_len,
        )

    def _get_deepspeed_config(self) -> dict:
        """Generate DeepSpeed configuration for ZeRO Stage 2."""
        return {
            "train_micro_batch_size_per_gpu": self.train_config.batch_size_per_gpu,
            "gradient_accumulation_steps": self.train_config.gradient_accumulation_steps,
            "gradient_clipping": self.train_config.max_grad_norm,
            "zero_optimization": {
                "stage": 2,
                "offload_optimizer": {"device": "none"},
                "offload_param": {"device": "none"},
                "overlap_comm": True,
                "contiguous_gradients": True,
                "reduce_bucket_size": 5e7,
                "allgather_bucket_size": 5e7,
            },
            "fp16": {
                "enabled": self.train_config.mixed_precision == "fp16",
                "loss_scale": 0,
                "loss_scale_window": 1000,
            },
            "bf16": {
                "enabled": self.train_config.mixed_precision == "bf16",
            },
            "wall_clock_breakdown": False,
        }

    def _save_checkpoint(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        step: int,
        loss: float,
        checkpoint_dir: str,
    ) -> None:
        """Save a training checkpoint."""
        ckpt_path = Path(checkpoint_dir) / f"step_{step}"
        ckpt_path.mkdir(parents=True, exist_ok=True)

        # Save model weights
        torch.save(model.state_dict(), ckpt_path / "model.pt")
        # Save optimizer state
        torch.save(optimizer.state_dict(), ckpt_path / "optimizer.pt")
        # Save training metadata
        meta = {
            "step": step,
            "loss": loss,
            "model_config": self.model_config.model_dump(),
            "train_config": self.train_config.model_dump(),
        }
        with open(ckpt_path / "metadata.json", "w") as f:
            json.dump(meta, f, indent=2)

        # Update "latest" symlink (or copy on Windows)
        latest_path = Path(checkpoint_dir) / "latest"
        if latest_path.exists():
            import shutil
            shutil.rmtree(latest_path, ignore_errors=True)
        import shutil
        shutil.copytree(str(ckpt_path), str(latest_path))

        print(f"[Trainer] Checkpoint saved at step {step} → {ckpt_path}")

    def train(
        self,
        tokenizer_path: str = "./data/tokenizer.json",
        resume: bool = False,
    ) -> None:
        """
        Execute the pre-training loop.
        
        Args:
            tokenizer_path: Path to trained tokenizer JSON
            resume: Whether to resume from the latest checkpoint
        """
        tc = self.train_config
        print("=" * 60)
        print("  StoicLM Pre-Training")
        print("=" * 60)
        print(f"  Device:       {self.device}")
        print(f"  Mixed Prec:   {tc.mixed_precision}")
        print(f"  Batch/GPU:    {tc.batch_size_per_gpu}")
        print(f"  Grad Accum:   {tc.gradient_accumulation_steps}")
        print(f"  Effective BS: {tc.batch_size_per_gpu * tc.gradient_accumulation_steps}")
        print(f"  LR:           {tc.learning_rate}")
        print(f"  Max Steps:    {tc.max_steps}")
        print("=" * 60)

        # ── Build components ────────────────────────────────────────────
        model = self._build_model()
        optimizer = self._build_optimizer(model)
        dataset = self._build_dataset(tokenizer_path)
        dataloader = DataLoader(
            dataset,
            batch_size=tc.batch_size_per_gpu,
            shuffle=True,
            num_workers=2,
            pin_memory=True,
            drop_last=True,
        )
        lr_scheduler = CosineWarmupScheduler(
            peak_lr=tc.learning_rate,
            min_lr=tc.min_learning_rate,
            warmup_steps=tc.warmup_steps,
            max_steps=tc.max_steps,
        )

        # ── DeepSpeed or Standard Training ──────────────────────────────
        use_deepspeed = HAS_DEEPSPEED and torch.cuda.is_available()

        if use_deepspeed:
            print("[Trainer] Using DeepSpeed ZeRO Stage 2")
            ds_config = self._get_deepspeed_config()
            model, optimizer, _, _ = deepspeed.initialize(
                model=model,
                optimizer=optimizer,
                config=ds_config,
            )
        else:
            model = model.to(self.device)
            # Enable automatic mixed precision for non-DeepSpeed training
            scaler = torch.amp.GradScaler(enabled=(tc.mixed_precision == "fp16"))

        # ── Resume from checkpoint ──────────────────────────────────────
        start_step = 0
        if resume:
            latest_ckpt = Path(tc.checkpoint_dir) / "latest"
            if latest_ckpt.exists():
                print(f"[Trainer] Resuming from {latest_ckpt}")
                model_state = torch.load(latest_ckpt / "model.pt", map_location=self.device)
                if use_deepspeed:
                    model.module.load_state_dict(model_state)
                else:
                    model.load_state_dict(model_state)
                opt_state = torch.load(latest_ckpt / "optimizer.pt", map_location=self.device)
                optimizer.load_state_dict(opt_state)
                with open(latest_ckpt / "metadata.json") as f:
                    meta = json.load(f)
                start_step = meta["step"]
                print(f"[Trainer] Resumed at step {start_step}")
            else:
                print("[Trainer] No checkpoint found, starting fresh")

        # ── Training Loop ───────────────────────────────────────────────
        model.train()
        global_step = start_step
        epoch = 0
        running_loss = 0.0
        tokens_processed = 0
        start_time = time.time()

        print(f"\n[Trainer] Starting training from step {global_step}...")

        while global_step < tc.max_steps:
            epoch += 1
            for batch in dataloader:
                if global_step >= tc.max_steps:
                    break

                input_ids = batch["input_ids"].to(self.device)
                labels = batch["labels"].to(self.device)

                # ── Update learning rate ────────────────────────────────
                current_lr = lr_scheduler.get_lr(global_step)
                for param_group in optimizer.param_groups:
                    param_group["lr"] = current_lr

                # ── Forward pass ────────────────────────────────────────
                if use_deepspeed:
                    logits, _ = model(input_ids)
                    loss = nn.functional.cross_entropy(
                        logits.view(-1, logits.size(-1)),
                        labels.view(-1),
                        ignore_index=-100,
                    )
                    model.backward(loss)
                    model.step()
                else:
                    amp_dtype = torch.bfloat16 if tc.mixed_precision == "bf16" else torch.float16
                    with torch.amp.autocast(device_type=str(self.device), dtype=amp_dtype):
                        logits, _ = model(input_ids)
                        loss = nn.functional.cross_entropy(
                            logits.view(-1, logits.size(-1)),
                            labels.view(-1),
                            ignore_index=-100,
                        )
                        loss = loss / tc.gradient_accumulation_steps

                    scaler.scale(loss).backward()

                    if (global_step + 1) % tc.gradient_accumulation_steps == 0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), tc.max_grad_norm)
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad()

                # ── Logging ─────────────────────────────────────────────
                running_loss += loss.item()
                tokens_processed += input_ids.numel()
                global_step += 1

                if global_step % tc.log_every_n_steps == 0:
                    avg_loss = running_loss / tc.log_every_n_steps
                    elapsed = time.time() - start_time
                    tok_per_sec = tokens_processed / elapsed
                    print(
                        f"  Step {global_step:>7d}/{tc.max_steps} | "
                        f"Loss: {avg_loss:.4f} | "
                        f"LR: {current_lr:.2e} | "
                        f"Tok/s: {tok_per_sec:,.0f} | "
                        f"Epoch: {epoch}"
                    )
                    running_loss = 0.0

                # ── Checkpointing ───────────────────────────────────────
                if global_step % tc.save_every_n_steps == 0:
                    model_to_save = model.module if use_deepspeed else model
                    self._save_checkpoint(
                        model_to_save, optimizer, global_step,
                        loss.item(), tc.checkpoint_dir,
                    )

        # ── Final checkpoint ────────────────────────────────────────────
        model_to_save = model.module if use_deepspeed else model
        self._save_checkpoint(
            model_to_save, optimizer, global_step,
            loss.item(), tc.checkpoint_dir,
        )
        print(f"\n[Trainer] Training complete! Total steps: {global_step}")
        print(f"[Trainer] Final checkpoint: {tc.checkpoint_dir}/latest")


# ── CLI Entry Point ─────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="StoicLM Pre-Training")
    parser.add_argument("--resume", action="store_true", help="Resume from latest checkpoint")
    parser.add_argument("--tokenizer", type=str, default="./data/tokenizer.json")
    parser.add_argument("--local_rank", type=int, default=-1, help="DeepSpeed local rank")
    args = parser.parse_args()

    trainer = PreTrainer()
    trainer.train(tokenizer_path=args.tokenizer, resume=args.resume)
