"""
StoicLM — BPE Tokenizer Training Pipeline
============================================
Trains a Byte-Pair Encoding tokenizer from scratch using the HuggingFace
`tokenizers` library (Rust-backed, extremely fast).

The tokenizer learns subword merges from your corpus and produces a vocab
file that the StoicTransformer uses for token embedding.

Features:
    - Configurable vocab size (default 32,000)
    - Special tokens for chat formatting (<|system|>, <|user|>, <|assistant|>)
    - Byte-fallback for out-of-vocabulary characters
    - Saves in HuggingFace-compatible JSON format

Usage:
    # Train from a text corpus directory
    python -m pillar1_inference.tokenizer_trainer \\
        --corpus_dir ./data/train_corpus \\
        --output_path ./data/tokenizer.json \\
        --vocab_size 32000
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Iterator, Optional

from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders
from tokenizers.normalizers import NFKC


# ── Special Tokens ──────────────────────────────────────────────────────
# These tokens serve specific roles in the StoicLM chat template:
#   <|bos|>        — Beginning of sequence (prepended to every input)
#   <|eos|>        — End of sequence (model learns to emit this to stop)
#   <|pad|>        — Padding for batch alignment
#   <|system|>     — Marks the start of a system prompt block
#   <|user|>       — Marks the start of a user message
#   <|assistant|>  — Marks the start of an assistant response

SPECIAL_TOKENS = [
    "<|bos|>",
    "<|eos|>",
    "<|pad|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|end_turn|>",
]

# Maps token strings to their reserved IDs (always the first N IDs in vocab)
SPECIAL_TOKEN_MAP = {token: idx for idx, token in enumerate(SPECIAL_TOKENS)}


class StoicTokenizerTrainer:
    """
    Trains a BPE tokenizer from a text corpus.
    
    The tokenizer uses:
        - BPE model with byte-level fallback (handles any Unicode input)
        - NFKC normalization (canonical Unicode form)
        - Whitespace + punctuation pre-tokenization (GPT-style splitting)
        - ByteLevel decoder for proper detokenization
    
    Args:
        vocab_size: Target vocabulary size (including special tokens)
        min_frequency: Minimum frequency for a merge to be learned
    """

    def __init__(
        self,
        vocab_size: int = 32_000,
        min_frequency: int = 2,
    ):
        self.vocab_size = vocab_size
        self.min_frequency = min_frequency
        self.tokenizer: Optional[Tokenizer] = None

    def _iter_corpus_files(self, corpus_dir: str) -> Iterator[str]:
        """
        Iterate over all text files in a corpus directory.
        
        Supports: .txt, .jsonl (extracts 'text' field), .md
        Walks subdirectories recursively.
        """
        corpus_path = Path(corpus_dir)
        if not corpus_path.exists():
            raise FileNotFoundError(f"Corpus directory not found: {corpus_dir}")

        # Collect all text file paths
        extensions = {".txt", ".md", ".jsonl", ".json"}
        files = sorted([
            str(f) for f in corpus_path.rglob("*")
            if f.suffix.lower() in extensions and f.is_file()
        ])

        if not files:
            raise ValueError(f"No text files found in {corpus_dir}")

        print(f"[Tokenizer] Found {len(files)} corpus files in {corpus_dir}")
        return iter(files)

    def train(self, corpus_dir: str) -> Tokenizer:
        """
        Train the BPE tokenizer on a corpus directory.
        
        Args:
            corpus_dir: Path to directory containing training text files
        
        Returns:
            Trained Tokenizer object
        """
        print(f"[Tokenizer] Training BPE tokenizer with vocab_size={self.vocab_size}")

        # ── Build the tokenizer pipeline ────────────────────────────────
        # 1. Model: BPE (Byte-Pair Encoding)
        tokenizer = Tokenizer(models.BPE(unk_token=None))

        # 2. Normalizer: NFKC (compatibility decomposition + canonical composition)
        tokenizer.normalizer = NFKC()

        # 3. Pre-tokenizer: ByteLevel (splits on whitespace boundaries,
        #    maps all bytes to visible Unicode chars for byte-fallback)
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)

        # 4. Decoder: ByteLevel (reverses the byte mapping for detokenization)
        tokenizer.decoder = decoders.ByteLevel()

        # ── Configure the trainer ───────────────────────────────────────
        trainer = trainers.BpeTrainer(
            vocab_size=self.vocab_size,
            min_frequency=self.min_frequency,
            special_tokens=SPECIAL_TOKENS,
            show_progress=True,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )

        # ── Train on corpus files ───────────────────────────────────────
        files = list(self._iter_corpus_files(corpus_dir))
        tokenizer.train(files=files, trainer=trainer)

        self.tokenizer = tokenizer
        print(f"[Tokenizer] Training complete. Vocab size: {tokenizer.get_vocab_size()}")
        return tokenizer

    def save(self, output_path: str) -> None:
        """Save the trained tokenizer to a JSON file."""
        if self.tokenizer is None:
            raise RuntimeError("Tokenizer not trained yet. Call train() first.")

        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        self.tokenizer.save(str(output))

        # Also save the special token map as a separate metadata file
        meta_path = output.parent / "tokenizer_config.json"
        meta = {
            "vocab_size": self.tokenizer.get_vocab_size(),
            "special_tokens": SPECIAL_TOKEN_MAP,
            "model_type": "bpe",
            "framework": "stoiclm",
        }
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        print(f"[Tokenizer] Saved to {output_path}")
        print(f"[Tokenizer] Config saved to {meta_path}")

    @staticmethod
    def load(tokenizer_path: str) -> Tokenizer:
        """Load a previously trained tokenizer from JSON."""
        if not Path(tokenizer_path).exists():
            raise FileNotFoundError(f"Tokenizer not found: {tokenizer_path}")
        tokenizer = Tokenizer.from_file(tokenizer_path)
        print(f"[Tokenizer] Loaded tokenizer with vocab_size={tokenizer.get_vocab_size()}")
        return tokenizer


# ── Chat Template Formatting ────────────────────────────────────────────

def format_chat_messages(
    messages: list[dict],
    tokenizer: Tokenizer,
    add_generation_prompt: bool = True,
) -> list[int]:
    """
    Format a list of chat messages into token IDs using our chat template.
    
    Template format:
        <|bos|>
        <|system|> {system_message} <|end_turn|>
        <|user|> {user_message} <|end_turn|>
        <|assistant|> {assistant_message} <|end_turn|>
        ...
    
    Args:
        messages: List of {"role": "system"|"user"|"assistant", "content": "..."}
        tokenizer: Trained StoicLM tokenizer
        add_generation_prompt: If True, append <|assistant|> at end (for generation)
    
    Returns:
        List of token IDs
    """
    # Role → special token mapping
    role_tokens = {
        "system": SPECIAL_TOKEN_MAP["<|system|>"],
        "user": SPECIAL_TOKEN_MAP["<|user|>"],
        "assistant": SPECIAL_TOKEN_MAP["<|assistant|>"],
    }
    end_turn_id = SPECIAL_TOKEN_MAP["<|end_turn|>"]
    bos_id = SPECIAL_TOKEN_MAP["<|bos|>"]

    token_ids = [bos_id]

    for message in messages:
        role = message["role"]
        content = message["content"]

        # Add role marker
        token_ids.append(role_tokens[role])

        # Encode content
        encoded = tokenizer.encode(f" {content}")
        token_ids.extend(encoded.ids)

        # Add end-of-turn marker
        token_ids.append(end_turn_id)

    # Optionally add generation prompt (assistant is about to speak)
    if add_generation_prompt:
        token_ids.append(role_tokens["assistant"])

    return token_ids


# ── CLI Entry Point ─────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the StoicLM BPE tokenizer")
    parser.add_argument(
        "--corpus_dir", type=str, required=True,
        help="Path to directory containing training text files"
    )
    parser.add_argument(
        "--output_path", type=str, default="./data/tokenizer.json",
        help="Output path for the trained tokenizer"
    )
    parser.add_argument(
        "--vocab_size", type=int, default=32_000,
        help="Target vocabulary size"
    )

    args = parser.parse_args()

    trainer = StoicTokenizerTrainer(vocab_size=args.vocab_size)
    trainer.train(args.corpus_dir)
    trainer.save(args.output_path)
