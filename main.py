"""
StoicLM — Main Entry Point
=============================
Boots all three pillars and starts the interactive CLI.

Usage:
    python main.py                    # Start interactive CLI
    python main.py --no-model         # Start without loading a model (testing)
    python main.py --model-size 7b    # Use the 7B configuration
"""

from __future__ import annotations

import argparse
import sys
import os
import warnings
from pathlib import Path

# Suppress Hugging Face Warnings
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HF_HUB_DISABLE_EXPERIMENTAL_WARNING"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore", category=UserWarning, module="huggingface_hub")

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).parent))

from config import StoicConfig, ModelArchitectureConfig, ModelSize, set_config, get_config


def main():
    parser = argparse.ArgumentParser(description="StoicLM — Truth-Seeking AI Ecosystem")
    parser.add_argument(
        "--no-model", action="store_true",
        help="Start without loading a model (for testing memory/orchestrator)"
    )
    parser.add_argument(
        "--model-size", choices=["3b", "7b"], default="3b",
        help="Model size configuration (default: 3b)"
    )
    parser.add_argument(
        "--checkpoint", type=str, default=None,
        help="Path to model checkpoint directory"
    )
    parser.add_argument(
        "--strictness", type=int, default=3, choices=range(1, 6),
        help="Anti-sycophancy strictness level (1-5, default: 3)"
    )
    args = parser.parse_args()

    # ── Configure ───────────────────────────────────────────────────────
    model_size = ModelSize.STOIC_7B if args.model_size == "7b" else ModelSize.STOIC_3B
    config = StoicConfig(
        model=ModelArchitectureConfig(model_size=model_size),
    )
    config.anti_sycophancy.strictness_level = args.strictness
    if args.checkpoint:
        config.inference.model_checkpoint = args.checkpoint
    set_config(config)

    print("=" * 60)
    print("  StoicLM — Autonomous Local AI Ecosystem")
    print("=" * 60)
    if config.inference.use_ollama:
        print(f"  Backend:           Ollama ({config.inference.ollama_model})")
    elif config.inference.use_gguf:
        print(f"  Backend:           GGUF (llama.cpp, 4-bit quantized)")
        print(f"  Model:             {config.inference.gguf_repo_id}")
        print(f"  File:              {config.inference.gguf_filename}")
    elif config.inference.use_hf_fallback:
        print(f"  Backend:           HuggingFace ({config.inference.hf_model_id})")
    else:
        print(f"  Backend:           Custom StoicTransformer ({model_size.value})")
    print(f"  Anti-Sycophancy:   Level {config.anti_sycophancy.strictness_level}")
    print(f"  Memory DB:         {config.memory.sqlite_db_path}")
    print(f"  Vector Store:      {config.memory.chroma_db_path}")
    print("=" * 60)

    # ── Pillar 1: Inference Engine ──────────────────────────────────────
    inference_engine = None
    if not args.no_model:
        try:
            from pillar1_inference.anti_sycophancy import AntiSycophancyLayer
            from pillar1_inference.llm_inference import InferenceEngine

            anti_syc = AntiSycophancyLayer(config.anti_sycophancy)
            inference_engine = InferenceEngine(config=config, anti_sycophancy=anti_syc)
            inference_engine.load_model()
        except Exception as e:
            print(f"\n[Warning] Could not load model: {e}")
            print("[Warning] Starting without inference engine. Use --no-model to suppress.\n")
            inference_engine = None
    else:
        print("\n[Info] Running without model (--no-model flag set)\n")

    # ── Pillar 2: Memory Engine ─────────────────────────────────────────
    from pillar2_memory.memory_engine import MemoryManager
    memory = MemoryManager(config=config, inference_engine=inference_engine)

    # ── Advanced RAG Pipeline ───────────────────────────────────────────
    from pillar2_memory.document_rag import DocumentRAG
    document_rag = DocumentRAG(chroma_client=memory.timeline._chroma_client)

    # ── Pillar 3: Orchestrator ──────────────────────────────────────────
    from tools.tool_registry import ToolRegistry
    from pillar3_orchestrator.orchestrator import Orchestrator
    from tools.knowledge_search import build_knowledge_search_tool

    tool_registry = ToolRegistry()
    tool_registry.register_defaults()
    tool_registry.register(build_knowledge_search_tool(document_rag))

    orchestrator = Orchestrator(
        inference_engine=inference_engine,
        tool_registry=tool_registry,
        config=config.orchestrator,
    )

    # ── Start CLI ───────────────────────────────────────────────────────
    from stoic_cli import StoicCLI

    cli = StoicCLI(
        inference_engine=inference_engine,
        memory=memory,
        orchestrator=orchestrator,
        document_rag=document_rag,
    )
    cli.run()


if __name__ == "__main__":
    main()
