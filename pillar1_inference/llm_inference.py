"""
StoicLM — Local Inference Engine
==================================
Loads a trained StoicTransformer checkpoint OR a quantized GGUF model and
provides a clean inference API for the rest of the ecosystem.

Supported Backends (in priority order):
    1. GGUF via llama-cpp-python  (default — 4-bit quantized, fits 16GB RAM)
    2. HuggingFace transformers   (fallback for quick testing)
    3. Custom StoicTransformer     (for self-trained models)

Usage:
    from pillar1_inference.llm_inference import InferenceEngine
    
    engine = InferenceEngine()
    response = engine.chat([
        {"role": "user", "content": "Is using a blockchain for a todo app a good idea?"}
    ])
"""

from __future__ import annotations

import json
import os
import time
import logging
import requests
from pathlib import Path
from typing import Generator, Optional

# Suppress verbose library warnings
logging.getLogger("transformers").setLevel(logging.ERROR)
os.environ["LLAMA_CPP_LOG_LEVEL"] = "ERROR"

import torch

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import StoicConfig, get_config


class InferenceEngine:
    """
    The central inference engine for StoicLM.
    
    Supports three backends:
        1. GGUF (llama.cpp)    — primary, 4-bit quantized, CPU-friendly
        2. HuggingFace         — fallback for quick testing  
        3. Custom Transformer  — for self-trained StoicTransformer checkpoints
    
    Args:
        config: StoicConfig (uses inference and model sections)
        anti_sycophancy: Optional AntiSycophancyLayer instance (injected by main.py)
    """

    def __init__(
        self,
        config: Optional[StoicConfig] = None,
        anti_sycophancy=None,
    ):
        self.config = config or get_config()
        self.anti_sycophancy = anti_sycophancy
        self.model = None
        self.tokenizer = None
        self.device = self._resolve_device()
        self._is_loaded = False
        self._backend = None  # "gguf", "hf", or "custom"

    def _resolve_device(self) -> torch.device:
        """Determine the best available compute device."""
        device_str = self.config.inference.device
        if device_str == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return torch.device("mps")
            return torch.device("cpu")
        return torch.device(device_str)

    # ════════════════════════════════════════════════════════════════════
    # MODEL LOADING
    # ════════════════════════════════════════════════════════════════════

    def load_model(
        self,
        checkpoint_path: Optional[str] = None,
        tokenizer_path: Optional[str] = None,
    ) -> None:
        """
        Load a model using the configured backend.
        
        Priority: GGUF > HuggingFace > Custom StoicTransformer
        """
        inf = self.config.inference

        # ── Backend 1: Ollama Local API ─────────────────────────────────
        if hasattr(inf, "use_ollama") and inf.use_ollama:
            self._load_ollama()
            return

        # ── Backend 2: GGUF via llama-cpp-python ────────────────────────
        if inf.use_gguf:
            self._load_gguf()
            return

        # ── Backend 3: HuggingFace transformers ─────────────────────────
        if inf.use_hf_fallback:
            self._load_hf()
            return

        # ── Backend 3: Custom StoicTransformer ──────────────────────────
        self._load_custom(checkpoint_path, tokenizer_path)

    def _load_ollama(self) -> None:
        """Verify Ollama is running and load backend state."""
        inf = self.config.inference
        model = inf.ollama_model
        
        print(f"[Inference] Checking Ollama Local Engine for model: {model}...")
        try:
            res = requests.get("http://localhost:11434/api/tags", timeout=5)
            if res.status_code == 200:
                tags = res.json().get("models", [])
                if not any(t.get("name", "").startswith(model) for t in tags):
                    print(f"[Warning] Ollama is running, but {model} might not be pulled.")
                    print(f"[Warning] Please run `ollama run {model}` in your terminal.")
            self._backend = "ollama"
            self._is_loaded = True
            print("[Inference] Ollama backend verified and ready!")
        except requests.exceptions.RequestException:
            print("[Inference] ERROR: Could not connect to Ollama.")
            print("[Inference] Please ensure Ollama is installed and running.")

    def _load_gguf(self) -> None:
        """Load a GGUF quantized model via llama-cpp-python."""
        inf = self.config.inference

        try:
            from llama_cpp import Llama
        except ImportError:
            print("[Inference] ERROR: llama-cpp-python not installed.")
            print("[Inference] Install with: uv add llama-cpp-python")
            return

        # ── Download the GGUF file if not cached ────────────────────────
        from huggingface_hub import hf_hub_download

        print(f"[Inference] Loading GGUF model: {inf.gguf_repo_id}")
        print(f"[Inference]   File: {inf.gguf_filename}")
        print(f"[Inference]   Quantization: Q4_K_M (4-bit, ~4.9GB)")

        model_path = hf_hub_download(
            repo_id=inf.gguf_repo_id,
            filename=inf.gguf_filename,
        )
        print(f"[Inference]   Cached at: {model_path}")

        # ── Auto-detect CPU threads ─────────────────────────────────────
        n_threads = inf.gguf_n_threads
        if n_threads <= 0:
            n_threads = max(1, os.cpu_count() - 2)  # leave 2 cores for OS

        print(f"[Inference]   Context window: {inf.gguf_n_ctx} tokens")
        print(f"[Inference]   CPU threads: {n_threads}")
        print(f"[Inference]   GPU layers: {inf.gguf_n_gpu_layers}")
        print("[Inference] Loading model into memory (this may take 30-60s on first run)...")

        t0 = time.time()
        self.model = Llama(
            model_path=model_path,
            n_ctx=inf.gguf_n_ctx,
            n_threads=n_threads,
            n_gpu_layers=inf.gguf_n_gpu_layers,
            verbose=False,
            chat_format="llama-3",
        )
        load_time = time.time() - t0

        self._backend = "gguf"
        self._is_loaded = True
        print(f"[Inference] GGUF Model loaded in {load_time:.1f}s — Ready!")

    def _load_hf(self) -> None:
        """Load a HuggingFace transformers model."""
        inf = self.config.inference
        hf_id = inf.hf_model_id
        print(f"[Inference] USING HUGGING FACE FALLBACK: {hf_id}")

        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(hf_id)
            self.model = AutoModelForCausalLM.from_pretrained(
                hf_id,
                device_map=self.device,
                torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            )
            self.model.eval()
            self._backend = "hf"
            self._is_loaded = True
            print("[Inference] HF Model ready for inference")
        except ImportError:
            print("[Inference] ERROR: 'transformers' not found. Install with: uv add transformers accelerate")

    def _load_custom(self, checkpoint_path=None, tokenizer_path=None) -> None:
        """Load a custom StoicTransformer checkpoint."""
        from pillar1_inference.model_architecture import StoicTransformer
        from pillar1_inference.tokenizer_trainer import StoicTokenizerTrainer

        ckpt_path = Path(checkpoint_path or self.config.inference.model_checkpoint)
        tok_path = tokenizer_path or str(
            Path(self.config.inference.model_checkpoint).parent.parent / "tokenizer.json"
        )

        print(f"[Inference] Loading custom StoicTransformer from {ckpt_path}")

        meta_file = ckpt_path / "metadata.json"
        if meta_file.exists():
            with open(meta_file) as f:
                meta = json.load(f)
            from config import ModelArchitectureConfig
            model_config = ModelArchitectureConfig(**meta["model_config"])
        else:
            model_config = self.config.model

        self.model = StoicTransformer(model_config)

        model_file = ckpt_path / "model.pt"
        if model_file.exists():
            state_dict = torch.load(model_file, map_location=self.device, weights_only=True)
            self.model.load_state_dict(state_dict)
            print(f"[Inference] Weights loaded ({self.model.count_parameters():,} params)")
        else:
            print(f"[Inference] WARNING: No model.pt at {ckpt_path}, using random weights")

        self.model = self.model.to(self.device)
        self.model.eval()

        if Path(tok_path).exists():
            self.tokenizer = StoicTokenizerTrainer.load(tok_path)

        self._backend = "custom"
        self._is_loaded = True
        print("[Inference] Custom model ready")

    # ════════════════════════════════════════════════════════════════════
    # INFERENCE API
    # ════════════════════════════════════════════════════════════════════

    def _ensure_loaded(self) -> None:
        """Ensure the model is loaded before inference."""
        if not self._is_loaded:
            self.load_model()

    def generate(
        self,
        prompt: str,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        repetition_penalty: Optional[float] = None,
    ) -> str:
        """
        Generate text from a raw prompt string.
        
        Routes to the appropriate backend automatically.
        """
        self._ensure_loaded()
        inf = self.config.inference

        # ── Ollama Backend ──────────────────────────────────────────────
        if self._backend == "ollama":
            payload = {
                "model": inf.ollama_model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": temperature if temperature is not None else inf.temperature,
                }
            }
            try:
                res = requests.post("http://localhost:11434/api/generate", json=payload, timeout=300)
                res.raise_for_status()
                return res.json().get("response", "").strip()
            except Exception as e:
                return f"[Ollama Error] {e}"

        # ── GGUF Backend ────────────────────────────────────────────────
        if self._backend == "gguf":
            output = self.model(
                prompt,
                max_tokens=max_new_tokens or inf.max_new_tokens,
                temperature=temperature if temperature is not None else inf.temperature,
                top_k=top_k if top_k is not None else inf.top_k,
                top_p=top_p if top_p is not None else inf.top_p,
                repeat_penalty=repetition_penalty or inf.repetition_penalty,
                echo=False,
            )
            return output["choices"][0]["text"].strip()

        # ── HuggingFace Backend ─────────────────────────────────────────
        if self._backend == "hf":
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
            with torch.inference_mode():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens or inf.max_new_tokens,
                    temperature=temperature if temperature is not None else inf.temperature,
                    top_k=top_k if top_k is not None else inf.top_k,
                    top_p=top_p if top_p is not None else inf.top_p,
                    repetition_penalty=repetition_penalty or inf.repetition_penalty,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )
            gen_ids = outputs[0][inputs.input_ids.shape[1]:]
            return self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

        # ── Custom StoicTransformer Backend ─────────────────────────────
        from pillar1_inference.tokenizer_trainer import SPECIAL_TOKEN_MAP

        encoded = self.tokenizer.encode(prompt)
        input_ids = torch.tensor([encoded.ids], dtype=torch.long, device=self.device)

        with torch.inference_mode():
            output_ids = self.model.generate(
                input_ids,
                max_new_tokens=max_new_tokens or inf.max_new_tokens,
                temperature=temperature if temperature is not None else inf.temperature,
                top_k=top_k if top_k is not None else inf.top_k,
                top_p=top_p if top_p is not None else inf.top_p,
                repetition_penalty=repetition_penalty or inf.repetition_penalty,
                eos_token_id=SPECIAL_TOKEN_MAP.get("<|eos|>"),
            )

        generated_ids = output_ids[0, input_ids.shape[1]:].tolist()
        eos_id = SPECIAL_TOKEN_MAP.get("<|eos|>")
        if eos_id is not None and eos_id in generated_ids:
            generated_ids = generated_ids[:generated_ids.index(eos_id)]

        return self.tokenizer.decode(generated_ids).strip()

    def _process_multimodal_messages(self, messages: list[dict]) -> list[dict]:
        """Extract __IMAGE_BASE64__ strings and format for Ollama."""
        processed = []
        for m in messages:
            content = m.get("content", "")
            if isinstance(content, str) and "__IMAGE_BASE64__:" in content:
                parts = content.split("__IMAGE_BASE64__:")
                text_part = parts[0].strip()
                img_part = parts[1].strip()
                
                new_msg = {
                    "role": m["role"],
                    "content": text_part if text_part else "Analyze this image:",
                    "images": [img_part]
                }
                processed.append(new_msg)
            else:
                processed.append(m.copy())
        return processed

    def chat(
        self,
        messages: list[dict],
        system_prompt: Optional[str] = None,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        skip_anti_sycophancy: bool = False,
    ) -> str:
        """
        Generate a response in a multi-turn chat conversation.
        
        Applies the anti-sycophancy alignment layer if configured.
        """
        self._ensure_loaded()

        # ── Inject anti-sycophancy system prompt ────────────────────────
        if self.anti_sycophancy is not None and not skip_anti_sycophancy:
            messages = self.anti_sycophancy.inject_system_prompt(messages, system_prompt)
        elif system_prompt:
            messages = [{"role": "system", "content": system_prompt}] + [
                m for m in messages if m["role"] != "system"
            ]

        # ── Ollama Backend ──────────────────────────────────────────────
        if self._backend == "ollama":
            inf = self.config.inference
            messages = self._process_multimodal_messages(messages)
            payload = {
                "model": inf.ollama_model,
                "messages": messages,
                "stream": False,
                "options": {
                    "temperature": temperature if temperature is not None else inf.temperature,
                }
            }
            try:
                res = requests.post("http://localhost:11434/api/chat", json=payload, timeout=300)
                res.raise_for_status()
                response = res.json().get("message", {}).get("content", "").strip()
            except Exception as e:
                response = f"[Ollama Error] {e}"
                
            if self.anti_sycophancy is not None and not skip_anti_sycophancy:
                response = self.anti_sycophancy.filter_response(response)
            return response

        # ── GGUF Backend — uses native chat API ─────────────────────────
        if self._backend == "gguf":
            inf = self.config.inference
            result = self.model.create_chat_completion(
                messages=messages,
                max_tokens=max_new_tokens or inf.max_new_tokens,
                temperature=temperature if temperature is not None else inf.temperature,
                top_k=inf.top_k,
                top_p=inf.top_p,
                repeat_penalty=inf.repetition_penalty,
            )
            response = result["choices"][0]["message"]["content"].strip()

            if self.anti_sycophancy is not None and not skip_anti_sycophancy:
                response = self.anti_sycophancy.filter_response(response)
            return response

        # ── HuggingFace Backend ─────────────────────────────────────────
        if self._backend == "hf":
            prompt = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            response = self.generate(
                prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
            )
            if self.anti_sycophancy is not None and not skip_anti_sycophancy:
                response = self.anti_sycophancy.filter_response(response)
            return response

        # ── Custom StoicTransformer Backend ──────────────────────────────
        from pillar1_inference.tokenizer_trainer import format_chat_messages, SPECIAL_TOKEN_MAP

        token_ids = format_chat_messages(
            messages, self.tokenizer, add_generation_prompt=True
        )
        input_ids = torch.tensor([token_ids], dtype=torch.long, device=self.device)

        inf = self.config.inference
        with torch.inference_mode():
            output_ids = self.model.generate(
                input_ids,
                max_new_tokens=max_new_tokens or inf.max_new_tokens,
                temperature=temperature if temperature is not None else inf.temperature,
                top_k=inf.top_k,
                top_p=inf.top_p,
                repetition_penalty=inf.repetition_penalty,
                eos_token_id=SPECIAL_TOKEN_MAP.get("<|end_turn|>"),
            )

        generated_ids = output_ids[0, len(token_ids):].tolist()
        end_turn_id = SPECIAL_TOKEN_MAP.get("<|end_turn|>")
        if end_turn_id is not None and end_turn_id in generated_ids:
            generated_ids = generated_ids[:generated_ids.index(end_turn_id)]

        response = self.tokenizer.decode(generated_ids).strip()

        if self.anti_sycophancy is not None:
            response = self.anti_sycophancy.filter_response(response)
        return response

    def chat_streaming(
        self,
        messages: list[dict],
        system_prompt: Optional[str] = None,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        skip_anti_sycophancy: bool = False,
    ):
        """
        Stream generated tokens in a multi-turn chat conversation.
        """
        from typing import Generator
        
        self._ensure_loaded()

        # ── Inject anti-sycophancy system prompt ────────────────────────
        if self.anti_sycophancy is not None and not skip_anti_sycophancy:
            messages = self.anti_sycophancy.inject_system_prompt(messages, system_prompt)
        elif system_prompt:
            messages = [{"role": "system", "content": system_prompt}] + [
                m for m in messages if m["role"] != "system"
            ]

        # ── Ollama Backend ──────────────────────────────────────────────
        if self._backend == "ollama":
            inf = self.config.inference
            messages = self._process_multimodal_messages(messages)
            payload = {
                "model": inf.ollama_model,
                "messages": messages,
                "stream": True,
                "options": {
                    "temperature": temperature if temperature is not None else inf.temperature,
                }
            }
            
            def _ollama_gen():
                try:
                    res = requests.post("http://localhost:11434/api/chat", json=payload, stream=True, timeout=60)
                    for line in res.iter_lines():
                        if line:
                            data = json.loads(line)
                            if "message" in data and "content" in data["message"]:
                                yield data["message"]["content"]
                except Exception:
                    pass
            
            gen = _ollama_gen()
            if self.anti_sycophancy is not None and not skip_anti_sycophancy:
                yield from self.anti_sycophancy.filter_stream(gen)
            else:
                yield from gen
            return

        # ── GGUF Backend ───────────────────────────────────────────────
        if self._backend == "gguf":
            inf = self.config.inference
            
            def _gguf_gen():
                stream = self.model.create_chat_completion(
                    messages=messages,
                    max_tokens=max_new_tokens or inf.max_new_tokens,
                    temperature=temperature if temperature is not None else inf.temperature,
                    top_k=inf.top_k,
                    top_p=inf.top_p,
                    repeat_penalty=inf.repetition_penalty,
                    stream=True,
                )
                for chunk in stream:
                    delta = chunk["choices"][0].get("delta", {})
                    if "content" in delta:
                        yield delta["content"]
                        
            gen = _gguf_gen()
            if self.anti_sycophancy is not None and not skip_anti_sycophancy:
                yield from self.anti_sycophancy.filter_stream(gen)
            else:
                yield from gen
            return

        # ── Fallback ────────────────────────────────────────────────────
        # For HF or custom backends without native streaming chat, fallback to synchronous
        full_response = self.chat(messages, system_prompt, max_new_tokens, temperature, skip_anti_sycophancy)
        yield full_response

    def generate_streaming(
        self,
        prompt: str,
        max_new_tokens: Optional[int] = None,
    ) -> Generator[str, None, None]:
        """
        Stream generated tokens one at a time.
        
        Yields each token as it's generated — useful for real-time CLI display.
        """
        self._ensure_loaded()
        inf = self.config.inference

        # ── Ollama Streaming ────────────────────────────────────────────
        if self._backend == "ollama":
            payload = {
                "model": inf.ollama_model,
                "prompt": prompt,
                "stream": True,
                "options": {
                    "temperature": inf.temperature,
                }
            }
            try:
                res = requests.post("http://localhost:11434/api/generate", json=payload, stream=True, timeout=60)
                for line in res.iter_lines():
                    if line:
                        data = json.loads(line)
                        if "response" in data:
                            yield data["response"]
            except Exception:
                pass
            return

        # ── GGUF streaming ──────────────────────────────────────────────
        if self._backend == "gguf":
            stream = self.model(
                prompt,
                max_tokens=max_new_tokens or inf.max_new_tokens,
                temperature=inf.temperature,
                top_k=inf.top_k,
                top_p=inf.top_p,
                repeat_penalty=inf.repetition_penalty,
                echo=False,
                stream=True,
            )
            for chunk in stream:
                token = chunk["choices"][0]["text"]
                if token:
                    yield token
            return

        # ── Custom StoicTransformer streaming ───────────────────────────
        if self._backend == "custom":
            from pillar1_inference.tokenizer_trainer import SPECIAL_TOKEN_MAP

            encoded = self.tokenizer.encode(prompt)
            input_ids = torch.tensor([encoded.ids], dtype=torch.long, device=self.device)

            kv_caches = None
            start_pos = 0

            with torch.inference_mode():
                logits, kv_caches = self.model.forward(input_ids, kv_caches=None, start_pos=0)
                next_logits = logits[:, -1, :]
                start_pos = input_ids.shape[1]

                max_tokens = max_new_tokens or inf.max_new_tokens
                eos_id = SPECIAL_TOKEN_MAP.get("<|eos|>")

                for _ in range(max_tokens):
                    scaled = next_logits / max(inf.temperature, 1e-8)
                    probs = torch.softmax(scaled, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)

                    token_id = next_token.item()
                    if eos_id is not None and token_id == eos_id:
                        break

                    token_text = self.tokenizer.decode([token_id])
                    yield token_text

                    logits, kv_caches = self.model.forward(
                        next_token, kv_caches=kv_caches, start_pos=start_pos
                    )
                    next_logits = logits[:, -1, :]
                    start_pos += 1

    # ════════════════════════════════════════════════════════════════════
    # METADATA
    # ════════════════════════════════════════════════════════════════════

    def get_model_info(self) -> dict:
        """Return model metadata for debugging/display."""
        if not self._is_loaded:
            return {"status": "not_loaded"}

        if self._backend == "gguf":
            inf = self.config.inference
            return {
                "status": "loaded",
                "backend": "gguf (llama.cpp)",
                "model": inf.gguf_repo_id,
                "file": inf.gguf_filename,
                "quantization": "Q4_K_M (4-bit)",
                "context_window": inf.gguf_n_ctx,
            }

        if self._backend == "hf":
            return {
                "status": "loaded",
                "backend": "huggingface",
                "device": str(self.device),
                "model": self.config.inference.hf_model_id,
            }

        return {
            "status": "loaded",
            "backend": "custom_stoic_transformer",
            "device": str(self.device),
            "parameters": self.model.count_parameters(),
            "model_size": self.config.model.model_size.value,
            "hidden_dim": self.config.model.hidden_dim,
            "n_layers": self.config.model.n_layers,
            "n_heads": self.config.model.n_heads,
            "n_kv_heads": self.config.model.n_kv_heads,
            "vocab_size": self.config.model.vocab_size,
            "max_seq_len": self.config.model.max_seq_len,
        }
