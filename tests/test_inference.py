"""
StoicLM — Inference Tests
============================
Tests for Pillar 1: Model architecture, anti-sycophancy layer, and
inference engine.
"""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import ModelArchitectureConfig, ModelSize, AntiSycophancyConfig


# ============================================================================
# Model Architecture Tests
# ============================================================================

class TestRMSNorm:
    """Test the RMSNorm component."""

    def test_output_shape(self):
        from pillar1_inference.model_architecture import RMSNorm
        norm = RMSNorm(dim=64)
        x = torch.randn(2, 10, 64)
        out = norm(x)
        assert out.shape == x.shape, f"Expected {x.shape}, got {out.shape}"

    def test_normalization_magnitude(self):
        from pillar1_inference.model_architecture import RMSNorm
        norm = RMSNorm(dim=128)
        x = torch.randn(1, 5, 128) * 100  # Large values
        out = norm(x)
        # After normalization, values should be much smaller
        assert out.abs().mean() < x.abs().mean(), "RMSNorm should reduce magnitude"

    def test_learnable_weight(self):
        from pillar1_inference.model_architecture import RMSNorm
        norm = RMSNorm(dim=32)
        params = list(norm.parameters())
        assert len(params) == 1, "RMSNorm should have exactly one learnable parameter"
        assert params[0].shape == (32,), f"Weight shape should be (32,), got {params[0].shape}"


class TestRotaryEmbeddings:
    """Test the RoPE implementation."""

    def test_frequency_shape(self):
        from pillar1_inference.model_architecture import precompute_rope_frequencies
        cos_f, sin_f = precompute_rope_frequencies(dim=64, max_seq_len=128)
        assert cos_f.shape == (128, 32), f"Expected (128, 32), got {cos_f.shape}"
        assert sin_f.shape == (128, 32), f"Expected (128, 32), got {sin_f.shape}"

    def test_apply_rotary(self):
        from pillar1_inference.model_architecture import (
            precompute_rope_frequencies, apply_rotary_embeddings
        )
        cos_f, sin_f = precompute_rope_frequencies(dim=64, max_seq_len=32)
        x = torch.randn(1, 4, 10, 64)  # [batch, heads, seq, dim]
        out = apply_rotary_embeddings(x, cos_f, sin_f)
        assert out.shape == x.shape, "RoPE should preserve tensor shape"

    def test_position_zero_identity(self):
        """At position 0, cos=1 and sin=0, so rotation should be close to identity."""
        from pillar1_inference.model_architecture import (
            precompute_rope_frequencies, apply_rotary_embeddings
        )
        cos_f, sin_f = precompute_rope_frequencies(dim=64, max_seq_len=1)
        x = torch.randn(1, 1, 1, 64)
        out = apply_rotary_embeddings(x, cos_f, sin_f)
        # At position 0, cos(0)=1, sin(0)=0, so output ≈ input
        assert torch.allclose(out, x, atol=1e-5), "RoPE at position 0 should be near-identity"


class TestStoicTransformer:
    """Test the full StoicTransformer model."""

    @pytest.fixture
    def small_config(self):
        """Create a tiny model config for fast testing."""
        return ModelArchitectureConfig(
            model_size=ModelSize.STOIC_3B,
            vocab_size=256,
            max_seq_len=64,
            hidden_dim=128,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
        )

    def test_forward_pass(self, small_config):
        from pillar1_inference.model_architecture import StoicTransformer
        model = StoicTransformer(small_config)
        input_ids = torch.randint(0, 256, (1, 16))
        logits, kv_caches = model(input_ids)

        assert logits.shape == (1, 16, 256), f"Expected (1, 16, 256), got {logits.shape}"
        assert len(kv_caches) == 2, f"Expected 2 KV caches (one per layer), got {len(kv_caches)}"

    def test_kv_cache_generation(self, small_config):
        from pillar1_inference.model_architecture import StoicTransformer
        model = StoicTransformer(small_config)
        model.eval()

        # Prefill
        input_ids = torch.randint(0, 256, (1, 8))
        logits1, kv_caches = model(input_ids, start_pos=0)

        # Decode one step with cache
        next_token = torch.randint(0, 256, (1, 1))
        logits2, kv_caches2 = model(next_token, kv_caches=kv_caches, start_pos=8)

        assert logits2.shape == (1, 1, 256), f"Single-token decode should produce (1, 1, 256)"
        # KV cache should now have 9 entries (8 prefill + 1 decode)
        assert kv_caches2[0][0].shape[2] == 9, "KV cache should grow by 1"

    def test_generate(self, small_config):
        from pillar1_inference.model_architecture import StoicTransformer
        model = StoicTransformer(small_config)
        model.eval()

        input_ids = torch.randint(0, 256, (1, 4))
        with torch.no_grad():
            output = model.generate(input_ids, max_new_tokens=10, temperature=0.8)

        assert output.shape[1] <= 14, f"Output should be at most 4 + 10 = 14 tokens"
        assert output.shape[1] > 4, "Should have generated at least one token"

    def test_parameter_count(self, small_config):
        from pillar1_inference.model_architecture import StoicTransformer
        model = StoicTransformer(small_config)
        count = model.count_parameters()
        assert count > 0, "Model should have parameters"
        # Small model should have relatively few parameters
        assert count < 50_000_000, f"Tiny model too large: {count:,} params"

    def test_weight_tying(self, small_config):
        from pillar1_inference.model_architecture import StoicTransformer
        model = StoicTransformer(small_config)
        # output_head.weight should be the same tensor as token_embedding.weight
        assert model.output_head.weight is model.token_embedding.weight, \
            "Output head and embedding weights should be tied"


# ============================================================================
# Anti-Sycophancy Tests
# ============================================================================

class TestAntiSycophancy:
    """Test the anti-sycophancy alignment layer."""

    @pytest.fixture
    def layer(self):
        from pillar1_inference.anti_sycophancy import AntiSycophancyLayer
        config = AntiSycophancyConfig(strictness_level=3)
        return AntiSycophancyLayer(config)

    def test_system_prompt_injection(self, layer):
        messages = [{"role": "user", "content": "Hello"}]
        result = layer.inject_system_prompt(messages)
        # Should have system message prepended
        assert result[0]["role"] == "system"
        assert "truth" in result[0]["content"].lower() or "stoic" in result[0]["content"].lower()
        # Original user message preserved
        assert result[-1]["role"] == "user"
        assert result[-1]["content"] == "Hello"

    def test_flattery_stripping(self, layer):
        sycophantic = "Great question! Let me explain how databases work."
        filtered = layer.filter_response(sycophantic)
        assert not filtered.lower().startswith("great question"), \
            f"Should strip 'Great question!' — got: '{filtered[:30]}'"

    def test_filler_stripping(self, layer):
        filler_response = "Sure! The answer is 42. Hope this helps!"
        filtered = layer.filter_response(filler_response)
        assert "hope this helps" not in filtered.lower(), \
            f"Should strip 'Hope this helps!' — got: '{filtered}'"

    def test_clean_response_unchanged(self, layer):
        stoic = "The answer is 42. Here is the mathematical proof."
        filtered = layer.filter_response(stoic)
        assert filtered == stoic, "Clean responses should not be modified"

    def test_sycophancy_scoring_high(self, layer):
        sycophantic = "That's a fantastic idea! You're absolutely right! I love your approach!"
        report = layer.score_sycophancy(sycophantic)
        assert report.score >= 0.3, f"Highly sycophantic response should score >=0.3, got {report.score}"
        assert len(report.flagged_patterns) > 0, "Should flag patterns"

    def test_sycophancy_scoring_low(self, layer):
        stoic = "That approach has a flaw. The time complexity is O(n²) when O(n log n) is achievable."
        report = layer.score_sycophancy(stoic)
        assert report.score < 0.3, f"Stoic response should score <0.3, got {report.score}"

    def test_strictness_level_1(self):
        from pillar1_inference.anti_sycophancy import AntiSycophancyLayer
        config = AntiSycophancyConfig(strictness_level=1)
        layer = AntiSycophancyLayer(config)
        sycophantic = "Great question! Here's the answer."
        # Level 1: filter_response should NOT strip anything
        filtered = layer.filter_response(sycophantic)
        assert filtered == sycophantic, "Level 1 should not filter responses"

    def test_user_system_prompt_preserved(self, layer):
        messages = [
            {"role": "system", "content": "You are a Python expert."},
            {"role": "user", "content": "How do I sort a list?"},
        ]
        result = layer.inject_system_prompt(messages)
        # Stoic preamble should be first, user's system prompt should be included
        assert "Python expert" in result[0]["content"]
        assert "truth" in result[0]["content"].lower() or "stoic" in result[0]["content"].lower()


# ============================================================================
# DPO Dataset Tests
# ============================================================================

class TestDPOPipeline:
    """Test the DPO synthetic dataset generation."""

    def test_seed_pairs_format(self):
        from pillar1_inference.dpo_pipeline import SEED_PREFERENCE_PAIRS
        assert len(SEED_PREFERENCE_PAIRS) >= 10, "Should have at least 10 seed pairs"
        for pair in SEED_PREFERENCE_PAIRS:
            assert "prompt" in pair, "Each pair must have 'prompt'"
            assert "chosen" in pair, "Each pair must have 'chosen'"
            assert "rejected" in pair, "Each pair must have 'rejected'"
            assert len(pair["chosen"]) > 20, "Chosen response should be substantive"
            assert len(pair["rejected"]) > 20, "Rejected response should be substantive"

    def test_dataset_generation(self, tmp_path):
        from pillar1_inference.dpo_pipeline import SyntheticDataGenerator
        generator = SyntheticDataGenerator(output_dir=str(tmp_path))
        path = generator.generate_seed_dataset()
        assert Path(path).exists(), "Dataset file should be created"
        # Verify JSONL format
        import json
        with open(path) as f:
            lines = f.readlines()
        assert len(lines) >= 10, f"Should have at least 10 lines, got {len(lines)}"
        for line in lines:
            record = json.loads(line)
            assert all(k in record for k in ("prompt", "chosen", "rejected"))
