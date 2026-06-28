"""
StoicLM — Memory Tests
=========================
Tests for Pillar 2: Static profile, chat timeline, cross-chat router,
and the MemoryManager orchestrator.
"""

import sys
import json
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))


# ============================================================================
# Static Profile Tests
# ============================================================================

class TestStaticProfile:
    """Test the SQLite-backed user profile store."""

    @pytest.fixture
    def profile(self, tmp_path):
        from pillar2_memory.static_profile import StaticProfile
        db_path = str(tmp_path / "test_stoic.db")
        return StaticProfile(db_path)

    def test_update_and_get_fact(self, profile):
        profile.update_fact("language", "Python", "tech_stack")
        fact = profile.get_fact("language")
        assert fact is not None
        assert fact["value"] == "Python"
        assert fact["category"] == "tech_stack"
        assert fact["confidence"] == 1.0

    def test_upsert_overwrites(self, profile):
        profile.update_fact("editor", "VS Code", "tech_stack")
        profile.update_fact("editor", "Neovim", "tech_stack")
        fact = profile.get_fact("editor")
        assert fact["value"] == "Neovim", "Upsert should overwrite old value"

    def test_get_by_category(self, profile):
        profile.update_fact("name", "Alex", "identity")
        profile.update_fact("lang", "Python", "tech_stack")
        profile.update_fact("framework", "PyTorch", "tech_stack")

        tech = profile.get_by_category("tech_stack")
        assert len(tech) == 2
        assert all(f["category"] == "tech_stack" for f in tech)

    def test_get_full_profile(self, profile):
        profile.update_fact("name", "Alex", "identity")
        profile.update_fact("lang", "Python", "tech_stack")

        full = profile.get_full_profile()
        assert "identity" in full
        assert "tech_stack" in full
        assert len(full["identity"]) == 1
        assert len(full["tech_stack"]) == 1

    def test_delete_fact(self, profile):
        profile.update_fact("temp", "value", "preferences")
        assert profile.delete_fact("temp") is True
        assert profile.get_fact("temp") is None
        assert profile.delete_fact("nonexistent") is False

    def test_invalid_category_raises(self, profile):
        with pytest.raises(ValueError, match="Invalid category"):
            profile.update_fact("key", "value", "invalid_category")

    def test_format_for_context(self, profile):
        profile.update_fact("name", "Alex", "identity")
        profile.update_fact("lang", "Python", "tech_stack")
        formatted = profile.format_for_context()
        assert "Alex" in formatted
        assert "Python" in formatted
        assert "Identity" in formatted or "identity" in formatted.lower()

    def test_count(self, profile):
        assert profile.count() == 0
        profile.update_fact("a", "1", "preferences")
        profile.update_fact("b", "2", "preferences")
        assert profile.count() == 2

    def test_confidence_score(self, profile):
        profile.update_fact("uncertain", "maybe", "preferences", confidence=0.5)
        fact = profile.get_fact("uncertain")
        assert fact["confidence"] == 0.5


# ============================================================================
# Chat Timeline Tests
# ============================================================================

class TestChatTimeline:
    """Test the session and message store with vector search."""

    @pytest.fixture
    def timeline(self, tmp_path):
        from pillar2_memory.chat_timeline import ChatTimeline
        return ChatTimeline(
            sqlite_path=str(tmp_path / "test_stoic.db"),
            chroma_path=str(tmp_path / "test_chroma"),
        )

    def test_session_lifecycle(self, timeline):
        session_id = timeline.start_session(title="Test Session")
        assert session_id is not None

        session = timeline.get_session(session_id)
        assert session is not None
        assert session["title"] == "Test Session"
        assert session["is_active"] == 1

        timeline.end_session(session_id, summary="Test summary")
        session = timeline.get_session(session_id)
        assert session["is_active"] == 0
        assert session["summary"] == "Test summary"

    def test_add_and_retrieve_messages(self, timeline):
        sid = timeline.start_session()
        timeline.add_message(sid, "user", "Hello, how are you?")
        timeline.add_message(sid, "assistant", "I am functioning correctly.")
        timeline.add_message(sid, "user", "Tell me about Python.")

        messages = timeline.get_session_messages(sid)
        assert len(messages) == 3
        assert messages[0]["role"] == "user"
        assert messages[1]["role"] == "assistant"

    def test_message_count_updates(self, timeline):
        sid = timeline.start_session()
        timeline.add_message(sid, "user", "Message 1")
        timeline.add_message(sid, "assistant", "Response 1")
        
        session = timeline.get_session(sid)
        assert session["message_count"] == 2

    def test_recent_sessions(self, timeline):
        s1 = timeline.start_session(title="First")
        timeline.end_session(s1)
        s2 = timeline.start_session(title="Second")
        timeline.end_session(s2)
        s3 = timeline.start_session(title="Third")

        recent = timeline.get_recent_sessions(limit=2)
        assert len(recent) == 2
        # Most recent first
        assert recent[0]["title"] == "Third"

    def test_latest_completed_session(self, timeline):
        s1 = timeline.start_session(title="Old Session")
        timeline.end_session(s1, summary="Old summary")
        s2 = timeline.start_session(title="Still Active")

        latest = timeline.get_latest_completed_session()
        assert latest is not None
        assert latest["title"] == "Old Session"
        assert latest["summary"] == "Old summary"

    def test_semantic_search(self, timeline):
        sid = timeline.start_session()
        timeline.add_message(sid, "user", "I am building a machine learning pipeline with PyTorch and transformers")
        timeline.add_message(sid, "assistant", "Let me help you set up the training loop for your neural network")
        timeline.add_message(sid, "user", "I also need to deploy this to a Kubernetes cluster")

        results = timeline.search("neural network training", n_results=2)
        assert len(results) >= 1, "Should find at least one relevant result"
        # The most relevant result should mention training
        assert any("training" in r["content"].lower() or "neural" in r["content"].lower() for r in results)

    def test_conflict_resolution(self, timeline):
        winner = timeline.resolve_conflict(
            key="framework",
            old_value="TensorFlow",
            new_value="PyTorch",
            old_timestamp="2025-01-01T00:00:00Z",
            new_timestamp="2026-01-01T00:00:00Z",
        )
        assert winner == "PyTorch", "Newer timestamp should win"

        # Check conflict was logged
        facts = timeline.get_extracted_facts()
        assert len(facts) == 1
        assert facts[0]["value"] == "PyTorch"

    def test_stats(self, timeline):
        sid = timeline.start_session()
        timeline.add_message(sid, "user", "Test message for stats")
        stats = timeline.get_stats()
        assert stats["total_sessions"] >= 1
        assert stats["total_messages"] >= 1


# ============================================================================
# Cross-Chat Router Tests
# ============================================================================

class TestCrossChatRouter:
    """Test the new-chat context injection system."""

    @pytest.fixture
    def router_components(self, tmp_path):
        from pillar2_memory.static_profile import StaticProfile
        from pillar2_memory.chat_timeline import ChatTimeline
        from pillar2_memory.cross_chat_router import CrossChatRouter

        profile = StaticProfile(str(tmp_path / "test.db"))
        timeline = ChatTimeline(
            sqlite_path=str(tmp_path / "test.db"),
            chroma_path=str(tmp_path / "test_chroma"),
        )
        router = CrossChatRouter(timeline, profile)
        return router, profile, timeline

    def test_empty_context(self, router_components):
        router, _, _ = router_components
        context = router.build_new_session_context()
        # With no data, should return empty
        assert context == "" or "No profile" in context or len(context) == 0

    def test_context_with_profile(self, router_components):
        router, profile, _ = router_components
        profile.update_fact("name", "Alex", "identity")
        profile.update_fact("lang", "Python", "tech_stack")

        context = router.build_new_session_context()
        assert "Alex" in context
        assert "Python" in context

    def test_context_with_session_history(self, router_components):
        router, _, timeline = router_components
        sid = timeline.start_session(title="Previous Chat")
        timeline.add_message(sid, "user", "Let's discuss PyTorch")
        timeline.end_session(sid, summary="Discussed PyTorch training pipelines")

        context = router.build_new_session_context()
        assert "PyTorch" in context

    def test_recall_query_detection(self, router_components):
        router, _, timeline = router_components
        # Create a completed session
        sid = timeline.start_session(title="Old Chat")
        timeline.add_message(sid, "user", "Test content")
        timeline.end_session(sid, summary="We discussed testing strategies")

        # Test various recall phrases
        result = router.handle_recall_query("What did we talk about last time?")
        assert result is not None
        assert "testing strategies" in result.lower()

    def test_recall_non_query(self, router_components):
        router, _, _ = router_components
        result = router.handle_recall_query("How do I sort a list in Python?")
        assert result is None, "Regular questions should not trigger recall"

    def test_recall_no_prior_sessions(self, router_components):
        router, _, _ = router_components
        result = router.handle_recall_query("What did we talk about last time?")
        assert result is not None
        assert "first conversation" in result.lower()


# ============================================================================
# Memory Manager Integration Tests
# ============================================================================

class TestMemoryManager:
    """Integration tests for the full memory system."""

    @pytest.fixture
    def memory(self, tmp_path):
        from config import StoicConfig, MemoryConfig
        from pillar2_memory.memory_engine import MemoryManager

        config = StoicConfig(
            memory=MemoryConfig(
                sqlite_db_path=str(tmp_path / "test.db"),
                chroma_db_path=str(tmp_path / "test_chroma"),
            )
        )
        return MemoryManager(config=config)

    def test_session_management(self, memory):
        sid = memory.start_session()
        assert sid is not None
        assert memory.current_session_id == sid
        memory.end_session()
        assert memory.current_session_id is None

    def test_message_ingestion(self, memory):
        memory.start_session()
        mid = memory.ingest_message("user", "Hello, I use Python for ML work")
        assert mid is not None

    def test_fact_extraction(self, memory):
        memory.start_session()
        memory.ingest_message("user", "My name is Alex and I work at DeepMind")
        
        profile = memory.get_profile()
        # Should have extracted name and company
        identity_facts = profile.get("identity", [])
        fact_values = [f["value"] for f in identity_facts]
        assert "Alex" in fact_values or any("Alex" in v for v in fact_values), \
            f"Should extract name 'Alex', got: {fact_values}"

    def test_stats(self, memory):
        memory.start_session()
        memory.ingest_message("user", "Test message")
        stats = memory.get_stats()
        assert stats["total_sessions"] >= 1
        assert stats["buffered_messages"] >= 1
        assert stats["current_session_active"] is True
