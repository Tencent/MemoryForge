from unittest.mock import patch

from lifelong_synth.simulation_p4_memory_organiser import memory_manager


def test_clear_rebinds_retriever_to_fresh_memory():
    with patch.object(memory_manager, "EmbeddingEngine"):
        manager = memory_manager.MemoryManager()
    period = "from 2025-01-01 morning to 2025-01-01 night"
    manager.add_event("old", "low", period, "First day")
    assert manager.retriever.get_full_event("old").summary == "First day"

    manager.clear()
    assert manager.retriever.get_full_event("old") is None
    manager.add_event("new", "low", period, "New day")
    assert manager.retriever.get_full_event("new").summary == "New day"
