from unittest.mock import patch

from lifelong_synth.simulation_p4_memory_organiser import memory_manager


def test_removal_drops_only_the_deleted_participant_connections():
    with patch.object(memory_manager, "EmbeddingEngine"):
        manager = memory_manager.MemoryManager()
    span = "from 2025-01-01 morning to 2025-01-01 night"
    manager.add_life_period("LP1", span, "Work")
    manager.add_event("first", "low", span, "Meeting", participants=["a", "b"])
    manager.add_event("next", "low", span, "Dinner", participants=["a", "c"], period_id="LP1")
    manager.add_event("other", "low", span, "Walk", participants=["a", "d"])
    manager._reset_retriever()
    assert len(manager.retriever.get_top_connections("a")) == 3

    assert manager.remove_event("first")
    assert dict(manager.retriever.get_top_connections("a")) == {"c": 1, "d": 1}
    assert manager.remove_life_period("LP1")
    assert manager.retriever.get_top_connections("a") == [("d", 1)]
