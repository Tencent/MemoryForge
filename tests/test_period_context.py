import unittest

from lifelong_synth.simulation_p4_memory_organiser.definition import (
    EventRecord, LifePeriodRecord, MemoryBase,
)
from lifelong_synth.simulation_p4_memory_organiser.memory_retriever import MemoryRetriever


class PeriodContextTest(unittest.TestCase):
    def setUp(self):
        events = {
            key: EventRecord(
                resolution_level="low", time_period="2024", summary=key,
                summary_for_context=key, summary_for_prompt=key,
            )
            for key in ("LP1_E001", "LP10_E001")
        }
        period = LifePeriodRecord(
            time_period="2024", period_summary="First", events=["LP1_E001"],
        )
        self.retriever = MemoryRetriever(MemoryBase(
            previous_life_period={"LP1": period}, previous_events=events,
        ))

    def test_task_context_separates_periods_with_shared_prefix(self):
        context = self.retriever.build_context(task_type="p2_high_res_outline", period_id="LP1")
        current, _, cross = context.partition("Cross-period related events:")
        self.assertIn("[LP1_E001]", current)
        self.assertNotIn("[LP10_E001]", current)
        self.assertIn("[LP10_E001]", cross)

    def test_legacy_context_retains_cross_period_event(self):
        context = self.retriever.build_context(mode="period_focused", period_id="LP1")
        self.assertIn("[LP1_E001]", context)
        self.assertIn("[LP10_E001]", context.partition("Cross-period important events:")[2])
