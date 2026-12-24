import unittest

from lifelong_synth.simulation_p4_memory_organiser.definition import EventRecord, MemoryBase
from lifelong_synth.simulation_p4_memory_organiser.memory_retriever import MemoryRetriever


class ParticipantIndexTest(unittest.TestCase):
    def test_repeated_participant_counts_once_per_event(self):
        event = EventRecord(
            resolution_level="low", time_period="2024", summary="meeting",
            participants=["A", "B", "A"],
        )
        memory = MemoryBase(previous_events={"first": event})
        retriever = MemoryRetriever(memory)
        self.assertEqual(retriever.retrieve_by_participant("A"), [("first", event)])
        self.assertEqual(retriever.get_top_connections("A"), [("B", 1)])

        memory.previous_events["second"] = event
        retriever.on_event_added("second", event)
        self.assertEqual(retriever.get_top_connections("B"), [("A", 2)])
        self.assertEqual(event.participants, ["A", "B", "A"])
