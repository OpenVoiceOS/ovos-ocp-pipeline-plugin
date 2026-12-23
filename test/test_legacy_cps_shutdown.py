"""A closed legacy pipeline must not answer the bus next to its replacement."""
import unittest
from unittest.mock import patch

from ovos_bus_client.message import Message
from ovos_utils.fakebus import FakeBus

from ocp_pipeline.legacy import LegacyCommonPlay
from ocp_pipeline.opm import MycroftCPSLegacyPipeline, OCPPipelineMatcher


class TestLegacyPipelineShutdown(unittest.TestCase):

    def setUp(self):
        # the intent files need padatious training, and no test here matches text
        patcher = patch.object(OCPPipelineMatcher, "load_intent_files")
        patcher.start()
        self.addCleanup(patcher.stop)
        self.bus = FakeBus()

    def test_a_match_runs_once_after_a_reload(self):
        old = MycroftCPSLegacyPipeline(self.bus)
        new = MycroftCPSLegacyPipeline(self.bus)
        self.addCleanup(new.shutdown)
        old.shutdown()

        searched = []

        def search(cps, phrase, message=None):
            searched.append((cps, phrase))
            return []

        with patch.object(LegacyCommonPlay, "search", search):
            self.bus.emit(Message("ocp:legacy_cps", {"query": "some jazz"}))
        self.assertEqual([(new.mycroft_cps, "some jazz")], searched)

    def test_a_closed_pipeline_leaves_no_match_handler(self):
        pipeline = MycroftCPSLegacyPipeline(self.bus)
        topics = ("ocp:legacy_cps", "play:query.response")
        self.assertEqual([1, 1], [len(self.bus.ee.listeners(t)) for t in topics])
        pipeline.shutdown()
        self.assertEqual([0, 0], [len(self.bus.ee.listeners(t)) for t in topics])


if __name__ == "__main__":
    unittest.main()
