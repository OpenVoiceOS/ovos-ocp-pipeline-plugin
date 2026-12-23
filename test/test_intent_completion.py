"""Each OCP intent reports that it ended, so ovos-core can end the utterance."""
import unittest

from ovos_bus_client.message import Message
from ovos_bus_client.session import Session
from ovos_utils.fakebus import FakeBus

from ocp_pipeline.opm import MycroftCPSLegacyPipeline, OCPPipelineMatcher

INTENTS = ["play", "play_favorites", "open", "next", "prev", "pause", "resume",
           "media_stop", "search_error", "like_song", "save_game", "load_game"]


class TestIntentCompletion(unittest.TestCase):
    def test_every_intent_sends_the_done_signal(self):
        bus = FakeBus()
        ocp = OCPPipelineMatcher(bus=bus, config={"legacy": True})
        self.addCleanup(ocp.shutdown)
        done = []
        bus.on("mycroft.skill.handler.complete", done.append)
        bus.on("mycroft.skill.handler.error", done.append)
        for name in INTENTS:
            done.clear()
            bus.emit(Message(f"ocp:{name}",
                             {"lang": "en-US", "query": "x", "media_type": 0},
                             {"session": Session("done-test").serialize()}))
            self.assertEqual(len(done), 1, name)
            self.assertEqual(done[0].context["skill_id"], "ovos.common_play")

    def test_the_legacy_common_play_intent_sends_it(self):
        bus = FakeBus()
        legacy = MycroftCPSLegacyPipeline(bus=bus, config={})
        self.addCleanup(legacy.shutdown)
        done = []
        bus.on("mycroft.skill.handler.complete", done.append)
        bus.on("mycroft.skill.handler.error", done.append)
        bus.emit(Message("ocp:legacy_cps", {"query": "x", "lang": "en-US"},
                         {"session": Session("done-test").serialize()}))
        self.assertEqual(len(done), 1)


if __name__ == "__main__":
    unittest.main()
