"""The content filter holds in each stage of the pipeline."""
import unittest
from unittest.mock import patch

from ovos_bus_client.message import Message
from ovos_utils.ocp import MediaType

from ocp_pipeline.opm import OCPPipelineMatcher


class TestContentFilterStages(unittest.TestCase):

    def _matcher(self, config=None):
        ocp = OCPPipelineMatcher(config=config or {})
        self.addCleanup(ocp.shutdown)
        ocp.skill_aliases["test"] = ["Test Skill"]
        ocp.media2skill = {m: ["Test Skill"] for m in MediaType}
        return ocp

    def _stages(self, ocp, utterance):
        return {stage: getattr(ocp, stage)([utterance], "en-US")
                for stage in ("match_high", "match_medium", "match_low")}

    def test_a_blocked_request_matches_in_no_stage(self):
        for stage, match in self._stages(self._matcher(), "play some porn").items():
            with self.subTest(stage=stage):
                self.assertIsNone(match)

    def test_the_option_lets_the_request_through(self):
        matches = self._stages(self._matcher({"allow_adult_content": True}), "play some porn")
        self.assertEqual(matches["match_high"].match_type, "ocp:play")

    def test_other_requests_still_match(self):
        ocp = self._matcher()
        for utterance in ("play some jazz", "play hardcore punk", "play nude by radiohead"):
            with self.subTest(utterance=utterance):
                match = ocp.match_high([utterance], "en-US")
                self.assertIsNotNone(match)
                self.assertEqual(match.match_type, "ocp:play")

    def test_a_blocked_play_search_message_plays_nothing(self):
        ocp = self._matcher()
        with patch.object(ocp, "handle_play_intent") as play:
            ocp.bus.on("ocp:play", play)
            ocp.handle_play_search(Message("ovos.common_play.play_search",
                                           {"utterance": "some porn"}))
            play.assert_not_called()


if __name__ == "__main__":
    unittest.main()
