"""A "play" with nothing to resume: OVOS asks what to play, and searches for the answer."""
import unittest
from unittest.mock import MagicMock, patch

from ovos_bus_client.message import Message
from ovos_bus_client.session import Session
from ovos_utils.fakebus import FakeBus
from ovos_utils.ocp import MediaType, PlayerState

from ocp_pipeline.opm import OCPPipelineMatcher, OCPPlayerProxy


class TestPlayWhat(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.ocp = OCPPipelineMatcher(bus=FakeBus())
        cls.ocp.skill_aliases = {"test.skill": ["test"]}

    @classmethod
    def tearDownClass(cls):
        cls.ocp.shutdown()

    def setUp(self):
        self.message = Message("recognizer_loop:utterance", {"utterances": ["play"]},
                               {"session": Session("kitchen").serialize()})

    def _match(self, answer, utterance="play", state=PlayerState.STOPPED):
        self.ocp.ocp_sessions["kitchen"] = OCPPlayerProxy(
            available_extractors=[], ocp_available=False, session_id="kitchen",
            player_state=state, media_type=MediaType.MUSIC)
        self.question = MagicMock(return_value=answer)
        with patch.object(self.ocp, "get_response", self.question):
            return self.ocp.match_high([utterance], "en-US", self.message)

    def test_the_answer_is_the_search(self):
        for answer, query in (("queen", "queen"), ("play queen", "queen"),
                              ("Play Bohemian Rhapsody", "bohemian rhapsody")):
            with self.subTest(answer=answer):
                match = self._match(answer)
                self.assertIsNotNone(match)
                self.assertEqual(match.match_type, "ocp:play")
                self.assertEqual(match.match_data["query"], query)

    def test_the_question_goes_to_the_session_of_the_request(self):
        self._match("queen")
        self.question.assert_called_once()
        self.assertEqual(self.question.call_args.args, ("play.what",))
        self.assertIs(self.question.call_args.kwargs["message"], self.message)

    def test_no_answer_is_no_search(self):
        """get_response gives None for silence and for "cancel"."""
        match = self._match(None)
        self.assertIsNotNone(match)
        self.assertEqual(match.match_type, "ocp:search_error")

    def test_a_blocked_answer_is_no_search(self):
        match = self._match("play some porn")
        self.assertIsNotNone(match)
        self.assertEqual(match.match_type, "ocp:search_error")

    def test_paused_media_resumes_without_a_question(self):
        """The player of the named session is paused, the default one is not."""
        match = self._match("queen", state=PlayerState.PAUSED)
        self.assertIsNotNone(match)
        self.assertEqual(match.match_type, "ocp:resume")
        self.question.assert_not_called()

    def test_a_request_with_a_name_asks_nothing(self):
        match = self._match("abba", utterance="play queen")
        self.assertEqual(match.match_data["query"], "queen")
        self.question.assert_not_called()


if __name__ == "__main__":
    unittest.main()
