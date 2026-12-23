"""it-IT: "raccontami ..." ("tell me ...") is a play request only for a fairy tale.

Treccani, Vocabolario: "raccontare una favola", "raccontare barzellette".
"""
import unittest
from unittest.mock import patch

import padacioso
from ovos_utils.ocp import MediaType

import ocp_pipeline.opm as opm
from ocp_pipeline.opm import OCPPipelineMatcher

# the joke, history, number, film and Wikipedia skills have these sentences
OTHER_SKILLS = [
    "raccontami una barzelletta",
    "raccontami una barzelletta su un gatto",
    "raccontami qualcosa su confucio",
    "raccontami di più",
    "raccontami un altro evento",
    "raccontami una curiosità sul numero sette",
    "raccontami del film matrix",
]

FAIRY_TALES = {
    "raccontami la favola di cenerentola": "cenerentola",
    "raccontami la fiaba di biancaneve": "biancaneve",
    "racconta la favola dei tre porcellini": "tre porcellini",
}


class TestTellRequests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        config = {"lang": "it-IT", "secondary_langs": []}
        # the matchers are class state: keep them out of the other test modules
        matchers = patch.object(OCPPipelineMatcher, "intent_matchers", {})
        matchers.start()
        cls.addClassCleanup(matchers.stop)
        with patch.object(opm, "Configuration", lambda: config):
            cls.ocp = OCPPipelineMatcher(config={})
            samples = OCPPipelineMatcher.load_resource_files()["it-IT"]
        cls.ocp.skill_aliases["test"] = ["Test Skill"]
        cls.ocp.media2skill = {m: ["Test Skill"] for m in MediaType}
        simple = padacioso.IntentContainer()
        for name, lines in samples.items():
            simple.add_intent(name.replace(".intent", ""), lines)
        # the plugin selects padatious when it is installed, else padacioso
        cls.engines = {"default": cls.ocp.intent_matchers["it-IT"],
                       "padacioso": simple}

    @classmethod
    def tearDownClass(cls):
        # release the skill while the interpreter is still up
        del cls.ocp

    def _match_high(self, utterance):
        for name, engine in self.engines.items():
            with self.subTest(utterance=utterance, engine=name), \
                    patch.dict(OCPPipelineMatcher.intent_matchers, {"it-IT": engine}):
                yield self.ocp.match_high([utterance], "it-IT")

    def test_a_request_for_another_skill_is_not_a_play_request(self):
        for utterance in OTHER_SKILLS:
            for match in self._match_high(utterance):
                self.assertIsNone(match)

    def test_a_fairy_tale_is_searched_by_its_title(self):
        for utterance, title in FAIRY_TALES.items():
            for match in self._match_high(utterance):
                self.assertEqual(match.match_type, "ocp:play")
                self.assertEqual(match.match_data["query"], title)

    def test_the_play_verb_still_matches(self):
        for match in self._match_high("riproduci bella ciao"):
            self.assertEqual(match.match_type, "ocp:play")


if __name__ == "__main__":
    unittest.main()
