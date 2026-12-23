"""A play request loses its play verb, and no word of the title."""
import unittest
from unittest.mock import patch

from ovos_utils.ocp import MediaType

from ocp_pipeline import opm
from ocp_pipeline.opm import OCPPipelineMatcher

# requests of play.intent, with a title that holds a word of Play.voc
TITLES = {
    "da-DK": {"spil måne spil": "måne spil",
              "afspil start me up": "start me up"},
    "de-DE": {"spiele spiele ohne grenzen": "spiele ohne grenzen"},
    "en-US": {"play start me up": "start me up",
              "play play by moby": "play by moby"},
    "es-ES": {"reproducir tocar madera": "tocar madera"},
    "eu-ES": {"erreproduzitu hasi da": "hasi da"},
    "it-IT": {"riproduci chi cerca trova": "chi cerca trova"},
    "pt-PT": {"reproduz toca a mexer": "toca a mexer"},
}

# utterances that no intent takes: the search text is the utterance without its verb
SEARCH_TEXT = {
    "da-DK": {"søg musik": "musik",
              "start musik": "musik",
              "søg sangen spil dansk": "sangen spil dansk"},
    "en-US": {"search music": "music",
              "find the album play": "find the album play",
              "search for the song start me up": "for the song start me up",
              "can you play the song play": "can you the song play"},
    # the verb is last in Basque
    "eu-ES": {"musika erreproduzitu": "musika",
              "erreproduzitu musika": "musika",
              "hasi da erreproduzitu": "hasi da"},
    "it-IT": {"metti la canzone chi cerca trova": "la canzone chi cerca trova"},
}

# "spiel" is the imperative of "spielen" and also the noun "game"
GERMAN_GAMES = {
    "spiele das spiel des lebens": "das spiel des lebens",
    "spiele spiel mir das lied vom tod": "spiel mir das lied vom tod",
    "starte das spiel schach": "das spiel schach",
}


class TestPlayVerb(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        langs = list(TITLES)
        config = {"lang": langs[0], "secondary_langs": langs[1:]}
        # the matchers are class state: keep them out of the other test modules
        matchers = patch.object(OCPPipelineMatcher, "intent_matchers", {})
        matchers.start()
        cls.addClassCleanup(matchers.stop)
        with patch.object(opm, "Configuration", lambda: config):
            cls.ocp = OCPPipelineMatcher(config={})
        cls.ocp.skill_aliases["test"] = ["Test Skill"]
        cls.ocp.media2skill = {m: ["Test Skill"] for m in MediaType}

    @classmethod
    def tearDownClass(cls):
        # release the skill while the interpreter is still up
        del cls.ocp

    def _assert_queries(self, requests):
        for lang, rows in requests.items():
            for utterance, query in rows.items():
                with self.subTest(lang=lang, utterance=utterance):
                    match = self.ocp.match_high([utterance], lang)
                    self.assertIsNotNone(match)
                    self.assertEqual(match.match_data["query"], query)

    def _assert_search_text(self, requests):
        for lang, rows in requests.items():
            for utterance, text in rows.items():
                with self.subTest(lang=lang, utterance=utterance):
                    found = self.ocp._search_text(utterance, lang)
                    self.assertEqual(" ".join(found.split()), text)

    def test_a_title_keeps_a_word_that_is_also_a_play_verb(self):
        self._assert_queries(TITLES)

    def test_both_stages_keep_a_title_with_the_noun_spiel(self):
        words = opm._locale_words

        def with_spiel(root, filename, lang):
            extra = ["spiel"] if filename == "Play.voc" and lang == "de-DE" else []
            return [*words(root, filename, lang), *extra]

        rows = {"de-DE": GERMAN_GAMES, "da-DK": {"spil måne spil": "måne spil"}}
        with patch.object(opm, "_locale_words", with_spiel):
            self._assert_queries(rows)
            self._assert_search_text(rows)

    def test_the_search_text_loses_one_verb(self):
        self._assert_search_text(SEARCH_TEXT)


if __name__ == "__main__":
    unittest.main()
