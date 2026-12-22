"""A "put" request is a play request only when it names media.

"metti", "posa", "põe" and "coloca" also set lights, alarms, timers and the
volume, so the bare verb is not a play template. The templates here carry a
media cue, and Play.voc strips the verb from the text that providers search.
"""
import unittest
from unittest.mock import patch

from ovos_utils.ocp import MediaType

import ocp_pipeline.opm as opm
from ocp_pipeline.opm import OCPPipelineMatcher

# request -> the text a provider must search for
HIGH = {
    "it-IT": {"metti la canzone volare": "volare",
              "mettimi la canzone volare": "volare"},
    "ca-ES": {"posa la cançó boig per tu": "boig per tu"},
    "pt-BR": {"põe pra tocar aquarela": "aquarela",
              "coloca pra tocar legião urbana": "legião urbana",
              "bota pra tocar tom jobim": "tom jobim"},
}

MEDIUM = {
    "it-IT": {"metti un film": "un film",
              "mettimi una canzone": "una canzone"},
    "ca-ES": {"posa la ràdio": "la ràdio",
              "posa'm una cançó": "una cançó"},
    "pt-PT": {"põe um filme": "um filme",
              "põe a canção barco negro": "a canção barco negro",
              "põe as notícias": "as notícias"},
    "pt-BR": {"coloca uma música": "uma música",
              "põe um filme": "um filme"},
}

NOT_MEDIA = {
    "it-IT": ["metti il volume a venti", "metti la luminosità a 50",
              "metti la cucina a 22 gradi", "mettimi un timer di 1 ora",
              "metti una sveglia della palestra per le cinque e mezza",
              "metti in sicurezza la porta del garage",
              "metti marco al telefono",
              "metti dentista nel calendario martedì alle 10",
              "a che ora suona la sveglia", "quando suona la sveglia",
              "a che ora suona il prossimo allarme",
              "quando suona il timer", "chi suona la chitarra nei queen",
              "suona la sveglia", "suona il campanello",
              "mettimi qualcosa di leggero sulla lista della spesa",
              "mettimi qualcosa di utile nel calendario",
              "mettimi qualcosa di più luminoso"],
    "ca-ES": ["posa el volum a vint", "posa la cuina al 50",
              "posa el termòstat de l'habitació a 19",
              "posa la lluminositat de la pantalla al 50",
              "posa'm un temporitzador de 1 hora",
              "posa una alarma a les 7 del matí", "posa el forrellat",
              "posa'm amb mare",
              "posa dentista al calendari dimarts a les 10",
              "posa el mode només local",
              "posa el tema fosc", "posa el tema clar",
              "posa el tema nocturn", "posa el tema predeterminat",
              "posa el tema fosc a la pantalla",
              "posa el tema de la reunió al calendari",
              "alguna cosa de jordi", "quin és el tema amb napoleó"],
    "pt-PT": ["põe o volume em 75", "põe o brilho da sala em 50",
              "põe o termostato do quarto em 19",
              "põe a casa de banho a 19",
              "põe um temporizador de 10 minutos",
              "põe um alarme para as 7 da manhã",
              "põe o rui ao telefone",
              "põe dentista no calendário na terça às 10",
              "procura a capital de frança"],
    "pt-BR": ["coloca o volume em 50", "coloca o brilho da sala em 50",
              "coloca a tela em 50 por cento",
              "coloca o termostato em 22",
              "coloca um timer de 10 minutos",
              "bota um alarme pras 7 da manhã",
              "coloca o pedro no telefone"],
}

# player controls that a "put ... {query}" template would also accept
CONTROLS = {
    "it-IT": {"metti la canzone in pausa": "pause",
              "metti la canzone successiva": "next"},
    "ca-ES": {"posa la cançó en pausa": "pause",
              "posa la cançó següent": "next",
              "posa la cançó anterior": "prev"},
    "pt-BR": {"coloca pra tocar a próxima música": "next",
              "coloca pra tocar de novo": "resume"},
}


class TestPutMediaRequests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        langs = list(NOT_MEDIA)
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

    def _assert_play(self, match, query):
        self.assertIsNotNone(match)
        self.assertEqual(match.match_type, "ocp:play")
        self.assertEqual(match.match_data["query"], query)

    def test_a_put_request_with_a_media_cue_is_high_confidence(self):
        for lang, rows in HIGH.items():
            for utterance, query in rows.items():
                with self.subTest(lang=lang, utterance=utterance):
                    self._assert_play(
                        self.ocp.match_high([utterance], lang), query)

    def test_the_medium_stage_strips_the_put_verb(self):
        for lang, rows in MEDIUM.items():
            for utterance, query in rows.items():
                with self.subTest(lang=lang, utterance=utterance):
                    self._assert_play(
                        self.ocp.match_medium([utterance], lang), query)

    def test_a_put_request_for_something_else_is_not_media(self):
        for lang, rows in NOT_MEDIA.items():
            for utterance in rows:
                with self.subTest(lang=lang, utterance=utterance):
                    self.assertIsNone(self.ocp.match_high([utterance], lang))
                    self.assertIsNone(self.ocp.match_medium([utterance], lang))

    def test_a_player_control_is_not_a_title(self):
        for lang, rows in CONTROLS.items():
            for utterance, intent in rows.items():
                with self.subTest(lang=lang, utterance=utterance):
                    match = self.ocp.intent_matchers[lang].calc_intent(utterance)
                    # padatious returns an object, padacioso returns a dict
                    name = match["name"] if isinstance(match, dict) else match.name
                    self.assertEqual(name, intent)


if __name__ == "__main__":
    unittest.main()
