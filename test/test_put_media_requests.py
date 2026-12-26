"""A "put" request is a play request only when something in it names media.

"metti", "posa", "põe", "coloca", "pon", "mets" and "jarri" also set lights, alarms, timers and the
volume, so the bare verb is not a play template. The medium stage accepts the
verb with a name that a skill registered, with a genre, or in a "put to play"
construction, and it keeps titles that contain the verb whole.
"""
import unittest
from unittest.mock import patch

from ahocorasick_ner import AhocorasickNER
from ovos_utils.ocp import MediaType, PlayerState

import ocp_pipeline.opm as opm
from ocp_pipeline.opm import OCPPipelineMatcher

# names that skills register: stations, liked songs, artists
REGISTERED = {
    "song_name": ["Volare", "Azzurro", "Con te partirò", "L'estaca",
                  "Diguem no", "Boig per tu", "Barco negro"],
    "artist_name": ["Queen", "Andrea Bocelli", "Lucio Battisti", "Raimon",
                    "Lluís Llach", "Els Pets", "Madredeus", "Mariza",
                    "Tom Jobim", "Shakira", "Édith Piaf", "Luar na Lubre",
                    "Berri Txarrak"],
    "radio_station": ["Antena 3", "Catalunya Ràdio"],
}

# request -> the text a provider must search for
KNOWN_NAME = {
    "it-IT": {"metti volare": "volare",
              "metti con te partirò di andrea bocelli":
                  "con te partirò di andrea bocelli",
              "dai metti con te partirò di andrea bocelli":
                  "con te partirò di andrea bocelli",
              "mettimi qualcosa di lucio battisti": "lucio battisti",
              "forza metti azzurro": "azzurro",
              "metti i queen": "queen"},
    "ca-ES": {"posa l'estaca": "l'estaca",
              "posa'm l'estaca": "l'estaca",
              "vinga posa diguem no de raimon": "diguem no de raimon",
              "posa el tema boig per tu": "boig per tu",
              "va posa boig per tu": "boig per tu",
              "posa una mica de lluís llach": "lluís llach",
              "posa'm alguna cosa de lluís llach": "lluís llach",
              "posa els pets": "els pets"},
    "pt-PT": {"põe barco negro": "barco negro",
              "põe os madredeus": "madredeus",
              "põe a antena 3": "antena 3"},
    "pt-BR": {"bota tom jobim": "tom jobim"},
    "es-ES": {"pon shakira": "shakira",
              "ponme algo de shakira": "shakira",
              "puedes poner a shakira": "shakira"},
    "fr-FR": {"mets édith piaf": "édith piaf",
              "mets-moi un peu d'édith piaf": "édith piaf",
              "tu peux mettre édith piaf": "édith piaf"},
    "gl-ES": {"pon luar na lubre": "luar na lubre"},
    "eu-ES": {"jarri berri txarrak": "berri txarrak"},
}

# request -> registered name, text to search: the name is only a part of a
# longer title that no skill registered
PART_OF_A_TITLE = {
    "it-IT": {"metti la canzone di marinella":
                  ("Marinella", "la canzone di marinella")},
    "ca-ES": {"posa cançó de matinada": ("Matinada", "cançó de matinada")},
    "pt-PT": {"põe canção de lisboa": ("Lisboa", "canção de lisboa")},
    "pt-BR": {"coloca canção da américa": ("América", "canção da américa"),
              "coloca música de lisboa": ("Lisboa", "música de lisboa")},
}

# no registered name is needed
GENRE = {
    "it-IT": {"metti jazz": "jazz", "metti un po' di rock": "rock"},
    "ca-ES": {"posa jazz": "jazz"},
    "pt-PT": {"põe jazz": "jazz", "põe um pouco de fado": "fado"},
    "pt-BR": {"coloca bossa nova": "bossa nova"},
}

PUT_TO_PLAY = {
    "pt-PT": {"podes meter barco negro a tocar": "barco negro"},
    "pt-BR": {"põe pra tocar aquarela": "aquarela",
              "coloca pra tocar legião urbana": "legião urbana",
              "bota chico buarque pra tocar": "chico buarque"},
}

MEDIA_WORD = {
    "it-IT": {"metti un film": "un film",
              "mettimi una canzone": "una canzone"},
    "ca-ES": {"posa la ràdio": "la ràdio",
              "posa'm una cançó": "una cançó"},
    "pt-PT": {"põe um filme": "um filme",
              "põe a canção barco negro": "a canção barco negro",
              "põe as notícias": "as notícias"},
    "pt-BR": {"coloca uma música": "uma música",
              "põe um filme": "um filme"},
    "es-ES": {"pon radio marca": "radio marca",
              "pon la radio cadena ser": "la radio cadena ser",
              "pon música de shakira": "música de shakira",
              "ponme una canción": "una canción"},
    "fr-FR": {"mets radio classique": "radio classique",
              "mets la radio fip": "la radio fip",
              "mets-moi une chanson": "une chanson"},
    "gl-ES": {"pon a radio galega": "a radio galega"},
    "eu-ES": {"jarri musika": "musika"},
}

# the providers are installed: request -> the text a provider must search for
SERVICE = {
    "es-ES": {"pon hotel california en spotify": "hotel california en spotify",
              "ponme bailando en music assistant": "bailando en music assistant",
              "pon groove salad en soma fm": "groove salad en soma fm"},
    "fr-FR": {"mets édith piaf sur youtube": "édith piaf sur youtube",
              "tu peux mettre édith piaf sur you tube": "édith piaf sur you tube"},
    "it-IT": {"metti volare su spotify": "volare su spotify"},
    "ca-ES": {"posa l'estaca a spotify": "l'estaca a spotify"},
    "gl-ES": {"pon a rianxeira en spotify": "a rianxeira en spotify"},
    "pt-PT": {"mete barco negro no spotify": "barco negro no spotify"},
    "pt-BR": {"põe pra tocar aquarela no spotify": "aquarela no spotify"},
}

NOT_A_SERVICE = {
    "es-ES": ["pon la mesa en spotify la semana que viene", "pon en spotify",
              "pon la alarma en spotify", "pon el volumen al 20 en spotify",
              "pon la música más alta en spotify", "pon la mesa en local",
              "pon hotel california en deezer"],
    "fr-FR": ["mets le volume au maximum sur spotify",
              "mets la musique plus fort sur spotify", "mets la table"],
    "pt-PT": ["mete a música mais alta no spotify", "mete a mesa",
              "põe o portão no local"],
}

# the short imperative: request -> the text a provider must search for
IMPERATIVE = {
    "de-DE": {"spiel wonderwall": "wonderwall"},
    "es-ES": {"reproduce hotel california": "hotel california"},
}

# a request to the player, or to the game, that starts with the short imperative
PLAYER = {
    "de-DE": {"spiel weiter": "ocp:resume",
              "spiele weiter": "ocp:resume",
              "spiel beenden": "ocp:media_stop",
              "spiel nächstes lied": "ocp:next",
              "spiel vorheriges lied": "ocp:prev"},
    "es-ES": {"reproduce la siguiente canción": "ocp:next",
              "reproduce la anterior canción": "ocp:prev"},
}

NEVER_A_SEARCH = {
    "de-DE": ["spiel weiter", "spiele weiter", "spiel fortsetzen", "spiel pausieren",
              "spiel anhalten", "spiel stoppen", "spiel beenden", "spiel schließen",
              "spiel öffnen", "spiel starten", "spiel neu starten", "spiel laden",
              "spiel speichern", "spiel wiederholen", "spiel wechseln", "spiel ab",
              "spiel nächstes lied", "spiel vorheriges lied"],
    "es-ES": ["reproduce la siguiente canción", "reproduce la anterior canción"],
}

# "spiel" is also the noun "game"
NOUN = ["das spiel ist aus", "ein spiel für zwei", "welches spiel läuft heute"]

NOT_AN_IMPERATIVE = {
    "de-DE": [*NOUN, "das spiel beginnt um acht", "das spiel von gestern",
              "mach das spiel leiser", "ein neues spiel starten", "das spiel des lebens",
              "unser spiel heute abend", "im spiel gegen bayern"],
    "es-ES": ["quién reproduce la voz", "esta planta se reproduce por semillas"],
}

# request -> a title that the search text must not cut
TITLES = {
    "it-IT": {"riproduci metti una sera a cena": "metti una sera a cena",
              "metti una sera a cena il film": "metti una sera a cena il film"},
    "ca-ES": {"reprodueix posa't la gorra": "posa't la gorra",
              "podem escoltar diguem no": "diguem no",
              "podem escoltar boig per tu": "boig per tu"},
    "pt-PT": {"toca põe-te a pau": "põe-te a pau"},
    "pt-BR": {"toque põe a cara no sol": "põe a cara no sol"},
    "es-ES": {"reproducir ponte en mi lugar": "ponte en mi lugar"},
    "fr-FR": {"joue mets de l'huile": "mets de l'huile"},
}

# the volume and the player are the task of other skills
CONTROL = {
    "es-ES": ["pon la música al máximo", "pon la música a tope", "pon la música mas alta",
              "pon la música más alta", "pon la música un poco más baja",
              "pon la canción anterior", "pon la siguiente canción"],
    "fr-FR": ["mets la musique au maximum", "mets la musique en sourdine",
              "mets la musique plus fort", "mets la musique un peu moins fort",
              "mets la chanson suivante", "mets la musique en pause"],
    "gl-ES": ["pon a música máis alta", "pon a canción seguinte"],
    "eu-ES": ["jarri musika ozenago", "jarri hurrengo abestia"],
    "ca-ES": ["posa la música més alta", "posa la cançó següent"],
    "it-IT": ["metti la musica più alta", "metti la canzone precedente"],
    "pt-PT": ["põe a música mais alta", "põe a música seguinte"],
    "pt-BR": ["coloca a música mais baixa", "coloca a próxima música"],
}

# request -> text to search: a control word is only a part of the name
NOT_CONTROL = {
    "it-IT": {"metti radio alta": "radio alta"},
    "es-ES": {"pon más música": "pon más música",
              "pon la canción la noche anterior": "la canción la noche anterior"},
    "fr-FR": {"mets la chanson plus fort que tout": "la chanson plus fort que tout"},
}

NOT_MEDIA = {
    "it-IT": ["metti il volume a venti", "metti la luminosità a 50",
              "metti la cucina a 22 gradi", "mettimi un timer di 1 ora",
              "metti una sveglia della palestra per le cinque e mezza",
              "metti in sicurezza la porta del garage",
              "metti marco al telefono",
              "metti dentista nel calendario martedì alle 10",
              "a che ora suona la sveglia", "quando suona il timer",
              "chi suona la chitarra nei queen",
              "mettimi qualcosa di leggero sulla lista della spesa",
              "mettimi qualcosa di più luminoso",
              "metti battisti al telefono", "metti jazz alle otto",
              "metti i queen come sveglia", "metti la luce azzurro"],
    "ca-ES": ["posa el volum a vint", "posa la cuina al 50",
              "posa el termòstat de l'habitació a 19",
              "posa'm un temporitzador de 1 hora",
              "posa una alarma a les 7 del matí", "posa el forrellat",
              "posa'm amb mare", "posa'm amb raimon",
              "posa dentista al calendari dimarts a les 10",
              "posa el tema fosc", "posa el tema fosc a la pantalla",
              "posa el tema de la reunió al calendari",
              "posa una mica de llum", "posa la llista de la compra",
              "posa raimon a la llista", "posa jazz a la cuina",
              "alguna cosa de jordi", "quin és el tema amb napoleó"],
    "pt-PT": ["põe o volume em 75", "põe o brilho da sala em 50",
              "põe um temporizador de 10 minutos",
              "põe um alarme para as 7 da manhã",
              "põe o rui ao telefone", "põe mariza na lista",
              "põe dentista no calendário na terça às 10",
              "põe o telemóvel a tocar", "põe despertador a tocar",
              "põe jazz às oito", "procura a capital de frança"],
    "pt-BR": ["coloca o volume em 50", "coloca o termostato em 22",
              "coloca um timer de 10 minutos",
              "bota um alarme pras 7 da manhã",
              "coloca o pedro no telefone",
              "põe pra tocar a campainha", "põe pra tocar o telefone",
              "coloca pra tocar às oito", "coloca pra tocar no quarto",
              "coloca pra tocar daqui a dez minutos",
              "coloca pra tocar mais alto", "coloca pra tocar de novo",
              "bota pra tocar o despertador às sete",
              "coloca pra tocar anitta amanhã", "coloca pra tocar outra",
              "coloca pra tocar do começo"],
    "es-ES": ["pon la luz",
              "pon una alarma a las 7", "pon un temporizador de 10 minutos",
              "pon a marta al teléfono", "pon a shakira al teléfono",
              "pon leche en la lista de la compra", "pon la mesa"],
    "fr-FR": ["mets la lumière", "mets le volume à 50",
              "mets une alarme à 7 heures", "mets un minuteur de 10 minutes",
              "mets édith piaf au téléphone",
              "mets du lait sur la liste de courses", "mets la table",
              "mets-toi au travail"],
    "gl-ES": ["pon a luz", "pon o volume ao 50", "pon unha alarma ás 7"],
    "eu-ES": ["jarri argia", "jarri bolumena 50ean",
              "jarri alarma bat"],
}


def _registered_names():
    ner = AhocorasickNER()
    for label, names in REGISTERED.items():
        for name in names:
            ner.add_word(label, name)
    return ner


class TestPutMediaRequests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        langs = [*NOT_MEDIA, "de-DE"]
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

    def setUp(self):
        self.ocp.ner = AhocorasickNER()

    def _match(self, utterance, lang):
        """The answer of the default pipeline, which has no low stage."""
        return self.ocp.match_high([utterance], lang) or \
            self.ocp.match_medium([utterance], lang)

    def _assert_searches(self, requests):
        for lang, rows in requests.items():
            for utterance, query in rows.items():
                with self.subTest(lang=lang, utterance=utterance):
                    match = self._match(utterance, lang)
                    self.assertIsNotNone(match)
                    self.assertEqual(match.match_type, "ocp:play")
                    # padatious puts a space after an elided article
                    self.assertEqual(
                        match.match_data["query"].replace("' ", "'"), query)

    def test_a_registered_name_is_media_evidence(self):
        self.ocp.ner = _registered_names()
        self._assert_searches(KNOWN_NAME)

    def test_a_registered_part_does_not_cut_a_song_of_title(self):
        for lang, rows in PART_OF_A_TITLE.items():
            for utterance, (name, query) in rows.items():
                self.ocp.ner = AhocorasickNER()
                self.ocp.ner.add_word("song_name", name)
                self._assert_searches({lang: {utterance: query}})

    def test_a_registration_during_a_match_does_not_lose_the_request(self):
        self.ocp.ner = _registered_names()

        def automaton_changed(*_):
            raise ValueError("underlaying automaton has changed")
            yield

        with patch.object(self.ocp.ner, "tag", automaton_changed):
            self._assert_searches({"it-IT": {
                "metti la canzone volare": "la canzone volare",
                "metti jazz": "jazz"}})
            self.assertIsNone(self._match("metti volare", "it-IT"))

    def test_a_name_that_no_skill_registered_is_not(self):
        for lang, utterance in (("it-IT", "metti volare"),
                                ("ca-ES", "posa raimon"),
                                ("pt-PT", "põe barco negro"),
                                ("pt-BR", "bota tom jobim")):
            with self.subTest(lang=lang, utterance=utterance):
                self.assertIsNone(self._match(utterance, lang))

    def test_a_genre_is_media_evidence(self):
        self._assert_searches(GENRE)

    def test_put_to_play_is_media_evidence(self):
        self._assert_searches(PUT_TO_PLAY)

    def test_the_verb_before_a_media_word_is_not_search_text(self):
        self._assert_searches(MEDIA_WORD)

    def test_a_request_for_the_volume_or_another_track_is_not_media(self):
        for names in (AhocorasickNER(), _registered_names()):
            self.ocp.ner = names
            for lang, rows in CONTROL.items():
                for utterance in rows:
                    with self.subTest(lang=lang, utterance=utterance,
                                      names=len(names.automaton)):
                        self.assertIsNone(self._match(utterance, lang) or
                                          self.ocp.match_low([utterance], lang))

    def test_a_control_word_in_a_name_is_searched(self):
        self._assert_searches(NOT_CONTROL)

    def test_the_name_of_a_service_is_media_evidence(self):
        services = dict.fromkeys(("spotify", "youtube", "music_assistant", "somafm",
                                  "local", "news"))
        with patch.object(self.ocp, "media_providers", services):
            self._assert_searches(SERVICE)
            for lang, rows in NOT_A_SERVICE.items():
                for utterance in rows:
                    with self.subTest(lang=lang, utterance=utterance):
                        self.assertIsNone(self._match(utterance, lang))

    def test_the_short_imperative_is_a_play_request(self):
        self._assert_searches(IMPERATIVE)

    def test_the_short_imperative_controls_the_player(self):
        player = self.ocp.get_player()
        for lang, rows in PLAYER.items():
            for utterance, match_type in rows.items():
                state = PlayerState.PAUSED if match_type == "ocp:resume" else PlayerState.PLAYING
                with self.subTest(lang=lang, utterance=utterance), \
                        patch.object(player, "player_state", state), \
                        patch.object(self.ocp, "get_player", return_value=player):
                    match = self._match(utterance, lang)
                    self.assertIsNotNone(match)
                    self.assertEqual(match.match_type, match_type)

    def test_a_request_to_the_player_or_the_game_is_never_a_search(self):
        player = self.ocp.get_player()
        for media_type, state in ((MediaType.GENERIC, PlayerState.STOPPED),
                                  (MediaType.MUSIC, PlayerState.PLAYING),
                                  (MediaType.MUSIC, PlayerState.PAUSED),
                                  (MediaType.GAME, PlayerState.PLAYING)):
            with patch.object(player, "media_type", media_type), \
                    patch.object(player, "player_state", state), \
                    patch.object(self.ocp, "get_player", return_value=player):
                for lang, rows in NEVER_A_SEARCH.items():
                    for utterance in rows:
                        with self.subTest(utterance=utterance, media_type=media_type, state=state):
                            match = self._match(utterance, lang)
                            if state == PlayerState.STOPPED:
                                self.assertIsNone(match)
                            elif match:
                                self.assertNotEqual(match.match_type, "ocp:play")

    def test_a_request_to_the_game_reaches_it(self):
        player = self.ocp.get_player()
        with patch.object(player, "media_type", MediaType.GAME), \
                patch.object(player, "player_state", PlayerState.PLAYING), \
                patch.object(self.ocp, "get_player", return_value=player):
            for utterance, match_type in (("spiel speichern", "ocp:save_game"),
                                          ("spiel laden", "ocp:load_game"),
                                          ("spiel pausieren", "ocp:pause"),
                                          ("spiel stoppen", "ocp:media_stop")):
                with self.subTest(utterance=utterance):
                    self.assertEqual(self._match(utterance, "de-DE").match_type, match_type)

    def test_the_noun_spiel_stays_in_the_search_text(self):
        for utterance in NOUN:
            with self.subTest(utterance=utterance):
                self.assertEqual(self.ocp._search_text(utterance, "de-DE"), utterance)

    def test_the_short_imperative_is_no_verb_inside_a_sentence(self):
        for lang, rows in NOT_AN_IMPERATIVE.items():
            for utterance in rows:
                with self.subTest(lang=lang, utterance=utterance):
                    self.assertIsNone(self.ocp.match_high([utterance], lang))
        self.assertIsNone(self._match("quién reproduce la voz", "es-ES"))

    def test_a_request_with_the_noun_spiel(self):
        for utterance, query in (("bitte spiel wonderwall", "wonderwall"),
                                 ("spiel das spiel des lebens", "das spiel des lebens"),
                                 ("spiele das spiel des lebens", "das spiel des lebens")):
            with self.subTest(utterance=utterance):
                match = self.ocp.match_high([utterance], "de-DE")
                self.assertIsNotNone(match)
                self.assertEqual(match.match_type, "ocp:play")
                self.assertEqual(match.match_data["query"], query)

    def test_a_title_stays_whole(self):
        for lang, rows in TITLES.items():
            for utterance, title in rows.items():
                with self.subTest(lang=lang, utterance=utterance):
                    match = self._match(utterance, lang)
                    self.assertIsNotNone(match)
                    # padacioso can keep the words before the title
                    self.assertTrue(match.match_data["query"].endswith(title),
                                    match.match_data["query"])

    def test_a_put_request_for_something_else_is_not_media(self):
        for names in (AhocorasickNER(), _registered_names()):
            self.ocp.ner = names
            for lang, rows in NOT_MEDIA.items():
                for utterance in rows:
                    with self.subTest(lang=lang, utterance=utterance,
                                      names=len(names.automaton)):
                        self.assertIsNone(self._match(utterance, lang))


if __name__ == "__main__":
    unittest.main()
