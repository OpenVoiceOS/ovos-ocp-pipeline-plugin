"""The names of skills and providers, looked up on disk."""
import sqlite3
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from mediavocab import Release
from ovos_bus_client.message import Message
from ovos_plugin_manager.templates.media_provider import MediaProvider

from ocp_pipeline import names as names_module
from ocp_pipeline.names import NameIndex
from ocp_pipeline.opm import OCPPipelineMatcher


def index(*names, label="radio_station"):
    known = NameIndex()
    known.add("test", [(label, name) for name in names])
    return known


def words(matches):
    return [m["word"] for m in matches]


class TestNameIndex(unittest.TestCase):

    def test_a_name_counts_only_as_whole_words(self):
        known = index("Cadena SER")
        self.assertEqual(known.tag("pon cadena ser ahora"),
                         [{"start": 4, "end": 14, "word": "cadena ser", "label": "radio_station"}])
        self.assertEqual(known.tag("pon cadena serena"), [])
        self.assertEqual(known.tag("encadena ser"), [])

    def test_capitals_accents_and_punctuation_make_no_difference(self):
        for name, text, word in (("Catalunya Ràdio", "posa catalunya radio", "catalunya radio"),
                                 ("AC/DC", "play ac dc", "ac dc"),
                                 ("Earth, Wind & Fire", "play earth, wind & fire", "earth, wind & fire"),
                                 ("L'estaca", "posa l'estaca", "l'estaca"),
                                 ("Wham!", "play wham", "wham"),
                                 ("Jay-Z", "play jay z", "jay z"),
                                 ("Rádio Clube", "põe rádio-clube", "rádio-clube"),
                                 ("Rock FM®", "pon rock fm", "rock fm"),
                                 ("Don't Stop", "play don't stop", "don't stop"),
                                 ("Кино", "включи кино", "кино"),
                                 ("आकाशवाणी", "आकाशवाणी चलाओ", "आकाशवाणी")):
            with self.subTest(name=name):
                self.assertEqual(words(index(name).tag(text, min_length=1)), [word])

    def test_a_vowel_sign_is_part_of_a_word(self):
        self.assertEqual(index("गान").find("गाना"), [])

    def test_the_longest_name_wins_and_find_gives_all(self):
        known = index("Radio", "Radio Sol", "Sol de Medianoche")
        self.assertEqual(words(known.tag("pon radio sol")), ["radio sol"])
        self.assertEqual(sorted(words(known.find("pon radio sol"))), ["radio", "radio sol"])

    def test_a_short_name_is_no_tag(self):
        self.assertEqual(index("U2").tag("play u2"), [])
        self.assertEqual(words(index("U2").find("play u2")), ["u2"])

    def test_a_name_with_two_labels_has_both(self):
        known = index("Hamlet", label="book_name")
        known.add("other", [("movie_name", "Hamlet")])
        self.assertEqual([m["label"] for m in known.tag("play hamlet")], ["book_name", "movie_name"])

    def test_removal_leaves_the_names_of_another_source(self):
        known = index("Volare", "Azzurro")
        known.add("other", [("radio_station", "Volare")])
        known.remove("test", "radio_station")
        self.assertEqual(words(known.tag("volare azzurro")), ["volare"])

    def test_text_without_words_or_names(self):
        self.assertEqual(index("Volare").tag(""), [])
        self.assertEqual(NameIndex().tag("play volare"), [])
        self.assertEqual(index("!!!", "").tag("play !!!", min_length=1), [])

    def test_a_long_text(self):
        text = " ".join(f"word{i}" for i in range(2000)) + " cadena ser"
        self.assertEqual(words(index("Cadena SER").tag(text)), ["cadena ser"])

    def test_a_request_is_answered_while_names_arrive(self):
        known = index("Cadena SER")
        waiting, go_on = threading.Event(), threading.Event()

        def slow_catalogue():
            for i in range(names_module.BATCH):
                yield "song_name", f"song number {i}"
            waiting.set()
            go_on.wait(10)
            yield "song_name", "the last song"

        reader = threading.Thread(target=known.add, args=("slow", slow_catalogue()))
        reader.start()
        self.assertTrue(waiting.wait(10))
        self.assertEqual(words(known.tag("song number 7 cadena ser the last song")),
                         ["song number 7", "cadena ser"])
        go_on.set()
        reader.join(10)
        self.assertEqual(words(known.tag("the last song")), ["the last song"])

    def test_a_bad_name_does_not_lose_the_others(self):
        known = index("Volare", None, 7, "Radio \ud83d Sol", "Azzurro")
        self.assertEqual(words(known.tag("volare azzurro radio sol")), ["volare", "azzurro", "radio sol"])
        self.assertEqual(words(known.tag("volare \ud83d")), ["volare"])

    def test_a_full_disk_keeps_the_stored_names(self):
        known = index("Volare")
        known._db.execute("PRAGMA max_page_count = 5")
        read = []

        def catalogue():
            for i in range(50 * names_module.BATCH):
                read.append(i)
                yield "song_name", f"song number {i}"

        known.add("big", catalogue())
        self.assertLess(len(read), 50 * names_module.BATCH)
        self.assertEqual(words(known.tag("volare")), ["volare"])

    def test_a_catalogue_is_not_read_after_the_end(self):
        known = NameIndex()
        read = []

        def catalogue():
            for i in range(50 * names_module.BATCH):
                if i == names_module.BATCH + 1:
                    known.close()
                read.append(i)
                yield "song_name", f"song number {i}"

        known.add("big", catalogue())
        self.assertEqual(len(read), 2 * names_module.BATCH)

    def test_a_closed_index_answers_nothing(self):
        known = index("Cadena SER")
        known.close()
        known.add("late", [("radio_station", "Cadena SER")])
        known.remove("late", "radio_station")
        known.close()
        self.assertEqual(known.tag("pon cadena ser"), [])


class _Provider(MediaProvider):
    def search(self, signals, lang="en-us", **_) -> list[Release]:
        return []


class _Stations(_Provider):
    def catalog_names(self):
        yield "radio_station", "Cadena SER"


class _Broken(_Provider):
    def catalog_names(self):
        yield "radio_station", "Radio Clásica"
        raise ConnectionError("no network")


class TestNamesOfThePipeline(unittest.TestCase):

    def matcher(self, providers):
        with patch("ocp_pipeline.opm.load_media_providers", return_value=providers):
            ocp = OCPPipelineMatcher(config={"lang": "es-ES", "media_providers": {}})
        self.addCleanup(ocp.shutdown)
        return ocp

    def names_of(self, ocp, text):
        """The provider names come from another thread."""
        end = time.monotonic() + 10
        while not (found := ocp._extract_entities(text)) and time.monotonic() < end:
            time.sleep(0.01)
        return found

    def test_the_names_of_a_provider_are_known(self):
        ocp = self.matcher({"broken": _Broken(), "quiet": _Provider(), "stations": _Stations()})
        self.assertEqual(self.names_of(ocp, "pon cadena ser"), {"radio_station": "cadena ser"})
        self.assertEqual(ocp._extract_entities("pon radio clásica"), {"radio_station": "radio clásica"})
        self.assertEqual(ocp._extract_entities("pon la mesa"), {})

    def test_a_put_verb_with_the_name_of_a_provider_is_a_play_request(self):
        ocp = self.matcher({"stations": _Stations()})
        self.names_of(ocp, "pon cadena ser")
        self.assertEqual(ocp.match_medium(["pon cadena ser"], "es-ES").match_data["query"], "cadena ser")
        self.assertEqual(ocp.match_medium(["pon cadena ser!"], "es-ES").match_data["query"], "cadena ser")
        self.assertIsNone(ocp.match_medium(["pon la mesa"], "es-ES"))

    def test_a_skill_can_register_a_file(self):
        ocp = self.matcher({})
        with tempfile.NamedTemporaryFile("w", suffix=".csv", encoding="utf-8") as f:
            f.write("label,name\nsong_name,Volare\nband_name,Earth, Wind & Fire\n")
            f.flush()
            ocp.handle_skill_keyword_register(Message("", {
                "skill_id": "one", "label": "song_name", "media_type": 2, "csv": f.name}))
        self.assertEqual(ocp._extract_entities("play volare"), {"song_name": "volare"})
        self.assertEqual(ocp._extract_entities("play earth, wind & fire"),
                         {"band_name": "earth, wind & fire"})

    def test_the_plugin_starts_when_a_file_does_not_fit_on_the_disk(self):
        connect = sqlite3.connect

        def small_disk(*args, **kwargs):
            db = connect(*args, **kwargs)
            db.execute("PRAGMA max_page_count = 5")
            return db

        with tempfile.NamedTemporaryFile("w", suffix=".csv", encoding="utf-8") as f:
            f.write("label,name\n" + "".join(f"song_name,song number {i}\n" for i in range(5000)))
            f.flush()
            with patch("ocp_pipeline.names.sqlite3.connect", small_disk):
                ocp = OCPPipelineMatcher(config={"entity_csvs": [f.name]})
        self.addCleanup(ocp.shutdown)
        self.assertEqual(ocp._extract_entities("play volare"), {})

    def test_shutdown_deletes_the_names(self):
        ocp = self.matcher({})
        ocp.names.add("one", [("song_name", "Volare")])
        ocp.shutdown()
        self.assertEqual(ocp._extract_entities("play volare"), {})

    def test_a_deregistered_keyword_is_no_longer_known(self):
        ocp = self.matcher({})
        for skill, names in (("one", ["Volare", "Azzurro"]), ("two", ["Volare"])):
            ocp.handle_skill_keyword_register(Message("", {
                "skill_id": skill, "label": "song_name", "media_type": 2, "samples": names}))
        ocp.handle_skill_keyword_deregister(Message("", {
            "skill_id": "one", "label": "song_name", "media_type": 2}))
        self.assertEqual(ocp._extract_entities("play azzurro"), {})
        self.assertEqual(ocp._extract_entities("play volare"), {"song_name": "volare"})


if __name__ == "__main__":
    unittest.main()
