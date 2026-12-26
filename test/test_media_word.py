"""A second provider search without the media word, and the news signal."""
import unittest

from ahocorasick_ner import AhocorasickNER
from mediavocab import MediaType as MVMediaType, Release, Work
from mediavocab.taxonomy import ProgrammeFormat
from ovos_utils.fakebus import FakeBus
from ovos_utils.ocp import MediaType

from ocp_pipeline.bridge import media_type_to_signals, release_to_ocp_result
from ocp_pipeline.opm import SHORT_PHRASE_PENALTY, OCPPipelineMatcher


class Stations:
    """A provider that finds the stations with exactly the title asked for."""
    name = "stations"

    def __init__(self, *titles):
        self.titles = titles
        self.asked = []

    def search(self, signals, **_):
        self.asked.append(signals)
        return [Release(work=Work(title=t, media_type=MVMediaType.RADIO),
                        uri=f"http://{t.replace(' ', '')}", match_confidence=0.9)
                for t in self.titles if t.lower() == (signals.title or "").lower()]


def search(phrase, media_type, lang, provider):
    p = OCPPipelineMatcher.__new__(OCPPipelineMatcher)
    p.bus, p.config, p.media_providers = FakeBus(), {}, {"stations": provider}
    p.ner, p.ocp_sessions = AhocorasickNER(), {}  # the classifier reads them
    return {r["title"]: r["match_confidence"]
            for r in p._search_providers(phrase, media_type, lang)}


class TestMediaWord(unittest.TestCase):
    def test_word_at_either_edge(self):
        for lang, media_type, phrase, short in [
            ("en-US", MediaType.RADIO, "tsf jazz radio", "tsf jazz"),
            ("en-US", MediaType.RADIO, "the metal detector radio station", "metal detector"),
            ("en-US", MediaType.NEWS, "npr news", "npr"),
            ("pt-PT", MediaType.RADIO, "rádio tsf jazz", "tsf jazz"),
            ("pt-PT", MediaType.NEWS, "notícias tsf", "tsf"),
            ("pt-PT", MediaType.RADIO, "a rádio comercial", "comercial"),
            ("it-IT", MediaType.RADIO, "la radio deejay", "deejay"),
            ("pt-BR", MediaType.RADIO, "rádio cbn", "cbn"),
            ("es-ES", MediaType.RADIO, "radio marca", "marca"),
            ("fr-FR", MediaType.RADIO, "radio classique", "classique"),
            ("de-DE", MediaType.RADIO, "Jazz Radio", "Jazz"),
            ("de-DE", MediaType.NEWS, "WDR Nachrichten", "WDR"),
            ("eu-ES", MediaType.NEWS, "euskal berriak", "euskal"),
        ]:
            with self.subTest(phrase):
                provider = Stations()
                search(phrase, media_type, lang, provider)
                self.assertEqual({s.title for s in provider.asked}, {phrase, short})

    def test_an_article_and_the_word_name_nothing(self):
        for lang, phrase, titles in [
            ("en-US", "the radio", {None}),
            ("pt-PT", "a rádio", {None}),
            ("pt-PT", "a rádio comercial", {"a rádio comercial", "comercial"}),
            ("it-IT", "la radio", {None}),
            ("nl-NL", "de radio", {None}),
            ("de-DE", "das radio", {None}),
            ("it-IT", "la la la", {"la la la"}),
        ]:
            with self.subTest(phrase):
                provider = Stations()
                search(phrase, MediaType.RADIO, lang, provider)
                self.assertEqual({s.title or None for s in provider.asked}, titles)

    def test_an_article_stays_for_the_other_types(self):
        """A music service answers "une chanson", and has no answer without a title."""
        for lang, media_type, phrase in [
            ("fr-FR", MediaType.MUSIC, "de la musique"),
            ("fr-FR", MediaType.MUSIC, "une chanson"),
            ("fr-FR", MediaType.MUSIC, "de la musique de film"),
            ("fr-FR", MediaType.MOVIE, "un film"),
            ("it-IT", MediaType.MUSIC, "la musica"),
            ("it-IT", MediaType.MUSIC, "una canzone"),
            ("pt-PT", MediaType.MUSIC, "uma música"),
            ("pt-PT", MediaType.MOVIE, "um filme"),
            ("es-ES", MediaType.MUSIC, "la música"),
            ("ca-ES", MediaType.MUSIC, "la música"),
        ]:
            with self.subTest(phrase):
                provider = Stations()
                search(phrase, media_type, lang, provider)
                self.assertEqual([s.title for s in provider.asked], [phrase])

    def test_a_type_that_nobody_serves_is_not_searched(self):
        for lang, phrase, asked in [
            ("en-US", "a movie", []), ("en-US", "an audiobook", []), ("en-US", "a podcast", []),
            ("en-US", "a game", []), ("en-US", "", [None]),
            ("fr-FR", "un film", []), ("nl-NL", "een film", []), ("pt-PT", "um filme", []),
            ("de-DE", "einen film", []), ("it-IT", "un film", []), ("es-ES", "una película", []),
            ("ca-ES", "una pel·lícula", []), ("fr-FR", "un film de guerre", ["un film de guerre"]),
            ("fr-FR", "la vie en rose", ["la vie en rose"]), ("it-IT", "la la la", ["la la la"]),
        ]:
            with self.subTest(phrase):
                provider = Stations()
                search(phrase, MediaType.GENERIC, lang, provider)
                self.assertEqual([s.title or None for s in provider.asked], asked)

    def test_one_search_without_an_edge_word(self):
        for lang, media_type, phrase in [
            ("pt-PT", MediaType.RADIO, "antena 1"),
            ("en-US", MediaType.RADIO, "radiohead"),
            ("en-US", MediaType.RADIO, "old radio days"),
            ("en-US", MediaType.MUSIC, "radio ga ga"),
            ("en-US", MediaType.MOVIE, "news of the world"),
            ("en-US", MediaType.GENERIC, "bbc news"),
        ]:
            with self.subTest(phrase):
                provider = Stations()
                search(phrase, media_type, lang, provider)
                self.assertEqual([s.title for s in provider.asked], [phrase])

    def test_a_name_with_the_word_ranks_first(self):
        for lang, media_type, phrase, short in [
            ("en-US", MediaType.RADIO, "radio paradise", "paradise"),
            ("pt-PT", MediaType.RADIO, "rádio renascença", "renascença"),
            ("en-US", MediaType.NEWS, "bbc news", "bbc"),
            ("en-US", MediaType.NEWS, "news of the world", "of the world"),
        ]:
            with self.subTest(phrase):
                self.assertEqual(search(phrase, media_type, lang, Stations(phrase, short)),
                                 {phrase: 90, short: 90 - SHORT_PHRASE_PENALTY})

    def test_a_stream_of_both_searches_keeps_its_better_score(self):
        class Fuzzy(Stations):
            def search(self, signals, **_):
                return [Release(work=Work(title="TSF Jazz", media_type=MVMediaType.RADIO),
                                uri="http://tsf", match_confidence=len("tsf jazz") / len(signals.title))]
        self.assertEqual(search("tsf jazz radio", MediaType.RADIO, "en-US", Fuzzy()),
                         {"TSF Jazz": 100 - SHORT_PHRASE_PENALTY})

    def test_an_unnamed_request_gets_the_kind_asked_for(self):
        def result(media_type, programme_format, confidence):
            release = Release(work=Work(title="x", media_type=MVMediaType.RADIO,
                                        programme_format=programme_format),
                              uri="http://x", match_confidence=confidence)
            return release_to_ocp_result(release, "p", media_type=media_type,
                                         signals=media_type_to_signals(media_type, ""))["match_confidence"]
        news = ProgrammeFormat.NEWS
        # "play the radio": any station, also one without a score, beats any news feed
        self.assertEqual([result(MediaType.RADIO, None, c) for c in (0.0, 0.5, 1.0)], [60, 60, 100])
        self.assertEqual([result(MediaType.RADIO, news, c) for c in (0.5, 0.7)], [50, 50])
        # "play the news": a news feed beats any other station
        self.assertEqual([result(MediaType.NEWS, None, c) for c in (0.0, 0.6, 1.0)], [0, 50, 50])
        self.assertEqual([result(MediaType.NEWS, news, c) for c in (0.55, 0.7)], [55, 70])

    def test_only_news_has_the_news_format(self):
        news = media_type_to_signals(MediaType.NEWS, "npr")
        radio = media_type_to_signals(MediaType.RADIO, "npr")
        self.assertEqual((news.medium, news.programme_format), (MVMediaType.RADIO, ProgrammeFormat.NEWS))
        self.assertEqual((radio.medium, radio.programme_format), (MVMediaType.RADIO, None))


if __name__ == "__main__":
    unittest.main()
