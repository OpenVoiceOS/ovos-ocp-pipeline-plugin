"""A result whose address only a playback backend can play ("spotify:track:1")."""
import unittest
from unittest.mock import MagicMock

from ovos_bus_client.message import Message
from ovos_utils.fakebus import FakeBus
from ovos_utils.ocp import MediaEntry, MediaType, PlaybackType

from ocp_pipeline.opm import OCPPipelineMatcher, OCPPlayerProxy


def spotify_backend(*schemes):
    return {"spotify": {"supported_uris": list(schemes), "remote": True},
            "mpv": {"supported_uris": ["file", "http", "https"], "remote": False}}


class TestBackendSchemes(unittest.TestCase):
    def kept(self, uri, backends, playback=PlaybackType.AUDIO, session="s", ocp=True):
        """The addresses that are left, and how often the player was asked."""
        message = Message("", {}, {"session": {"session_id": "s"}})
        p = OCPPipelineMatcher.__new__(OCPPipelineMatcher)
        p.bus, p.config, p._silent_players = FakeBus(), {}, set()
        p.get_player = MagicMock(return_value=OCPPlayerProxy(
            session_id="s", available_extractors=["youtube//"], ocp_available=ocp))
        asked = []

        def answer(m):
            asked.append(m)
            reply = m.response(backends)
            reply.context["session"] = {"session_id": session}
            p.bus.emit(reply)

        p.bus.on("ovos.common_play.list_backends", answer)
        entry = MediaEntry(uri=uri, title="x", match_confidence=90, playback=playback,
                           media_type=MediaType.MUSIC)
        found = p.filter_results([entry], "x", "en-US", MediaType.MUSIC, message)
        return [r.uri for r in found], len(asked)

    def test_an_address_of_a_loaded_backend_is_kept(self):
        for uri, scheme in [("spotify:track:1", "spotify"), ("library://track/1", "library")]:
            with self.subTest(uri):
                self.assertEqual(self.kept(uri, spotify_backend(scheme)), ([uri], 1))

    def test_an_address_that_nothing_plays_is_dropped(self):
        for name, backends in [("no such backend", {}), ("device offline", spotify_backend()),
                               ("another scheme", spotify_backend("spot"))]:
            with self.subTest(name):
                self.assertEqual(self.kept("spotify:track:1", backends), ([], 1))

    def test_a_missing_extractor_is_not_a_scheme(self):
        self.assertEqual(self.kept("bandcamp//https://x.y/z", spotify_backend("spotify")), ([], 1))

    def test_audio_backends_do_not_answer_for_video(self):
        kept = self.kept("spotify:video:1", spotify_backend("spotify"), PlaybackType.VIDEO)
        self.assertEqual(kept, ([], 0))

    def test_the_player_of_another_session_does_not_answer(self):
        self.assertEqual(self.kept("spotify:track:1", spotify_backend("spotify"), session="t"), ([], 1))

    def test_the_player_is_not_asked_without_need(self):
        for uri in ("https://x.y/z.mp3", "/music/x.mp3", "youtube//https://youtu.be/x"):
            with self.subTest(uri):
                self.assertEqual(self.kept(uri, spotify_backend("spotify")), ([uri], 0))

    def test_without_ovos_media_nothing_changes(self):
        kept = self.kept("spotify:track:1", spotify_backend("spotify"), ocp=False)
        self.assertEqual(kept, ([], 0))


class TestSilentPlayer(unittest.TestCase):
    def setUp(self):
        self.p = p = OCPPipelineMatcher.__new__(OCPPipelineMatcher)
        p.bus, p._silent_players = FakeBus(), set()
        p.bus.on("ovos.common_play.list_backends.response", p._handle_player_backends)
        p.bus.on("ovos.common_play.SEI.get.response", p._handle_player_extractors)
        self.asked = []
        p.bus.on("ovos.common_play.list_backends", self.asked.append)
        self.player = OCPPlayerProxy(session_id="s", available_extractors=[], ocp_available=True)

    def schemes(self):
        return self.p._audio_schemes(self.player, Message("", {}, {"session": {"session_id": "s"}}),
                                     timeout=0.05)

    def test_it_is_asked_once(self):
        self.assertEqual([self.schemes(), self.schemes(), self.schemes()], [set()] * 3)
        self.assertEqual(len(self.asked), 1)

    def test_it_is_asked_again_after_a_late_answer(self):
        self.schemes()
        self.p.bus.emit(self.asked[0].response(spotify_backend("spotify")))
        self.schemes()
        self.assertEqual(len(self.asked), 2)

    def test_it_is_asked_again_when_it_starts(self):
        self.schemes()
        self.p.bus.emit(Message("ovos.common_play.SEI.get.response", {"SEI": []}))
        self.schemes()
        self.assertEqual(len(self.asked), 2)

    def test_a_device_that_goes_offline_is_noticed(self):
        device = ["spotify"]
        self.p.bus.on("ovos.common_play.list_backends",
                      lambda m: self.p.bus.emit(m.response(spotify_backend(*device))))
        online = self.schemes()
        device.clear()
        self.assertEqual((online - self.schemes()), {"spotify"})


if __name__ == "__main__":
    unittest.main()
