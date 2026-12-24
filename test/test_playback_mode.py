"""``playback_mode`` keeps the results of the kind that it names."""
import unittest
from unittest.mock import MagicMock

from ovos_utils.ocp import MediaEntry, MediaType, PlaybackMode, PlaybackType

from ocp_pipeline.opm import OCPPipelineMatcher, OCPPlayerProxy


class TestPlaybackMode(unittest.TestCase):
    def kept(self, mode, phrase="metallica", ocp=True):
        p = OCPPipelineMatcher.__new__(OCPPipelineMatcher)
        p.config = {} if mode is None else {"playback_mode": mode}
        p.get_player = MagicMock(return_value=OCPPlayerProxy(
            session_id="s", available_extractors=[], ocp_available=ocp))
        results = [MediaEntry(uri=f"https://x.y/{kind.name}", title="x", match_confidence=90,
                              playback=kind, media_type=MediaType.MUSIC)
                   for kind in (PlaybackType.AUDIO, PlaybackType.VIDEO)]
        return [r.playback.name for r in p.filter_results(results, phrase, "en-US", MediaType.MUSIC)]

    def test_the_mode_names_what_is_kept(self):
        # mycroft.conf has the number
        for mode, kinds in [(None, ["AUDIO", "VIDEO"]), (0, ["AUDIO", "VIDEO"]),
                            (10, ["AUDIO"]), (PlaybackMode.AUDIO_ONLY, ["AUDIO"]),
                            (20, ["VIDEO"]), (PlaybackMode.VIDEO_ONLY, ["VIDEO"])]:
            with self.subTest(mode=mode):
                self.assertEqual(self.kept(mode), kinds)

    def test_a_player_without_ocp_gets_audio_in_each_mode(self):
        for mode in (0, 10, 20):
            with self.subTest(mode=mode):
                self.assertEqual(self.kept(mode, ocp=False), ["AUDIO"])


if __name__ == "__main__":
    unittest.main()
