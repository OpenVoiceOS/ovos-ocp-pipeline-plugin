"""A bare "stop" while OCP plays (the stop pipeline, OVOS-STOP-1).

OCP answers the stop ping with can_handle while it plays or is paused, and
stops the playback when the stop pipeline picks it. A result from an
in-process MediaProvider makes OCP the active skill, not the provider,
whose name is no skill on the bus.
"""
import unittest
from unittest.mock import MagicMock, patch

from ovos_bus_client.message import Message
from ovos_bus_client.session import Session
from ovos_utils.fakebus import FakeBus
from ovos_utils.ocp import MediaEntry, MediaType, PlaybackType, PlayerState, PluginStream

from ocp_pipeline.opm import OCPPipelineMatcher, OCPPlayerProxy, OCP_ID


class TestStop(unittest.TestCase):
    def setUp(self):
        self.ocp = OCPPipelineMatcher(config={"legacy": True})
        self.sess = Session("stop-test")
        self.msg = Message("ovos.stop.ping", context={"session": self.sess.serialize()})

    def tearDown(self):
        self.ocp.shutdown()

    def _player(self, state):
        player = OCPPlayerProxy(available_extractors=[], ocp_available=False,
                                session_id=self.sess.session_id,
                                player_state=state)
        self.ocp.ocp_sessions[self.sess.session_id] = player
        return player

    def test_can_stop_follows_the_player(self):
        self.assertFalse(self.ocp.can_stop(self.msg))       # nothing played yet
        self._player(PlayerState.PLAYING)
        self.assertTrue(self.ocp.can_stop(self.msg))
        self._player(PlayerState.PAUSED)
        self.assertTrue(self.ocp.can_stop(self.msg))
        self._player(PlayerState.STOPPED)
        self.assertFalse(self.ocp.can_stop(self.msg))

    def test_stop_session_stops_legacy_playback(self):
        player = self._player(PlayerState.PLAYING)
        self.ocp.legacy_api = MagicMock()
        self.assertTrue(self.ocp.stop_session(self.sess))
        self.ocp.legacy_api.stop.assert_called_once()
        self.assertEqual(self.ocp.ocp_sessions[self.sess.session_id].player_state,
                         PlayerState.STOPPED)
        # and nothing to stop the second time
        self.assertFalse(self.ocp.stop_session(self.sess))

    def test_stop_that_reaches_ocp_again_stops_once(self):
        """On a FakeBus the player's stop topic is delivered to OCP's own stop
        handler before the send returns."""
        for ocp_available, api in ((True, "ocp_api"), (False, "legacy_api")):
            player = self._player(PlayerState.PLAYING)
            player.ocp_available = ocp_available
            player_api = MagicMock()
            again = []
            player_api.stop.side_effect = lambda **kwargs: again.append(self.ocp.stop_session(self.sess))
            setattr(self.ocp, api, player_api)
            self.assertTrue(self.ocp.stop_session(self.sess))
            self.assertEqual(again, [False])

    def _play(self, skill_id):
        """handle_play_intent with one result from ``skill_id``; returns the
        skill ids the Session was told to activate."""
        best = MagicMock(skill_id=skill_id, media_type=0, as_dict={})
        self.ocp._search = MagicMock(return_value=[best])
        self.ocp.select_best = MagicMock(return_value=best)
        self.ocp.speak_dialog = MagicMock()
        self.ocp.legacy_play = MagicMock()
        self.ocp.ocp_api = MagicMock()
        self._player(PlayerState.STOPPED)
        activated = []
        orig = Session.activate_skill
        Session.activate_skill = lambda s, sid: activated.append(sid)
        try:
            self.ocp.handle_play_intent(Message(
                "ocp:play", {"lang": "da-DK", "query": "dr p1", "media_type": 0},
                {"session": self.sess.serialize()}))
        finally:
            Session.activate_skill = orig
        return activated

    def test_provider_result_activates_ocp(self):
        """The provider's name never lands in the active skills."""
        self.ocp.media_providers = {"pyradios": MagicMock()}
        self.assertEqual(self._play("pyradios"), [OCP_ID])

    def test_skill_result_activates_the_skill(self):
        """A result from an OCP skill on the bus still activates that skill."""
        self.ocp.skill_aliases = {"ovos-skill-somafm.openvoiceos": ["somafm"]}
        self.assertEqual(self._play("ovos-skill-somafm.openvoiceos"),
                         ["ovos-skill-somafm.openvoiceos"])


class TestStopDuringASearch(unittest.TestCase):
    """OVOS-STOP-1 §4.2 and §4.3: a search is an activity that a stop ends, in its own session."""

    def setUp(self):
        self.ocp = OCPPipelineMatcher(bus=FakeBus(), config={"legacy": True})
        self.ocp.skill_aliases = {"test.skill": ["test"]}
        self.ocp.speak_dialog = MagicMock()
        self.ocp.legacy_api = MagicMock()
        self.ocp.ocp_api = MagicMock()
        self.sess = Session("searching")
        self.stream = MediaEntry(uri="http://example.com/1.mp3", title="one", skill_id="test.skill",
                                 match_confidence=90, media_type=MediaType.MUSIC,
                                 playback=PlaybackType.AUDIO)

    def tearDown(self):
        self.ocp.shutdown()

    def _message(self, msg_type, session, data=None):
        return Message(msg_type, data or {}, {"session": session.serialize()})

    def _play(self, during_search, results=None, ocp_available=False):
        """A play request; ``during_search`` runs before the search gives its results."""
        self.ocp.ocp_sessions[self.sess.session_id] = OCPPlayerProxy(
            available_extractors=[], ocp_available=ocp_available,
            session_id=self.sess.session_id, player_state=PlayerState.STOPPED)

        def search(*args, **kwargs):
            during_search()
            return results or [self.stream]

        self.ocp._search = search
        self.ocp.handle_play_intent(self._message(
            "ocp:play", self.sess, {"lang": "en-US", "query": "one", "media_type": MediaType.MUSIC}))

    def _assert_no_playback(self):
        self.ocp.legacy_api.play.assert_not_called()
        self.ocp.ocp_api.play.assert_not_called()
        self.ocp.ocp_api.populate_search_results.assert_not_called()
        self.assertEqual(self.ocp.ocp_sessions[self.sess.session_id].player_state, PlayerState.STOPPED)
        self.assertFalse(self.ocp.can_stop(self._message("ovos.stop.ping", self.sess)))

    def test_the_search_answers_the_ping_and_the_stop_cancels_it(self):
        for ocp_available in (True, False):
            with self.subTest(ocp_available=ocp_available):
                pongs = []
                topics = ("ovos.stop.pong", "skill.stop.pong")
                for topic in topics:
                    self.ocp.bus.on(topic, pongs.append)

                def stop():
                    self.ocp.bus.emit(self._message("ovos.stop.ping", self.sess))
                    self.ocp.bus.emit(self._message(f"{OCP_ID}.stop", self.sess))

                self._play(stop, ocp_available=ocp_available)
                for topic in topics:
                    self.ocp.bus.remove(topic, pongs.append)
                self.assertTrue(any(p.data["can_handle"] for p in pongs))
                self._assert_no_playback()
                # only the announcement of the search, not "I found nothing"
                self.assertEqual({c.args[0] for c in self.ocp.speak_dialog.call_args_list},
                                 {"just.one.moment"})

    def test_a_global_stop_cancels_the_search(self):
        self._play(lambda: self.ocp.bus.emit(self._message("ovos.stop", self.sess)))
        self._assert_no_playback()

    def test_a_stop_in_another_session_does_not(self):
        other = Session("other")

        def stop_the_other():
            self.assertFalse(self.ocp.can_stop(self._message("ovos.stop.ping", other)))
            self.assertFalse(self.ocp.stop_session(other))
            self.ocp.bus.emit(self._message("ovos.stop", other))

        self._play(stop_the_other)
        self.ocp.legacy_api.play.assert_called_once()

    def test_a_stop_of_one_search_does_not_reach_the_next_one(self):
        self._play(lambda: self.ocp.stop_session(self.sess))
        self._assert_no_playback()
        self._play(lambda: None)
        self.ocp.legacy_api.play.assert_called_once()

    def test_stop_the_music_during_a_search(self):
        matches = []
        self._play(lambda: matches.append(self.ocp.match_high(
            ["stop music"], "en-US", self._message("recognizer_loop:utterance", self.sess))))
        self.assertIsNotNone(matches[0])
        self.assertEqual(matches[0].match_type, "ocp:media_stop")

    def test_a_stop_just_before_the_player_starts(self):
        for ocp_available in (True, False):
            with self.subTest(ocp_available=ocp_available):
                self.ocp.set_context = lambda *args, **kwargs: self.ocp.stop_session(self.sess)
                self._play(lambda: None, ocp_available=ocp_available)
                self._assert_no_playback()

    def test_a_stop_while_the_legacy_player_starts(self):
        self.ocp.legacy_api.play.side_effect = lambda *args, **kwargs: self.ocp.stop_session(self.sess)
        self._play(lambda: None)
        self.assertEqual(self.ocp.ocp_sessions[self.sess.session_id].player_state, PlayerState.STOPPED)
        self.assertFalse(self.ocp.can_stop(self._message("ovos.stop.ping", self.sess)))

    def test_a_stopped_request_leaves_the_state_of_the_next_one(self):
        """The address of the first stream arrives when the second song plays."""
        slow = PluginStream(stream="one", extractor_id="test", title="slow", skill_id="slow.skill",
                            match_confidence=90, media_type=MediaType.MUSIC,
                            playback=PlaybackType.AUDIO)

        def extract_uri(*args, **kwargs):
            self.ocp.stop_session(self.sess)
            self._play(lambda: None)
            return "http://example.com/slow.mp3"

        with patch.object(PluginStream, "extract_uri", extract_uri):
            self._play(lambda: None, results=[slow])
        self.ocp.legacy_api.play.assert_called_once()
        self.assertEqual(self.ocp.legacy_api.play.call_args.args[0], self.stream.uri)
        player = self.ocp.ocp_sessions[self.sess.session_id]
        self.assertEqual(player.player_state, PlayerState.PLAYING)
        self.assertEqual(player.skill_id, "test.skill")
        self.assertTrue(self.ocp.can_stop(self._message("ovos.stop.ping", self.sess)))

    def test_a_stop_while_the_stream_address_is_read(self):
        """The legacy audio service gets the address of the stream, and a plugin reads it first."""
        stream = PluginStream(stream="one", extractor_id="test", title="one", skill_id="test.skill",
                              match_confidence=90, media_type=MediaType.MUSIC,
                              playback=PlaybackType.AUDIO)

        def extract_uri(*args, **kwargs):
            self.ocp.stop_session(self.sess)
            return "http://example.com/1.mp3"

        with patch.object(PluginStream, "extract_uri", extract_uri):
            self._play(lambda: None, results=[stream])
        self._assert_no_playback()


if __name__ == "__main__":
    unittest.main()
