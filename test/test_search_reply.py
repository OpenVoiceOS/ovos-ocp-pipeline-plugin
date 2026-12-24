"""The reply to ``ovos.common_play.search`` can leave the process."""
import pytest
from ovos_bus_client.message import Message
from ovos_utils.fakebus import FakeBus
from ovos_utils.ocp import MediaType, PlaybackType

from ocp_pipeline.opm import OCPPipelineMatcher

COMMON = {"media_type": MediaType.NEWS, "playback": PlaybackType.AUDIO, "skill_id": "news.test"}
STREAM = {"title": "stream", "stream": "https://news.example/feed.xml", "extractor_id": "rss", **COMMON}
ENTRY = {"title": "entry", "uri": "https://news.example/now.mp3", **COMMON}
PLAYLIST = {"title": "playlist", "playlist": [ENTRY], **COMMON}


@pytest.fixture
def search(monkeypatch):
    bus = FakeBus()
    ocp = OCPPipelineMatcher(bus=bus, config={})
    ocp.media_providers = {}
    replies = []
    bus.on("ovos.common_play.search.response", replies.append)

    def _search(*tracks):
        monkeypatch.setattr(ocp, "_execute_query",
                            lambda *a, **k: [{"results": [dict(t) for t in tracks]}])
        monkeypatch.setattr(ocp, "filter_results", lambda results, *a, **k: results)
        ocp.handle_search_query(Message("ovos.common_play.search",
                                        {"utterance": "the news", "lang": "en-US"}))
        return Message.deserialize(replies[-1].serialize()).data

    yield _search
    ocp.shutdown()


@pytest.mark.parametrize("best", [STREAM, ENTRY, PLAYLIST], ids=lambda t: t["title"])
def test_every_type_of_result_is_sent_as_a_dict(search, best):
    others = [t for t in (STREAM, ENTRY, PLAYLIST) if t is not best]
    data = search({**best, "match_confidence": 90},
                  *[{**t, "match_confidence": 60} for t in others])
    assert data["best"]["title"] == best["title"]
    assert [r["title"] for r in data["results"]] == [best["title"], *[t["title"] for t in others]]


def test_a_stream_keeps_what_the_player_needs(search):
    best = search({**STREAM, "match_confidence": 90})["best"]
    assert (best["stream"], best["extractor_id"]) == (STREAM["stream"], "rss")


def test_no_result(search):
    data = search()
    assert (data["best"], data["results"]) == (None, [])
