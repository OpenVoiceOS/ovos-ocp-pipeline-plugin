"""Requests that the deprecated OCP search skills answer, asked of the provider plugins.

``media_sentences.jsonl`` has one request per line: ``skill`` is the provider that
replaces the skill, ``expect`` a word of the title or artist that must play (empty: any
result of the provider). The real pipeline and the real plugins run; only the answers of
the services are recorded, in ``media_sentences_recorded.json``.

A row with ``"works": true`` must keep its result. The others are known losses. To record
new answers and to update ``works``, run this file with an internet connection:
``python test/test_media_sentences.py``.
"""
import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from ovos_bus_client.message import Message
from ovos_config import Configuration
from ovos_utils.fakebus import FakeBus
from ovos_utils.ocp import MediaType

from ocp_pipeline.opm import OCPPipelineMatcher

HERE = Path(__file__).parent
SENTENCES = HERE / "media_sentences.jsonl"
RECORDED = HERE / "media_sentences_recorded.json"
PROVIDERS = ("somafm", "pyradios", "news", "youtube_music")
STREAM_PLUGINS = ["news//", "rss//", "youtube//", "youtube.channel.live//", "m3u//", "ytdl//"]

pytestmark = pytest.mark.skipif(sys.version_info < (3, 11),
                                reason="the provider plugins need Python 3.11")


class Recorded:
    """The answers of the services, by service, call and arguments."""

    def __init__(self, live=None):
        self.answers = json.loads(RECORDED.read_text("utf-8")) if RECORDED.exists() else {}
        self.live = live
        self.missing = set()

    def answer(self, service, call, *args):
        key = " ".join([service, call, *map(str, args)])
        if key not in self.answers:
            if self.live is None:
                self.missing.add(key)
                return {} if call.startswith("get_") else []
            self.answers[key] = self.live(service, call, *args)
        return self.answers[key]


class YTMusic:
    def __init__(self, recorded):
        self.recorded = recorded

    def search(self, query, filter=None):
        return [dict(r) for r in self.recorded.answer("ytmusic", "search", query, filter)]

    def get_artist(self, browse_id):
        return self.recorded.answer("ytmusic", "get_artist", browse_id)

    def get_album(self, browse_id):
        return self.recorded.answer("ytmusic", "get_album", browse_id)

    def get_playlist(self, browse_id):
        return self.recorded.answer("ytmusic", "get_playlist", browse_id)


class RadioBrowser:
    def __init__(self, recorded):
        self.recorded = recorded

    def search(self, name="", **_):
        return self.recorded.answer("radio-browser", "search", name)


def play(rows, recorded):
    """The result that plays for each row, None when nothing does."""
    from radiosoma import SomaFmStation

    Configuration()["secondary_langs"] = sorted({r["lang"] for r in rows})
    bus = FakeBus()
    bus.on("ovos.common_play.SEI.get", lambda m: bus.emit(m.response({"SEI": STREAM_PLUGINS})))
    pipeline = OCPPipelineMatcher(bus, {"min_timeout": 0, "max_timeout": 60})
    # another installed provider would change the results
    pipeline.media_providers = {p: pipeline.media_providers[p] for p in PROVIDERS}
    pipeline.media_providers["pyradios"]._rb = RadioBrowser(recorded)

    def stations(*_):
        return (SomaFmStation(raw) for raw in recorded.answer("somafm", "channels"))

    results = []
    with patch("ovos_media_provider_somafm.get_stations", stations), \
            patch("tutubo.ytmus._get_ytmus", lambda *_, **__: YTMusic(recorded)):
        for row in rows:
            def message():
                return Message("", {}, {"session": {"session_id": "s", "lang": row["lang"]}})

            match = None
            for level in (pipeline.match_high, pipeline.match_medium, pipeline.match_low):
                match = match or level([row["utterance"]], row["lang"], message())
            if match is None or match.match_type != "ocp:play":
                results.append(None)
                continue
            found = pipeline._search(match.match_data["query"],
                                     MediaType(int(match.match_data["media_type"])),
                                     row["lang"], message=message())
            results.append(pipeline.select_best(found, message()) if found else None)
    pipeline.shutdown()
    return results


def is_right(row, result):
    return (result is not None and result.skill_id == row["skill"] and
            row["expect"].lower() in f"{result.title} {result.artist}".lower())


def load():
    return [json.loads(line) for line in SENTENCES.read_text("utf-8").splitlines()]


def table(rows, results):
    lines = ["| Provider | Language | Request | Plays | Result |",
             "| :--- | :--- | :--- | :--- | :--- |"]
    for row, r in zip(rows, results):
        state = {(True, True): "same", (False, True): "better", (True, False): "WORSE",
                 (False, False): "known loss"}[row["works"], is_right(row, r)]
        plays = f"{r.skill_id}: {r.title} ({int(r.match_confidence)})" if r else "nothing"
        lines.append(f"| {row['skill']} | {row['lang']} | {row['utterance']} | {plays} | {state} |")
    return "\n".join(lines)


def test_media_sentences(capsys):
    rows, recorded = load(), Recorded()
    text = table(rows, play(rows, recorded))
    with capsys.disabled():
        print("\n" + text)
        if recorded.missing:
            print("not recorded:", *sorted(recorded.missing), sep="\n  ")
    worse = [line for line in text.splitlines() if line.endswith("| WORSE |")]
    assert not worse, "\n".join(worse)


def record():
    """Ask the real services for what is not recorded, and update ``works``."""
    import pyradios
    import ytmusicapi
    from radiosoma import get_stations

    station = ("name", "url_resolved", "favicon", "tags", "codec", "bitrate", "language",
               "countrycode", "stationuuid", "clickcount")
    track = ("resultType", "title", "artist", "artists", "album", "videoId", "browseId",
             "playlistId", "audioPlaylistId", "duration", "videoType", "year")
    clients = {}

    def client(make):
        if make not in clients:
            clients[make] = make()
        return clients[make]

    def keep(item, fields):
        return {k: item[k] for k in fields if k in item}

    def live(service, call, *args):
        print("asking", service, call, *args)
        if service == "somafm":
            return [{k: v for k, v in s.raw.items() if k != "lastPlaying"} for s in get_stations()]
        if service == "radio-browser":
            found = client(pyradios.RadioBrowser).search(
                name=args[0], limit=10, hidebroken=True, order="clickcount", reverse=True)
            return [keep(s, station) for s in found]
        yt = client(ytmusicapi.YTMusic)
        if call == "search":
            found = yt.search(args[0], filter=args[1])
            return [keep(r, track) for r in found[:10 if args[1] == "songs" else 1]]
        answer = getattr(yt, call)(args[0])
        tracks = answer["songs"].get("results", []) if call == "get_artist" else answer["tracks"]
        tracks = [keep(t, track) for t in tracks[:3]]
        if call == "get_artist":
            return {"name": answer["name"], "songs": {"results": tracks}}
        return {**keep(answer, track), "tracks": tracks}

    rows, recorded = load(), Recorded(live)
    results = play(rows, recorded)
    print(table(rows, results))
    RECORDED.write_text(json.dumps(recorded.answers, ensure_ascii=False, indent=1,
                                   sort_keys=True) + "\n", "utf-8")
    SENTENCES.write_text("".join(
        json.dumps({**row, "works": is_right(row, r)}, ensure_ascii=False) + "\n"
        for row, r in zip(rows, results)), "utf-8")


if __name__ == "__main__":
    record()
