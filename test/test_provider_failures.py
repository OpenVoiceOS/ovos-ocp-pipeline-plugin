"""A real provider that is offline, slow or without a key leaves the others alone.

Each provider is loaded through its entry point and asked by the real pipeline, next to
a provider that always answers. Only the network below the provider is replaced.
"""
import gc
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

import pytest
import requests
from mediavocab import MediaType as MVMediaType, Release, Work
from ovos_utils.fakebus import FakeBus
from ovos_utils.ocp import MediaType
from ovoscope import MediaProviderHarness

from ocp_pipeline.opm import OCPPipelineMatcher

# entry point: configuration, a media type that it serves
ONLINE = {"bandcamp": ({}, MediaType.MUSIC),
          "pyradios": ({}, MediaType.RADIO),
          "somafm": ({}, MediaType.RADIO),
          "soundcloud": ({}, MediaType.MUSIC),
          "spotify": ({}, MediaType.MUSIC),
          "tunein": ({}, MediaType.RADIO),
          "youtube": ({}, MediaType.VIDEO),
          "youtube_music": ({}, MediaType.MUSIC)}
# their catalogue is in the package or on the disk
NO_NETWORK = {"local": ({}, MediaType.MUSIC),
              "news": ({}, MediaType.NEWS),
              "radio_spain": ({}, MediaType.RADIO),
              "radio_tuga": ({}, MediaType.RADIO)}
ALL = {**ONLINE, **NO_NETWORK}
TIMEOUT = 2

pytestmark = pytest.mark.skipif(sys.version_info < (3, 11),
                                reason="some provider plugins need Python 3.11")


class Always:
    name = "always"

    def search(self, signals, **_):
        return [Release(work=Work(title="Good Song", media_type=MVMediaType.MUSIC),
                        uri="http://good/1", match_confidence=0.9)]


class Network:
    """Every lookup and connection fails, at once or after :attr:`released`."""

    def __init__(self, slow):
        self.slow = slow
        self.attempts = 0
        self.released = threading.Event()

    def fail(self, *_, **__):
        self.attempts += 1
        if self.slow:
            self.released.wait(60)
        raise socket.gaierror("no network")


def drop_open_connections():
    """Shut down each open connection, so that a client that kept one must connect again."""
    for sock in [o for o in gc.get_objects() if isinstance(o, socket.socket)]:
        if sock.fileno() != -1 and sock.family in (socket.AF_INET, socket.AF_INET6):
            try:
                sock.getpeername()  # fails for a server that listens
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass  # not connected


@pytest.fixture
def network(request):
    net = Network(request.param == "slow")
    before = set(threading.enumerate())
    with patch("socket.getaddrinfo", net.fail), patch("socket.gethostbyname_ex", net.fail), \
            patch("socket.socket.connect", net.fail), patch("socket.socket.connect_ex", net.fail), \
            patch("tutubo.ytmus._YTMUS", None):
        drop_open_connections()
        yield net
        net.released.set()
        for thread in set(threading.enumerate()) - before:
            thread.join(30)  # a retry must not reach the next test or the real network


@pytest.fixture
def open_connection():
    """A session with an open connection, its URL and the paths that the server got."""
    paths = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"  # keeps the connection open

        def do_GET(self):
            paths.append(self.path)
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"
    with requests.Session() as session:
        session.trust_env = False
        session.get(f"{url}/before", timeout=5)
        yield session, url, paths
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("network", ["offline"], indirect=True)
def test_a_connection_of_an_earlier_test_is_not_used(open_connection, network):
    session, url, paths = open_connection
    with pytest.raises(requests.ConnectionError):
        session.get(f"{url}/after", timeout=5)
    assert paths == ["/before"]


def ask(name, config, media_type):
    """The titles that play and the seconds that the search took."""
    provider = MediaProviderHarness.from_entrypoint(name, config=config).provider
    pipeline = OCPPipelineMatcher.__new__(OCPPipelineMatcher)
    pipeline.bus, pipeline.config = FakeBus(), {"max_timeout": TIMEOUT}
    pipeline.media_providers = {name: provider, "always": Always()}
    start = time.monotonic()
    results = pipeline._search_providers("zz top", media_type, "en-US")
    return [r["title"] for r in results], time.monotonic() - start


@pytest.mark.parametrize("network", ["offline", "slow"], indirect=True)
@pytest.mark.parametrize("name", ALL)
def test_without_a_network(name, network):
    token = {"access_token": "t", "expires_at": time.time() + 3600}
    with patch("ovos_media_provider_spotify.spotify_client.get_oauth_token", return_value=token):
        titles, seconds = ask(name, *ALL[name])
    assert "Good Song" in titles
    assert seconds < TIMEOUT + 1
    assert bool(network.attempts) == (name in ONLINE)  # the provider did try


@pytest.mark.parametrize("network", ["offline"], indirect=True)
def test_spotify_without_a_key(network):
    with patch("ovos_media_provider_spotify.spotify_client.get_oauth_token",
               side_effect=KeyError("ocp_spotify")):
        titles, _ = ask("spotify", {}, MediaType.MUSIC)
    assert titles == ["Good Song"]
    assert network.attempts == 0
