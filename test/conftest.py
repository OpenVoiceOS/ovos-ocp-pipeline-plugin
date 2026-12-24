"""No test asks a real site: each service is replaced or has a recorded answer."""
import socket
from unittest.mock import patch

import pytest

LOCAL = (None, "", "localhost", "127.0.0.1", "::1")


@pytest.fixture(scope="session", autouse=True)
def lookups():
    """Every lookup of another machine fails. The names go in this list."""
    names = []
    real = socket.getaddrinfo

    def getaddrinfo(host, *args, **kwargs):
        if host in LOCAL:
            return real(host, *args, **kwargs)
        names.append(host)
        raise socket.gaierror(f"a test looked up {host}")

    with patch("socket.getaddrinfo", getaddrinfo):
        yield names


@pytest.fixture(autouse=True)
def no_real_site(lookups):
    before = len(lookups)
    yield
    assert lookups[before:] == [], "this test, or a thread of an earlier one, asks a real site"
