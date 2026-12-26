"""No two locale paths differ only in case.

uv refuses such a wheel on a filesystem that ignores case (macOS, Windows).
"""
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCALE = ROOT / "ocp_pipeline" / "locale"


def test_no_two_locale_paths_differ_only_in_case():
    paths = Counter(str(p.relative_to(LOCALE)).lower() for p in LOCALE.rglob("*"))
    assert paths and [p for p, n in paths.items() if n > 1] == []
