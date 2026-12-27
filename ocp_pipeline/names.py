"""The names that skills and media providers know, kept on disk."""
import sqlite3
import threading
import unicodedata
from typing import Dict, Iterable, List, Tuple, Union

from ovos_spec_tools.resources import normalize_for_match
from ovos_utils.log import LOG

BATCH = 1000  # names in one write, so that a request waits a few milliseconds at most

Match = Dict[str, Union[int, str]]


def _word_spans(text: str) -> List[Tuple[int, int]]:
    """The places of the words. A vowel sign, as in Hindi, is part of its word."""
    spans, start = [], None
    for i, c in enumerate(text + " "):
        if c.isalnum() or c == "_" or unicodedata.category(c).startswith("M"):
            start = i if start is None else start
        elif start is not None:
            spans.append((start, i))
            start = None
    return spans


class NameIndex:
    """Finds known names in a text, without a copy of the names in memory.

    A name counts only as whole words, so each run of words of the text is one key
    to look up. Capital letters, accents and punctuation make no difference.
    """

    def __init__(self):
        # The empty path is a private database of this process. SQLite writes it to a
        # temporary file when it outgrows its cache, and deletes it at the end.
        self._db = sqlite3.connect("", check_same_thread=False)
        self._db.execute("CREATE TABLE names (key TEXT, label TEXT, source TEXT, "
                         "PRIMARY KEY (key, label, source)) WITHOUT ROWID")
        self._lock = threading.Lock()
        self._open = True
        self._longest = 0  # words in the longest name

    def add(self, source: str, names: Iterable[Tuple[str, str]]) -> None:
        """Add ``(label, name)`` pairs of a skill, a provider or a file.

        When ``names`` raises, the names before the error stay.
        """
        batch: List[Tuple[str, str]] = []
        try:
            for pair in names:
                batch.append(pair)
                if len(batch) == BATCH:
                    self._write(source, batch)
                    batch = []
        finally:
            self._write(source, batch)

    def _write(self, source: str, names: List[Tuple[str, str]]) -> None:
        rows = [(key, label, source) for label, name in names if (key := normalize_for_match(name))]
        longest = max((len(_word_spans(name)) for _, name in names), default=0)
        with self._lock:
            if self._open:
                with self._db:
                    self._db.executemany("INSERT OR IGNORE INTO names VALUES (?, ?, ?)", rows)
                self._longest = max(self._longest, longest)

    def remove(self, source: str, label: str) -> None:
        """Remove the names that ``source`` added with ``label``."""
        with self._lock:
            if self._open:
                with self._db:
                    self._db.execute("DELETE FROM names WHERE source = ? AND label = ?",
                                     (source, label))

    def find(self, text: str) -> List[Match]:
        """Each known name in ``text``, also one inside a longer name."""
        words = _word_spans(text)
        places: Dict[str, List[Tuple[int, int]]] = {}
        for i, (start, _) in enumerate(words):
            for _, end in words[i:i + self._longest]:
                places.setdefault(normalize_for_match(text[start:end]), []).append((start, end))
        if not places:
            return []
        keys = list(places)
        found = []
        with self._lock:
            if not self._open:
                return []
            try:
                for i in range(0, len(keys), 500):  # old versions of SQLite take 999 values
                    part = keys[i:i + 500]
                    found += self._db.execute(
                        "SELECT DISTINCT key, label FROM names WHERE key IN "
                        f"({','.join('?' * len(part))})", part)
            except sqlite3.Error as e:  # for example, a full disk
                LOG.error(f"failed to look up media names: {e}")
        return [{"start": start, "end": end, "word": text[start:end], "label": label}
                for key, label in found for start, end in places[key]]

    def tag(self, text: str, min_length: int = 5) -> List[Match]:
        """The longest names in ``text`` that do not overlap, in their order.

        A name with two labels is there two times. A short name is left out, because
        it is often an ordinary word.
        """
        taken: List[Tuple[int, int]] = []
        matches = [m for m in self.find(text) if m["end"] - m["start"] >= min_length]
        matches.sort(key=lambda m: (m["start"] - m["end"], m["start"], m["label"]))
        selected = []
        for m in matches:
            span = m["start"], m["end"]
            if span in taken or all(span[1] <= s or span[0] >= e for s, e in taken):
                taken.append(span)
                selected.append(m)
        return sorted(selected, key=lambda m: m["start"])

    def close(self) -> None:
        with self._lock:
            if self._open:
                self._open = False
                self._db.close()
