"""Play requests that use a "put" verb ("metti", "posa", "põe", "coloca").

The same verbs set lights, timers and the volume, so the verb alone is not a
play request. It needs media evidence: a name that a skill registered as a
media keyword, a music genre, or a "put to play" construction. A locale
without a ``put.voc`` has no such requests.
"""
import re
from functools import lru_cache
from os.path import dirname, join
from typing import List, Optional

from ahocorasick_ner import AhocorasickNER
from ovos_spec_tools.resources import LocaleResources, strip_samples
from ovos_utils.log import LOG

_RESOURCES = LocaleResources(join(dirname(__file__), "locale"))


def _alternatives(samples: List[str]) -> str:
    longest_first = sorted(samples, key=len, reverse=True)
    return "(?:" + "|".join(re.escape(s) for s in longest_first) + ")"


@lru_cache(maxsize=None)
def _voc_pattern(base_name: str, lang: str) -> Optional[re.Pattern]:
    """The whole-word matcher of a vocabulary, None when ``lang`` has none."""
    samples = _RESOURCES.voc_list(base_name, lang)
    if not samples:
        return None
    return re.compile(r"(?<!\w)" + _alternatives(samples) + r"(?!\w)")


def strip_put_verb(utterance: str, lang: str) -> Optional[str]:
    """The text after a leading "put" verb, None when there is no such verb."""
    verb = _voc_pattern("put", lang)
    match = verb.match(utterance) if verb else None
    # "posa't la gorra" and "põe-te a pau" are titles with another verb form
    if match is None or not utterance[match.end():match.end() + 1].isspace():
        return None
    return utterance[match.end():].strip()


def starts_with_media_word(phrase: str, lang: str, media_words: List[str]) -> bool:
    """True when the first word of ``phrase`` after its articles is a media word."""
    link = _alternatives(_RESOURCES.voc_list("put_link", lang))
    return re.match(rf"(?:{link}(?!\w)\s*)*{_alternatives(media_words)}(?!\w)",
                    phrase) is not None


def is_put_control(utterance: str, lang: str, media_words: List[str]) -> bool:
    """True for "pon la música más alta" and "mets la chanson suivante".

    They change the volume or the track, so they hold nothing to search. A
    request with any other word is not one of them: "pon la canción la noche
    anterior" has the title "la noche anterior".
    """
    control = _voc_pattern("put_control", lang)
    phrase = strip_put_verb(utterance, lang)
    if not control or not phrase or not control.search(phrase):
        return False
    rest = control.sub(" ", phrase)
    return not strip_samples(rest, [*media_words, *_RESOURCES.voc_list("put_link", lang)]).strip()


def put_request_media(utterance: str, lang: str,
                      ner: AhocorasickNER) -> Optional[str]:
    """The media that a "put" request names, None without media evidence."""
    phrase = strip_put_verb(utterance, lang)
    if not phrase:
        return None
    return _known_media(phrase, lang, ner) or _put_to_play(phrase, lang)


def _known_media(phrase: str, lang: str, ner: AhocorasickNER) -> Optional[str]:
    """The registered names and genres, when ``phrase`` holds nothing else.

    Articles and phrases such as "un po' di" may surround them. Any other word
    means that the name is not the object: "metti marco al telefono".
    """
    spans = []
    if len(ner.automaton):
        try:
            spans = [(e["start"], e["end"] + 1) for e in ner.tag(phrase)]
        except Exception as e:  # a skill registers names on another thread
            LOG.error(f"failed to extract media entities: ({e})")
    genre = _voc_pattern("music_genre", lang)
    if genre:
        spans += [m.span() for m in genre.finditer(phrase)]
    if not spans:
        return None
    rest = phrase
    for start, end in spans:
        rest = rest[:start] + " " * (end - start) + rest[end:]
    if strip_samples(rest, _RESOURCES.voc_list("put_link", lang)).strip():
        return None
    return phrase[min(s for s, _ in spans):max(e for _, e in spans)]


def _put_to_play(phrase: str, lang: str) -> Optional[str]:
    """X in "põe pra tocar X" and "põe X pra tocar".

    An alarm, a bell, a time or a place takes the same construction, and most
    of them come with an article or a preposition. Those requests are refused,
    so a title with one of these words is refused too.
    """
    to_play = _voc_pattern("put_to_play", lang)
    if to_play is None:
        return None
    cue = to_play.match(phrase) or re.search(to_play.pattern + "$", phrase)
    if cue is None:
        return None
    name = (phrase[:cue.start()] + phrase[cue.end():]).strip()
    refused = _voc_pattern("put_to_play_refused", lang)
    if not name or refused.search(name) or re.search(r"\d", name):
        return None
    return name
