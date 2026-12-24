# AGENTS.md

This package is the OVOS Common Play (OCP) intent pipeline plugin.
It matches media requests, searches providers and skills, and starts playback.

## Map

| Path | Content |
|---|---|
| `ocp_pipeline/opm.py` | Both pipeline classes, the matchers, the search and the bus handlers |
| `ocp_pipeline/put_request.py` | Rules for play requests with a "put" verb |
| `ocp_pipeline/context_classify.py` | Wrapper of ovos-media-classifier and its content filter |
| `ocp_pipeline/media_type_map.py` | Map between `mediavocab` and `ovos_utils` media types |
| `ocp_pipeline/bridge.py` | Provider query signals and provider results |
| `ocp_pipeline/legacy.py` | Mycroft CommonPlay bus protocol |
| `ocp_pipeline/locale/` | Intent, vocabulary and dialog files |
| `ocp_pipeline/version.py` | Version, written by the release workflow. Do not edit it |
| `test/` | Test suite, with `media_sentences.jsonl` and recorded answers |
| `docs/` | User pages and `check_examples.py` |

## Setup and tests

`.github/workflows/build-tests.yml` installs the `test` extra and runs `pytest test`.
It needs the system package `swig`.

```bash
uv venv
uv pip install --python .venv/bin/python --prerelease=allow -e ".[test]"
.venv/bin/pytest test -v
```

`.github/workflows/lint.yml` runs ruff:

```bash
ruff check . --exclude _gh_automations
```

Check the documentation tables against the source:

```bash
python3 docs/check_examples.py
```

Other workflows check the locales (`locale-check.yml`), the entry points (`opm-check.yml`),
the licenses, the dependencies and the repository files.
`coverage.yml` measures the coverage of `ocp_pipeline`.

## Rules that a test enforces

- Each line of a locale file must expand as a template (`test_locale_templates.py`).
- Each locale must register under padacioso, with no blank sample (`test_locale_registration.py`).
- No two locale paths can differ only in case (`test_locale_paths.py`).
- A comment line in a `.voc` file is not vocabulary (`test_voc_comment_lines.py`).
- Each `ocp:` intent sends the handler done signal (`test_intent_completion.py`).
- A "put" request for a timer, a light or the volume must not match (`test_put_media_requests.py`).
- A row of `media_sentences.jsonl` with `"works": true` must keep its result (`test_media_sentences.py`).
- A play request loses one play verb (`test_play_verb.py`).
- Each `playback_mode` value keeps the results of the kind that it names (`test_playback_mode.py`).
- A test that looks up another machine fails (`conftest.py`).

## Text rules

Write documentation in Simplified Technical English.
Change the tables in `docs/` when you change a key, a topic, an intent or a locale.
