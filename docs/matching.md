# What the plugin matches

<!-- agent-hint
covers: pipeline stage IDs, intents, player state rules, put requests, match examples, the legacy stage
source: ocp_pipeline/opm.py, ocp_pipeline/put_request.py, ocp_pipeline/legacy.py, ocp_pipeline/locale/en-US/
generated: no
verify: python3 docs/check_examples.py
see: languages.md, search.md
-->

This page tells you which utterances each pipeline stage takes, and what it does with them.

## Pipeline stages

Put the stage IDs in `intents.pipeline`. The order of the list sets the priority.

| Stage ID | Method | What it takes |
|---|---|---|
| `ovos-ocp-pipeline-plugin-high` | `match_high` | Command templates: play, open and playback control |
| `ovos-ocp-pipeline-plugin-medium` | `match_medium` | An utterance that the media classifier reads as a media request |
| `ovos-ocp-pipeline-plugin-low` | `match_low` | An utterance that holds a name from a skill or an [`entity_csvs`](configuration.md#plugin-block) file |
| `ovos-ocp-pipeline-plugin-legacy` | `match` | A play command for Mycroft CommonPlay skills |

The default pipeline of ovos-config holds the `-high` and `-medium` stages.
ovos-core also reads the older names `ocp_high`, `ocp_medium`, `ocp_low` and `ocp_legacy`.

## High stage

The high stage compares the utterance with command templates.

| Intent | en-US sentence | The player must | Effect |
|---|---|---|---|
| `play` | `play {query}` | be in any state | Searches and plays |
| `open` | `open the media player` | be in any state, when the media is not a game | Sends `ovos.common_play.home` |
| `media_stop` | `stop music` | search, play or be paused | Stops playback, or cancels the play request |
| `next` | `next song` | play or be paused, when the media is not a game | Goes to the next track |
| `prev` | `previous song` | play or be paused, when the media is not a game | Goes to the previous track |
| `pause` | `pause the music` | play | Pauses |
| `resume` | `resume` | be paused | Resumes |
| `save_game` | `save the game` | play or pause a game | Sends the save message to the game skill |
| `load_game` | `load the game` | play or pause a game | Sends the load message to the game skill |

The media is a game when the last media type of the session is `GAME`.
When the player is not in the necessary state, the stage does not match.
The utterance then goes to the next pipeline stage.
The plugin keeps one player state for each session.

The high stage has these rules:

- A skill must have announced itself, or a MediaProvider must be loaded.
- The templates exist only for `lang` and `secondary_langs` of `mycroft.conf`.
- The engine is padatious when it is installed, and padacioso when it is not.
- A match with a confidence below `0.7` does not count.
- An utterance with a word of the alerts, sound or parrot vocabularies does not match.
- "spiel" (de-DE) and "reproduce" (es-ES) are also a noun or another verb form. A `play` template with such a word matches only when the word is first, or follows words such as "bitte" or "por favor". Another play verb before the word also keeps the match.

In de-DE and es-ES, some whole utterances control the player or a game, such as "spiel weiter" and "reproduce siguiente".
The high, medium and low stages do not search for them.

The locale folders also hold `featured`, `like_song`, `play_favorites` and `read` templates.
The plugin does not load them.

## Medium stage

The medium stage asks the [media classifier](configuration.md#media-classifier) for a media type.
A media type other than `GENERIC` makes the utterance a `play` request.
This stage does not require an installed skill or provider.

The classifier can only answer with a media type that a skill or a provider serves.
When none serves a type, the classifier can answer with each type.
When exactly one type is served, the classifier uses all types to decide if the utterance is a media request.
When that one type is not `GENERIC`, the request then gets it.
When only `GENERIC` is served, the classifier can answer with each type.

The [content filter](configuration.md#content-filter) can decline a request.
The plugin removes one play verb, at most, from the text that it searches for.
The verb is a word of `Play.voc`.
The plugin takes the first one, so a later verb in a title stays.
In eu-ES, where the verb can be last, the plugin can take the last one.
"play play by moby" searches for "play by moby".

## Low stage

The low stage needs a name that a skill registered with `ovos.common_play.register_keyword`, or a name from an [`entity_csvs`](configuration.md#plugin-block) file.
The aliases of `ovos.common_play.announce` also count.
This applies to a skill that serves music, movies, short films, podcasts, audiobooks, news, TV, radio or adult content.
The name must have five characters or more.
The classifier confidence must be `0.3` or more.
The [content filter](configuration.md#content-filter) can decline the request.

## "Put" requests

In some languages, a verb such as "metti", "pon" or "põe" asks to play media and also to set things.
The medium stage takes such a request only with media evidence:

- A name of five characters or more, from a skill or an `entity_csvs` file: "metti i queen".
- A music genre, in the languages that have `music_genre.voc`: "posa jazz".
- A "put to play" phrase, in the languages that have `put_to_play.voc`: "põe pra tocar aquarela".
- A media word that the classifier knows: "põe um filme".
- The name of a loaded [media provider](media-providers.md) at the end of the request: "metti volare su spotify".

The provider name counts in ca-ES, es-ES, fr-FR, gl-ES, it-IT, pt-BR and pt-PT.
The search text keeps it.
Say `music_assistant` as "music assistant".
The names `local` and `news` do not count.

A request that only changes the volume or the track does not match.
The [languages](languages.md) page lists the languages with "put" requests.

## Name a skill

When the high stage takes an utterance that holds an alias of an announced skill, the plugin searches that skill first, if the skill serves the media type of the request.
The medium and low stages can accept an utterance because it holds an alias, but they do not search the named skill first. The skill search and the provider search then run at the same time.
A request without a media word can have the type `GENERIC`.
All skills then get it at the same time, unless the named skill serves `GENERIC`.
The alias stays in the search text.

## Match examples

The test suite asserts the result and the query of each row.
For a "put" row with a match, the test accepts the high stage or the medium stage.

| Language | Utterance | Stage | Result | Query | Test file |
|---|---|---|---|---|---|
| en-US | play some jazz | high | match | | `test/test_providers_only.py` |
| it-IT | riproduci bella ciao | high | match | | `test/test_it_it_tell_requests.py` |
| it-IT | raccontami la favola di cenerentola | high | match | cenerentola | `test/test_it_it_tell_requests.py` |
| it-IT | raccontami una barzelletta | high | no match | | `test/test_it_it_tell_requests.py` |
| it-IT | metti i queen | medium | match | queen | `test/test_put_media_requests.py` |
| pt-BR | põe pra tocar aquarela | medium | match | aquarela | `test/test_put_media_requests.py` |
| pt-PT | põe um filme | medium | match | um filme | `test/test_put_media_requests.py` |
| es-ES | pon música de shakira | medium | match | música de shakira | `test/test_put_media_requests.py` |
| fr-FR | mets le volume à 50 | medium | no match | | `test/test_put_media_requests.py` |

A match for a play request has the match type `ocp:play`.
The "metti i queen" row needs a skill that registered the name "Queen".

## Limits

- A "put" verb with only a station name does not match without a registered name: [issue 249](https://github.com/OpenVoiceOS/ovos-ocp-pipeline-plugin/issues/249).
- Some volume requests with a "put" verb start a search: [issue 230](https://github.com/OpenVoiceOS/ovos-ocp-pipeline-plugin/issues/230).
- When a named service has no result, another service plays without a notice: [issue 248](https://github.com/OpenVoiceOS/ovos-ocp-pipeline-plugin/issues/248).

## Legacy CommonPlay stage

The `ovos-ocp-pipeline-plugin-legacy` stage serves old Mycroft CommonPlay skills.
It is not in the default pipeline.
It takes a `play` template match and sends `play:query`.
It collects the replies for five seconds and sends `play:start` to the best skill.
When there is no reply, it plays an error sound.

---

[Home](index.md) · [Next →](languages.md)
