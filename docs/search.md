# Search and playback

<!-- agent-hint
covers: the two search windows, merge, ranking, filters and playback
source: ocp_pipeline/opm.py, ocp_pipeline/bridge.py
generated: no
verify: python3 docs/check_examples.py
see: media-providers.md, configuration.md
-->

This page tells you what happens after a `play` match.

## Two search windows

The plugin speaks the `just.one.moment` dialog and starts two searches at the same time.

- The **provider window** asks the [MediaProvider plugins](media-providers.md) in the same process.
- The **skill window** asks OCP search skills on the message bus.

MediaProvider plugins replace the OCP search skills.
The skill window runs only when a skill has announced itself.
When no skill and no provider is registered, the plugin speaks `no.media.skills`.

Only the high stage and `ovos.common_play.play_search` can send a request to a named skill first.
They do this when the request holds an alias of the skill, and the skill serves the media type of the request.
The providers get no request.
When the skill does not serve that type, or gives no result, all skills get the request.
The plugin does not filter the results of a request that names a skill.

## Skill window

The plugin sends `ovos.common_play.query` with the phrase and the media type.
When there is no result, it sends the query again with the type `GENERIC`.
The `search_fallback` key controls this step.
There is no second query when no skill or provider serves the media type of the request.

The window ends early on a result with a confidence of `85` or more.
The [configuration](configuration.md#search-timing) page lists the times and limits.

## Provider window

Each provider gets the query as `mediavocab.Signals`, the language and the request context.
The context holds the playback types of the device, the blocked genres, the region and the session.

- A provider that declares its media types gets a typed request only for those types.
- A provider that the session blacklists gets no request.
- A request with only media words, play verbs and filler words has no title. The provider can then browse its catalog.
- When such a request names a media type that no one serves, the providers get no request.
- For radio and news, the plugin also searches without the media word: "TSF Jazz radio" and "TSF Jazz".
- A result of the shorter phrase loses 5 points.
- The plugin keeps the first 50 results of each provider search.
- A radio or news request can run two searches for each provider.
- The window ends after `max_timeout` seconds.
- When a provider raises an error, the plugin logs it and keeps the other results.

## Merge and rank

The plugin adds the provider results to the skill results.
It drops a provider result when a skill result has the same address.
For this test, `http` and `https` are equal, and a final `/` does not count.
It keeps all playlists.

A provider can declare no media types.
For a typed request, the plugin caps its confidence at `50`.
The cap is `49` when a skill, or a provider that declares its media types, answers with `50` or more.
The capped result then ranks below that answer.
A result of another source below `50` can lose against a capped result.
A `min_score` above the cap removes the capped results.

## Filters

| Filter | Removes |
|---|---|
| `min_score` | A result with a lower confidence |
| `filter_media` | A result of another media type, when the type is not `GENERIC`. Playlists stay |
| `filter_SEI` | An address that needs a stream extractor or a playback backend that is not available |
| "audio only" words | A result that is not audio. Playlists stay with the OCP player |
| "video only" words | A result that is not video. Playlists stay |
| Classic audio service | A result that is not audio |

The words come from `audio_only.voc` and `video_only.voc`.
The `playback_mode` key sets the same filters without the words: `10` keeps audio results, and `20` keeps video results.
The "audio only" words and the classic audio service win over the value `20`.

## Choose and play

The plugin chooses the result with the highest confidence that the session does not blacklist.
When two results are equal, the first one wins.
When there is no usable result, it speaks `cant.play`.

The plugin asks the player of the session for its stream extractors.
When the player answers, the plugin sends `ovos.common_play.play`.
It then sends the result list with `ovos.common_play.search.populate`.
When the player does not answer, or `legacy` is `true`, the plugin uses the classic audio service.

A `stop` from the stop pipeline also acts on a session that plays, is paused or searches for a play request.
The "stop music" command of the high stage does the same.
After a stop during a search, the search runs to its end, but the plugin does not start a result.

## Limits

- A provider result does not keep the album: [issue 201](https://github.com/OpenVoiceOS/ovos-ocp-pipeline-plugin/issues/201).
- The classic audio service path can hang during the extraction of an address: [issue 36](https://github.com/OpenVoiceOS/ovos-ocp-pipeline-plugin/issues/36).

---

[← Prev](languages.md) · [Home](index.md) · [Next →](media-providers.md)
