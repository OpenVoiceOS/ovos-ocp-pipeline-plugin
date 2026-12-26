# Bus messages

<!-- agent-hint
covers: the bus topics that the plugin subscribes to and sends
source: ocp_pipeline/opm.py, ocp_pipeline/legacy.py
generated: no
verify: python3 docs/check_examples.py
see: search.md
-->

This page lists the topics for authors of skills, players and tools.

## Topics that the plugin reads

| Topic | Use |
|---|---|
| `ovos.common_play.announce` | A skill gives `skill_id`, `skill_name`, `media_types` and `aliases` |
| `ovos.common_play.register_keyword` | A skill gives `skill_id`, `label`, `media_type`, and `samples` or a `csv` path |
| `ovos.common_play.deregister_keyword` | Has no effect: [issue 200](https://github.com/OpenVoiceOS/ovos-ocp-pipeline-plugin/issues/200) |
| `ovos.common_play.search` | Needs `utterance`. Searches for the optional `query`, or for `utterance` without it, and replies on `ovos.common_play.search.response` |
| `ovos.common_play.play_search` | Searches for `utterance` and plays the best result |
| `ovos.common_play.status.response` | Player state, media state and media type |
| `ovos.common_play.track.state` | Track state |
| `ovos.common_play.SEI.get.response` | Stream extractors of the player |
| `ovos.common_play.list_backends.response` | Playback backends of the player |
| `mycroft.audio.playing_track` | Classic audio service: playback starts |
| `mycroft.audio.queue_end` | Classic audio service: the queue ends |
| `mycroft.audio.service.pause` | Classic audio service: pause |
| `mycroft.audio.service.resume` | Classic audio service: resume |
| `mycroft.audio.service.stop` | Classic audio service: stop |
| `play:query.response` | A CommonPlay skill answers a query |
| `ovos.common_play.query.response` | A search skill gives its results |
| `ovos.common_play.skill.search_start` | A search skill starts its search |
| `ovos.common_play.skill.search_end` | A search skill ends its search |

The reply to a search holds `results`, `best` and `media_type_conf`.
`OCPQuery` of ovos-bus-client reads the last three topics during a skill search.

## Topics that the plugin sends

| Topic | When |
|---|---|
| `ovos.common_play.SEI.get` | At start, and to find the player of a session |
| `ovos.common_play.status` | At start, and in the high stage |
| `ovos.common_play.list_backends` | To filter addresses with a special scheme |
| `ovos.common_play.search.start` | A search starts |
| `ovos.common_play.search.end` | A search ends |
| `ovos.common_play.search.stop` | Before a skill search |
| `ovos.common_play.query` | Search request to all skills |
| `ovos.common_play.query.<skill_id>` | Search request to one skill |
| `ovos.common_play.reset` | After the search of a play request, when no stop cancels the request |
| `ovos.common_play.play` | Starts playback |
| `ovos.common_play.search.populate` | The result list |
| `ovos.common_play.stop` | Stop |
| `ovos.common_play.next` | Next track |
| `ovos.common_play.previous` | Previous track |
| `ovos.common_play.pause` | Pause |
| `ovos.common_play.resume` | Resume |
| `ovos.common_play.home` | The `open` intent |
| `ovos.common_play.like` | The `ocp:like_song` handler |
| `ovos.common_play.liked_tracks.play` | The `ocp:play_favorites` handler |
| `ovos.common_play.<skill_id>.save` | Save a game |
| `ovos.common_play.<skill_id>.load` | Load a game |
| `mycroft.audio.service.play` | Classic audio service: play |
| `mycroft.audio.service.queue` | Classic audio service: queue |
| `mycroft.audio.service.stop` | Classic audio service: stop |
| `mycroft.audio.service.next` | Classic audio service: next |
| `mycroft.audio.service.prev` | Classic audio service: previous |
| `mycroft.audio.service.pause` | Classic audio service: pause |
| `mycroft.audio.service.resume` | Classic audio service: resume |
| `mycroft.audio.play_sound` | Error sound |
| `play:query` | Legacy stage: search request |
| `play:start` | Legacy stage: start the chosen skill |

A match gives ovos-core one of these match types:
`ocp:play`, `ocp:open`, `ocp:next`, `ocp:prev`, `ocp:pause`, `ocp:resume`, `ocp:media_stop`,
`ocp:save_game`, `ocp:load_game`, `ocp:search_error` or `ocp:legacy_cps`.

---

[← Prev](configuration.md) · [Home](index.md)
