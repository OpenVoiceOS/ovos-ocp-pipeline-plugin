# Configuration

<!-- agent-hint
covers: each mycroft.conf key that the plugin, its search and its classifier read
source: ocp_pipeline/opm.py, ocp_pipeline/context_classify.py
generated: no
verify: python3 docs/check_examples.py
see: media-providers.md, search.md
-->

This page lists the `mycroft.conf` keys that change what the plugin does.

## Plugin block

The plugin reads `intents.ovos-ocp-pipeline-plugin`.
It reads `intents.OCP` only when that block does not exist or is empty.
ovos-config has the `ovos-ocp-pipeline-plugin` block by default, so `intents.OCP` has no effect there.

| Key | Default | Effect |
|---|---|---|
| `min_score` | `50` | Lowest confidence, from 0 to 100, of a result. The default block of ovos-config sets `40` |
| `filter_media` | `true` | Removes results of another media type |
| `filter_SEI` | `true` | Removes results that need a missing stream extractor or backend |
| `playback_mode` | unset | `0` no preference, `10` audio only, `20` video only |
| `search_fallback` | `true` | Searches again with the type `GENERIC` when a search for a served media type finds nothing |
| `max_timeout` | `15` | Time limit of the provider window and of each skill query, in seconds |
| `legacy` | unset | `true` uses the classic audio service, not the OCP player |
| `media_providers` | unset | [Provider settings](media-providers.md) |
| `media_classifier` | unset | A block for the classifier and content filter keys. Without it, they are in the plugin block |
| `entity_csvs` | `[]` | A list of paths of [files with names](#files-with-names) |

### Files with names

Each file of `entity_csvs` has a header line and then `label,name` lines.
The plugin reads the files when it starts.
They are [known names](media-providers.md#known-names).
When a file does not load, the plugin logs an error and continues.

## Legacy stage block

The legacy stage reads `intents.ovos-ocp-pipeline-plugin-legacy`.

| Key | Default | Effect |
|---|---|---|
| `legacy_cps` | `true` | `false` disables the legacy stage |

## Search timing

`OCPQuery` of ovos-bus-client reads these keys from the plugin block.
It also reads `max_timeout`, and adds 3 seconds for a `GENERIC` search.

| Key | Default | Effect |
|---|---|---|
| `min_timeout` | `5` | After this time, the next reply with results ends the search |
| `allow_extensions` | `true` | A skill can ask for more time |
| `early_stop_thresh` | `85` | A result with this confidence ends the search |
| `early_stop_grace_period` | `0.5` | Seconds to wait after that result |

## Media classifier

The plugin uses [ovos-media-classifier](https://github.com/OpenVoiceOS/ovos-media-classifier) to find the media type.
Without more settings, it uses the keyword backend, which needs no model.
When another backend does not load, the classifier uses the keyword backend.

| Key | Default | Effect |
|---|---|---|
| `media_classifier_plugin` | unset | Name of an `opm.media.classifier` plugin |
| `media_classifier_onnx_model` | unset | Path to an ONNX bundle. Needs the `onnx` extra of the classifier |
| `media_classifier_embedding_router` | unset | Path to an embedding router bundle. Needs the `onnx` extra of the classifier |
| `media_classifier_embedding_router_hybrid` | `true` | `false` runs the router without the keyword backend |
| `media_classifier_gazetteer` | `true` | Router only: adds the bundled list of common titles |
| `media_classifier_gazetteer_size` | unset | Router only: limit of titles for each media type |
| `media_classifier_entity_library` | unset | Router only: `{label: [titles]}` of your own library |
| `media_classifier_online_metadatarr` | `false` | Hybrid router only: asks an online metadata service last. Needs the `online` extra of the classifier |
| `media_classifier_online_timeout` | `4.0` | Time limit of that request, in seconds |
| `media_classifier_online_min_confidence` | `0.5` | Lowest confidence of an online answer |

The classifier also has an entity matching backend with its own keys.
Its repository documents them.

## Content filter

The medium and low stages apply the content filter of the classifier.
A blocked request does not match there.
These keys are in the plugin block, or in its `media_classifier` block:

| Key | Default | Effect |
|---|---|---|
| `allow_adult_content` | `false` | `true` removes `adult` from the blocked genres |
| `media_content_filter.enabled` | `true` | Turns the filter on or off |
| `media_content_filter.blocked_genres` | `["adult"]` | Blocked genres |
| `media_content_filter.blocked_media_types` | `[]` | Blocked `mediavocab` media types, for example `game` |

The MediaProvider search reads the blocked genres from the top level of `mycroft.conf`.
It gives them to each provider as `blocked_genres`.
The two settings are separate, so set both.
The plugin does not filter search results by genre.

## Top-level keys

| Key | Use |
|---|---|
| `lang`, `secondary_langs` | The languages of the command templates |
| `media_providers` | [Provider settings](media-providers.md), when the plugin block has no `media_providers` key |
| `media.supported_playback_types` | The playback types of the device, for providers |
| `media_content_filter.blocked_genres` | Blocked genres for providers, `["adult"]` by default |
| `allow_adult_content` or `media_content_filter.allow_adult_content` | Removes `adult` from the blocked genres for providers |
| `location.city.region.country.code` | The country code that providers get as `region`. The default `location` block has `state`, not `region`, so providers get no region: [issue 268](https://github.com/OpenVoiceOS/ovos-ocp-pipeline-plugin/issues/268) |

---

[← Prev](media-providers.md) · [Home](index.md) · [Next →](bus-messages.md)
