# Media providers

<!-- agent-hint
covers: how MediaProvider plugins are installed, loaded, named and disabled
source: pyproject.toml, ocp_pipeline/opm.py
generated: no
verify: python3 docs/check_examples.py
see: search.md, configuration.md
-->

A MediaProvider plugin is a catalog that the plugin searches in its own process.
This page tells you how to add providers and how to configure them.

## Install

The `providers` extra installs the packages of the [table below](#provider-names):

```bash
uv pip install --prerelease=allow "ovos-ocp-pipeline-plugin[providers]"
```

You can also install one package at a time.
The plugin loads each installed `opm.media.provider` entry point when it starts.
A provider that needs credentials or a server also loads, and gives no results until you configure it.

## Provider names

Use the name in the second column as the key in `media_providers`.
Each provider package sets its own name.

| Package in the `providers` extra | Name in `media_providers` |
|---|---|
| `ovos-media-provider-bandcamp` | `bandcamp` |
| `ovos-media-provider-local` | `local` |
| `ovos-media-provider-mass` | `music_assistant` |
| `ovos-media-provider-news` | `news` |
| `ovos-media-provider-pyradios` | `pyradios` |
| `ovos-media-provider-somafm` | `somafm` |
| `ovos-media-provider-soundcloud` | `soundcloud` |
| `ovos-media-provider-spotify` | `spotify` |
| `ovos-media-provider-tunein` | `tunein` |
| `ovos-media-provider-youtube` | `youtube` |
| `ovos-media-provider-youtube-music` | `youtube_music` |

The `mass` package has a Python version marker in `pyproject.toml`.

Other providers are separate packages.
Two examples are `ovos-media-provider-radio-spain` (name `radio_spain`) and `ovos-media-provider-radio-tuga` (name `radio_tuga`).

## Configure

Put the settings under `media_providers` in the plugin block.
Set `enabled` to `false` to skip one provider.

```json
{
  "intents": {
    "ovos-ocp-pipeline-plugin": {
      "media_providers": {
        "local": {"paths": ["/home/ovos/Music"]},
        "spotify": {"enabled": false}
      }
    }
  }
}
```

A top-level `media_providers` block counts only when the plugin block has no `media_providers` key.

## Turn the provider window off

This block loads no provider, so only the skill window runs:

```json
{
  "intents": {
    "ovos-ocp-pipeline-plugin": {
      "media_providers": {"enabled": false}
    }
  }
}
```

When the plugin block has no `media_providers` key, `"enabled": false` in the top-level `media_providers` block does the same.

---

[← Prev](search.md) · [Home](index.md) · [Next →](configuration.md)
