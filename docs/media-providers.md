# Media providers

<!-- agent-hint
covers: how MediaProvider plugins are installed, loaded, named and disabled, and the known names
source: pyproject.toml, ocp_pipeline/opm.py, ocp_pipeline/names.py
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

## Known names

A known name shows that a request is for media.
"Pon cadena ser" asks for a station, and "pon la mesa" asks to set the table.
The plugin gets the names from three sources:

- A provider with a fixed catalog gives them in `catalog_names()`.
- A skill sends them on [`ovos.common_play.register_keyword`](bus-messages.md).
- A file in [`entity_csvs`](configuration.md#files-with-names) holds them.

```python
class Stations(MediaProvider):
    def catalog_names(self):
        for station in self.stations:
            yield "radio_station", station["name"]
```

The plugin reads the names of the providers one time, on a thread of its own, after it starts.
It writes all names to a temporary SQLite file and looks up the words of each request there, so the length of the list does not change the memory that it uses.
Capital letters, accents and the marks between words make no difference: "jay z" finds "Jay-Z".
An apostrophe also separates words, so "dont stop" does not find "Don't Stop".

SQLite selects the folder of the file: `SQLITE_TMPDIR`, then `TMPDIR`, then `/var/tmp`.
Set `SQLITE_TMPDIR` to a folder on a disk when the selected folder is in memory.
The file is deleted when the plugin stops.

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
