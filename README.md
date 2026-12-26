# OCP pipeline plugin

<!-- agent-hint
covers: what the plugin does, install, mycroft.conf block, match examples, page table
source: pyproject.toml, ocp_pipeline/opm.py, test/
generated: no
verify: python3 docs/check_examples.py
see: docs/index.md
-->

This [OpenVoiceOS](https://github.com/OpenVoiceOS) intent pipeline plugin handles media requests such as "play ...", "pause the music" and "next song".
It asks media providers and OCP search skills for results, chooses the best one and starts playback.
OCP is short for OVOS Common Play.

## Install

```bash
uv pip install --prerelease=allow ovos-ocp-pipeline-plugin
```

Allow prereleases, because the media providers and the media classifier are not in the stable release.
Install into the environment that runs ovos-core, and then restart ovos-core.
The `plugins` extra of ovos-core includes this package.

[MediaProvider plugins](docs/media-providers.md) are the catalogs of the search.
The `providers` extra installs a set of providers:

```bash
uv pip install --prerelease=allow "ovos-ocp-pipeline-plugin[providers]"
```

## Configuration

The default pipeline of ovos-config holds the stages `ovos-ocp-pipeline-plugin-high` and `ovos-ocp-pipeline-plugin-medium`.
The plugin also gives `ovos-ocp-pipeline-plugin-low` and `ovos-ocp-pipeline-plugin-legacy`.
Settings go under the plugin ID:

```json
{
  "intents": {
    "ovos-ocp-pipeline-plugin": {
      "min_score": 40,
      "media_providers": {
        "local": {"paths": ["/home/ovos/Music"]},
        "spotify": {"enabled": false}
      }
    }
  }
}
```

| Key | Default | Effect |
|---|---|---|
| `min_score` | `50` | Lowest confidence of a result. The default block of ovos-config sets `40` |
| `filter_SEI` | `true` | Removes results that need a missing stream extractor or backend |
| `legacy` | unset | `true` uses the classic audio service |
| `media_providers` | unset | Settings of each provider |

The [configuration page](docs/configuration.md) lists all keys.

## Example

The test suite asserts that each request matches, and asserts each search text.

| Language | You say | Stage | Result |
|---|---|---|---|
| en-US | play some jazz | high | `ocp:play` |
| it-IT | raccontami la favola di cenerentola | high | `ocp:play`, search text "cenerentola" |
| pt-PT | põe um filme | medium | `ocp:play`, search text "um filme" |

## Documentation

| Page | What you get there |
|---|---|
| [What the plugin matches](docs/matching.md) | Stages, intents, "put" requests and match examples |
| [Languages](docs/languages.md) | The languages with templates and "put" requests |
| [Search and playback](docs/search.md) | How the plugin finds, ranks and plays a result |
| [Media providers](docs/media-providers.md) | Install, configure and disable providers |
| [Configuration](docs/configuration.md) | Keys, media classifier and content filter |
| [Bus messages](docs/bus-messages.md) | Topics that the plugin reads and sends |
| [OVOS technical manual](https://openvoiceos.github.io/beta-technical-manual/ocp-pipeline/) | The plugin in the OVOS system |

## Related projects

- [ovos-plugin-manager](https://github.com/OpenVoiceOS/ovos-plugin-manager) defines the pipeline base classes and the `opm.pipeline` entry point group.
- [ovos-workshop](https://github.com/OpenVoiceOS/ovos-workshop) gives the application base class of the plugin.
- [ovos-bus-client](https://github.com/OpenVoiceOS/ovos-bus-client) gives the OCP bus API.

## License

Apache-2.0
