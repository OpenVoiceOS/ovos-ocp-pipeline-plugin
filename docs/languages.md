# Languages

<!-- agent-hint
covers: the locale folders that hold command templates, dialogs and put vocabularies
source: ocp_pipeline/locale/
generated: no
verify: python3 docs/check_examples.py
see: matching.md
-->

This page tells you which languages the plugin has files for.

For each configured language, the plugin uses the closest locale folder.

| Language | Folder | High stage intents, of 9 | Dialogs, of 4 | "Put" requests |
|---|---|---|---|---|
| pt-PT | `pt-PT` | 9 | 4 | yes, with "put to play" |
| pt-BR | `pt-BR` | 9 | 4 | yes, with "put to play" |
| es-CO | `es-ES` | 9 | 4 | yes |
| fr-FR | `fr-FR` | 9 | 4 | yes |
| it-IT | `it-IT` | 9 | 4 | yes |
| de-DE | `de-DE` | 9 | 4 | no |
| nl-NL | `nl-NL` | 9 | 4 | no |
| da-DK | `da-DK` | 9 | 4 | no |
| kab | not supported | 0 | 0 | no |
| hi-IN | not supported | 0 | 0 | no |
| bn-IN | not supported | 0 | 0 | no |
| mwr | not supported | 0 | 0 | no |
| ca-ES | `ca-ES` | 9 | 4 | yes |
| en-US | `en-US` | 9 | 4 | no |
| es-ES | `es-ES` | 9 | 4 | yes |
| eu-ES | `eu-ES` | 7 | 3 | yes |
| gl-ES | `gl-ES` | 9 | 4 | yes |
| pl-PL | `pl-PL` | 7 | 0 | no |

- `eu-ES` and `pl-PL` have no `save_game` and `load_game` templates.
- `eu-ES` has no `no.media.skills` dialog.
- `pl-PL` has no vocabulary files and no dialog files.

The table is about this package. The medium and low stages use the keyword files of
[ovos-media-classifier](https://github.com/OpenVoiceOS/ovos-media-classifier),
which has its own set of languages.

---

[← Prev](matching.md) · [Home](index.md) · [Next →](search.md)
