# OCP pipeline plugin documentation

<!-- agent-hint
covers: the reading order of the documentation pages
source: ocp_pipeline/opm.py
generated: no
verify: python3 docs/check_examples.py
see: ../README.md
-->

The plugin turns a spoken or typed media request into playback in OpenVoiceOS.

```mermaid
flowchart TD
    U[Utterance] --> S{"high, medium or low stage matches?"}
    S -- no --> N[The next pipeline stage gets the utterance]
    S -- control --> C[Pause, resume, next, previous, stop, open, save, load]
    S -- play --> Q[Search]
    Q --> B[OCP search skills on the message bus]
    Q --> P[MediaProvider plugins in the same process]
    B --> M[Merge, filter and rank]
    P --> M
    M --> A[Start the best result]
```

The [README](../README.md) shows how to install the plugin.

| Page | What you get there |
|---|---|
| [What the plugin matches](matching.md) | The pipeline stages, the intents, "put" requests and match examples |
| [Languages](languages.md) | The languages with command templates and "put" requests |
| [Search and playback](search.md) | How the plugin finds, filters, ranks and plays a result |
| [Media providers](media-providers.md) | How to install and configure MediaProvider plugins |
| [Configuration](configuration.md) | Each `mycroft.conf` key, with the classifier and the content filter |
| [Bus messages](bus-messages.md) | The topics that the plugin reads and sends |
