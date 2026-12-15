# STTlab documentation

[Русский](../ru/index.md) · [Project README](../../README.md)

STTlab is an embeddable Python speech-recognition component library, not a running assistant service. Batch recognition consumes a complete PCM segment; streaming recognition uses bounded, isolated runs. Applications own capture, conversion, input closure, scheduling and policy.

## Read by task

- **First integration:** [installation](installation.md), then [usage](usage.md).
- **Working code:** [examples](examples.md), including finite WAV and live PCM.
- **Exact contracts:** [API reference](api.md) for recognizers, transcripts, capabilities and lifecycle.
- **Change this repository:** [development](development.md).
- **Agent integration:** [English skill](../llm/lumivox-sttlab/SKILL.md) and its task-specific references.

## Current scope

GigaAM v4 provides streaming and full-context recognition through local ONNX Runtime graphs. Smart Turn v3.2 produces a local CPU acoustic score; optional LiveKit Agents multilingual text scoring is available only within that integration. These are components, not endpoint decisions or evaluated production presets. Silence rules, turn orchestration, CTC adapters and generic composition are not part of the library API.

There is no microphone capture, general audio decoder, transport, built-in demo UI or assistant orchestration. Applications own input segmentation, VAD and responses to model results. Calls block; concurrency guarantees for native inference are not provided.

See the [task tracker](../../.agent/tasks/README.md) for future work, not as a substitute for the current API. Model feasibility checks do not establish recognition quality, safe thresholds or runtime concurrency.
