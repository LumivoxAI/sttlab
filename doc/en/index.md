# STTlab documentation

[Русский](../ru/index.md) · [Project README](../../README.md)

STTlab is a Python library, not a running assistant service. Its reusable model
runtimes create bounded, isolated recognition runs. Turn observations and pure
rules can be used independently; experimental composition connects them explicitly.

## Read by task

- **First integration:** [installation](installation.md), then [usage](usage.md).
- **Working code:** [examples](examples.md), including finite WAV and live PCM.
- **Exact contracts:** [API reference](api.md) for recognizers, sources, score
  observations, rules and composed events.
- **Change this repository:** [development](development.md), including standalone
  and full-workspace dependency resolution.
- **Agent integration:** [English skill](../llm/lumivox-sttlab/SKILL.md); load only
  its task-specific references.

## Current scope

GigaAM multilingual offers two ONNX CTC variants for batch recognition;
GigaAM v4 provides ONNX Runtime streaming and full-context recognition. Smart Turn v3.2 produces a local CPU acoustic
score, not an endpoint decision; LiveKit multilingual text detection is available
only through optional Agents integration. Silence rules use accepted samples, never
elapsed time between calls. Two experimental recipes demonstrate silence endpoint requests and text-triggered
batch rescoring at caller-supplied EOF.

There is no production preset selected by quality evaluation, arbitrary graph
engine, microphone capture, general audio decoder, transport or built-in demo UI.
Applications own VAD labels, input closure, scheduling, downstream reactions and
long-recording segmentation. Optimistic publication/invalidation callbacks and
concurrent native inference contracts are not implemented here.

See the [task tracker](../../.agent/tasks/README.md) for future work, not as a
substitute for the current API. Model feasibility checks do not establish
recognition quality, safe thresholds or runtime concurrency.
