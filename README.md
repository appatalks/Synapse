# SYNAPSE

**Run larger local models. Get more from the hardware you already own.**

<p align="center">
  <a href="https://github.com/appatalks/Synapse/releases/download/v0.1.0rc2/blackhole-synapse.mp4">
    <img src="assets/blackhole-synapse.webp" width="960" alt="Looping black hole animation made with SYNAPSE">
  </a>
  <br>
  <em>A black hole made with Synapse using Qwen3.8-Flash-Next.</em>
</p>

Local chat, model controls, hardware monitoring, and an OpenAI-compatible API
in one app. Optional Linux/NVIDIA acceleration helps some models larger than
GPU memory run faster.

> **Experimental release candidate:** Synapse continues to be maintained as an
> experimental engine. Acceleration is not broadly quality-qualified.
> Standard execution remains available; check important answers independently.

## Benchmark transparency

[Strata](https://github.com/Niko1221/Strata) inspired Synapse and still leads
in the reported 1K Qwen comparison: **57.26 tok/s**, versus **31.32 tok/s**
for Synapse's native path and **39.69 tok/s** with a refined native cache.
This is not a universal speed claim or a fully repeated matched benchmark:
native trials were reused after a transport-only fix.
[Comparison and limitations](https://github.com/appatalks/unified-memory-scheduler/blob/6127fa39a3b1bce3cdfbcd14003c619bd5a6adf8/benchmarks/README.md#matched-architecture-and-accepted-output-study).

Synapse's acceleration results vary by model, and some accuracy checks failed.
They do not establish speed parity with Strata or broad quality qualification.
[Results and methods](docs/benchmarks/README.md) ·
[Qwen4 qualification and limitations](https://github.com/appatalks/unified-memory-scheduler/blob/55675f3b794bf06c12bb0928f4a78a651c8e23ec/benchmarks/qwen4/family-readiness.md)

## Install

You need **Python 3.10+** and a **GGUF model**. Setup can download a compatible
**llama-server** with your consent; no compiler is needed.
Ollama cannot replace llama-server.

**Linux or macOS** (requires curl):

```bash
curl -fsSL https://raw.githubusercontent.com/appatalks/synapse/main/install.sh | bash -s -- --launch
```

**Windows:** use the [PowerShell installer](docs/installing.md#windows-managed-install).

The installer runs per-user, prefers a verified release, and labels source
fallbacks as previews. It preserves existing backends and does not automatically
install models, drivers or toolkits. [Review the script](install.sh) or see
[all installation options](docs/installing.md), including backend upgrades,
[Qwen4 setup](docs/installing.md#qwen4), optional acceleration and the Pi coding agent.

<details>
<summary>Prefer setup by your AI coding agent?</summary>

Paste this into an agent with terminal access:

```text
Set up SYNAPSE from https://github.com/appatalks/Synapse.
Follow its installation guide for my platform. Check Python and llama-server,
and ask where my GGUF models are. Explain the setup and get my approval before
installing software, downloading models, changing settings or backends,
modifying drivers, or restarting services. Do not use sudo by default.
After approval, verify the local app and report any remaining steps.
```

</details>

## Get started

1. In **Chat → Model Controls**, select an existing GGUF or explicitly download
   one from the model library. For split models, download all shards and select
   the first.
2. Keep **Engine: Automatic**, load the model and chat.
   [Auto Tune](docs/application_notes.md#auto-tune) measures supported engines
   and remembers its selected configuration for your setup.
3. Open **Monitor** for hardware and generation metrics, or **Connect an app**
   to use the local API. [See the monitor](assets/screenshot-testing.png).

The **1M context override** is experimental, uses host RAM for attention cache,
and can take hours. [Usage and limits](docs/application_notes.md).

**Network access:** local-only by default. Remote LAN clients require a token;
connections use unencrypted HTTP. [Details](docs/application_notes.md#network-access).

## Learn more

[Model guide](docs/benchmarks/model-guide.md) ·
[Recommended settings](docs/benchmarks/recommended-settings.md) ·
[Compatibility](docs/compatibility.md) ·
[Technical white paper](docs/whitepaper/synapse-whitepaper.pdf)

Synapse is independent and does not bundle Strata. Backend research lives in
[unified-memory-scheduler](https://github.com/appatalks/unified-memory-scheduler);
experiments there are not production compatibility claims.

[Installation](docs/installing.md) · [Monitoring](docs/monitoring.md) ·
[Application notes](docs/application_notes.md) · [Development](docs/releasing.md) · [MIT license](LICENSE)
