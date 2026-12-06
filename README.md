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
in one app. Optional Linux/NVIDIA acceleration helps some larger-than-VRAM
models run faster.

> **Release candidate:** Experimental acceleration is not broadly
> quality-qualified. Standard execution remains available; check important
> answers independently.

## Why use it?

Experimental results on one Ryzen 9 9950X / RTX 5070 Ti 16GB system with
approximately 123 GiB RAM, using 512-token responses at 16K context.
These are not universal speed or quality guarantees.

| Model | Matched control | Accelerated | Gain |
| --- | ---: | ---: | ---: |
| Qwen4-35B-A3B Q4_K_M (unqualified candidate) | 73.30 tok/s | **112.71 tok/s** | **53.8%** |
| Qwen4-35B-A3B BF16 GGUF (unqualified conversion) | **18.80 tok/s** | 15.27 tok/s | **-18.8%** |
| Qwen4-35B-A3B official FP8 | See compatibility note below | Not measured | Not established |
| GPT-OSS-120B MXFP4 | 25.69 tok/s | **39.46 tok/s** | **54%** |
| Qwen3.8-Flash-Next IQ3_S | 25.39 tok/s | **43.88 tok/s** | **73%** |
| GLM-4.5-Air 106B IQ4_XS | 12.67 tok/s | **17.28 tok/s** | **36%** |
| Qwen3.6-35B-A3B Q8_0 | 45.50 tok/s | **77.99 tok/s** | **71%** |

Controls differ by model. Qwen4 timings are nine-request medians per arm;
other measured rows are three-run medians. Some earlier accuracy checks
failed, so the gains are not qualified production recommendations.
[Settings and benchmark methods](docs/benchmarks/README.md).

**Benchmark transparency:** In a bounded 1K Qwen comparison, Strata measured
57.26 tok/s versus 31.32 tok/s for Synapse's native path; a refined 9 GiB
native-cache run measured 39.69 tok/s. This is a workload-specific result, not
a universal speed claim or a fully repeated matched cohort: the native trials
were reused after a transport-only fix. Strata leads in this reported
comparison. Synapse continues to be maintained as an experimental engine; its
results above do not establish speed parity with Strata or broad quality
qualification. [See the comparison and limitations](https://github.com/appatalks/unified-memory-scheduler/blob/6127fa39a3b1bce3cdfbcd14003c619bd5a6adf8/benchmarks/README.md#matched-architecture-and-accepted-output-study).

### Qwen4 compatibility

- **Q4 text setup:** the installer now offers a verified Qwen4-capable
  b12969 backend. Existing backends are preserved; upgrade an older one using
  the [installation guide](docs/installing.md#qwen4). Model downloads require consent.
- **Q4 and full BF16:** text research is progressing, but production
  qualification is incomplete. The tested BF16 cache was slower, not faster.
- **Official FP8:** the tested exact-F32 compatibility conversion needs
  **222 GB storage**. It is not compact native FP8 or the original dynamic
  FP8 activation execution.
- All three formats passed 384-position text checks in a separate research
  precision profile. Those checks do **not** qualify the timing gains above.
  Vision, MTP and Strata remain unqualified.

[Latest qualification results](https://github.com/appatalks/unified-memory-scheduler/blob/55675f3b794bf06c12bb0928f4a78a651c8e23ec/benchmarks/qwen4/family-readiness.md)
· [Installed-app benchmark methods](https://github.com/appatalks/unified-memory-scheduler/blob/9d4f5c0a739e0620b0d9ac28ed42f693e61310fa/benchmarks/qwen4/installed-synapse-qualification.md)

## Install

You need **Python 3.10+** and a **GGUF model**. Setup can download a compatible
**llama-server** with your consent; no compiler is needed.
Ollama is not a replacement for llama-server.

On **Linux or macOS**, with Python 3.10+ and curl:

```bash
curl -fsSL https://raw.githubusercontent.com/appatalks/synapse/main/install.sh | bash -s -- --launch
```

The installer runs per-user, prefers a verified release, and labels source
fallbacks as previews. It does not automatically install models, drivers or
toolkits. [Review it first](install.sh), or supply your backend with
`--llama-server /path/to/llama-server`.
If an older backend is already installed, use `--standard-backend auto` on
Linux/macOS or the Windows backend-switch option to install a new one.

**Windows:** use the [PowerShell installer](docs/installing.md#windows-managed-install).
It creates shortcuts and offers a verified backend download with your consent.

[All installation options](docs/installing.md), including optional Linux/NVIDIA
acceleration and the Pi coding agent.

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

## Open it. Pick a model. Go.

1. In **Chat → Model Controls**, select an existing GGUF or explicitly download
   one from the model library. For split models, download all shards and select
   the first.
2. Load the model and chat. Use [Auto Tune](docs/application_notes.md#auto-tune)
   to check capacity and measure supported engines on your system.
   Context presets include Custom and a **1M experimental override**;
   1M is unqualified, uses host RAM for attention cache, and can take hours.
3. Open **Monitor** for hardware and generation metrics, or **Connect an app**
   to use the local API. [See the monitor](assets/screenshot-testing.png).

**Network access:** local-only by default. Remote LAN clients require a token;
connections use unencrypted HTTP. [Details](docs/application_notes.md#network-access).

## Learn more

[Model guide](docs/benchmarks/model-guide.md) ·
[Recommended settings](docs/benchmarks/recommended-settings.md) ·
[Compatibility](docs/compatibility.md) ·
[Technical white paper](docs/whitepaper/synapse-whitepaper.pdf)

[Strata](https://github.com/Niko1221/Strata) inspired SYNAPSE; it is independent
and does not bundle Strata. Backend experiments, including the
[Ergo 1.1T study](https://github.com/appatalks/unified-memory-scheduler/blob/752b0a9519f39a582c1748a7edc768fe568457c1/docs/research/ergo-1t-mxfp4.md),
live in [unified-memory-scheduler](https://github.com/appatalks/unified-memory-scheduler)
and are not production compatibility claims.

[Installation](docs/installing.md) · [Monitoring](docs/monitoring.md) ·
[Application notes](docs/application_notes.md) · [Development](docs/releasing.md) · [MIT license](LICENSE)
