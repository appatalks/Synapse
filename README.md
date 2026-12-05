# SYNAPSE

**Run larger local models. Get more from the hardware you already own.**

<p align="center">
  <a href="https://github.com/appatalks/Synapse/releases/download/v0.1.0rc2/blackhole-synapse.mp4">
    <img src="assets/blackhole-synapse.webp" width="960" alt="Looping black hole animation made with SYNAPSE">
  </a>
  <br>
  <em>A black hole made with Synapse using Qwen3.8-Flash-Next.</em>
</p>

SYNAPSE brings local chat, model controls, hardware monitoring and an
OpenAI-compatible API into one app. Optional experimental acceleration shares
Mixture-of-Experts (MoE) work between the GPU and CPU.

> **Release candidate:** Experimental acceleration is not broadly
> quality-qualified. Standard execution remains available; check important
> answers independently.

## Why use it?

On one test system, optional Linux/NVIDIA research backends improved
generation on larger-than-VRAM models without changing target weights or
skipping selected experts. These are experimental performance results, not
broad quality qualifications:

| Model | Matched control | Accelerated | Gain |
| --- | ---: | ---: | ---: |
| Qwen4-35B-A3B Q4_K_M (unqualified candidate) | 73.30 tok/s | **112.71 tok/s** | **53.8%** |
| Qwen4-35B-A3B BF16 GGUF (unqualified conversion) | **18.80 tok/s** | 15.27 tok/s | **-18.8%** |
| Qwen4-35B-A3B official FP8 | Exact-F32 compatibility tested; compact native FP8 unavailable | Not measured | Not established |
| GPT-OSS-120B MXFP4 | 25.69 tok/s | **39.46 tok/s** | **54%** |
| Qwen3.8-Flash-Next IQ3_S | 25.39 tok/s | **43.88 tok/s** | **73%** |
| GLM-4.5-Air 106B IQ4_XS | 12.67 tok/s | **17.28 tok/s** | **36%** |
| Qwen3.6-35B-A3B Q8_0 | 45.50 tok/s | **77.99 tok/s** | **71%** |

All measured rows use 512-token responses at 16K context on a Ryzen 9 9950X,
RTX 5070 Ti 16GB and approximately 123 GiB RAM. The four non-Qwen4 rows are
three-run medians. Controls differ: GPT and Qwen3.6 use
automatic placement, Qwen3.8 uses CPU experts, and GLM uses the fastest tested
non-hybrid control. GLM used a 6 GiB cache; its 8 GiB attempt did not fit.
These are not universal speed or quality guarantees: some strict reference
comparisons and an earlier answer check failed.

**Qwen4 qualification is incomplete.** The Q4 row uses reinstalled Synapse
0.3.0rc1 with a separately configured b12969 candidate: Standard automatic
placement versus a 10 GiB native expert cache, F16 KV, 8/16 generation/prompt
threads, no projector or MTP. Nine requests per arm covered three prompts
over alternating backend loads; all 30 short answer checks passed.
Small/large GPU caches matched full-vocabulary logits at 640 Qwen4 positions,
but cached-versus-uncached execution failed a strict numerical gate.
Follow-up controls identified partial coverage and prefill-path differences
in the earlier cross-family cache checks; additional matched controls now
pass. Subsequent precision-controlled research resolves CPU/CUDA text
comparisons under a different execution profile, described below; it does
not qualify the F16-KV timing row. Earlier differences do not establish which
output is more accurate; the gain is not a qualified production recommendation.
See the [installed-app methods and qualification results](https://github.com/appatalks/unified-memory-scheduler/blob/9d4f5c0a739e0620b0d9ac28ed42f693e61310fa/benchmarks/qwen4/installed-synapse-qualification.md).

The [tested Qwen4 bundle](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/06c1bf24df22f0045948928730f4ac8169a81f30)
requires a Qwen4-capable backend; the pinned b11669 backend cannot load it.
Separate installed-app projector runs identified solid red, green and blue
images at 16K, not broad vision qualification.

The BF16 row uses a research GGUF converted from the original checkpoint,
with BF16/F32 tensors only, Standard automatic placement versus a 6 GiB
native expert cache, and the same nine-request-per-arm protocol. The tested
cache was **slower**, so it is not recommended for BF16. Five answer smokes
per load passed. An earlier comparison against original Transformers logits
failed the strict numerical gate. Subsequent original-coefficient/F32
arithmetic controls pass, but use different settings from this timing row;
a complete canonical BF16 source-tensor audit and production runtime
qualification remain incomplete.

The official FP8 checkpoint uses 128-by-128 block scales that the tested
automatic-precision converter cannot preserve as compact native FP8.
An exact-decoding proof and tensor audits now support a **222 GB F32
compatibility conversion** with unchanged decoded coefficient values.
This is not compact native FP8 storage or the original runtime's dynamic
FP8 activation quantization. Requantizing it to Q8 is not a substitute.

**New text numerical results, not new speed claims:** Q4, canonical BF16,
and exact-decoded FP8 each pass 384 full-vocabulary positions across three
real prompts in default-off research precision controls. These use F32 KV,
Flash Attention off, and verified CPU/CUDA coefficient-preserving matrix
execution. Small/large cache and batched-prefill controls pass; CPU-only
large-prefill checks also pass. Thresholds remain maximum absolute logit
difference 0.01, relative L2 0.001, and identical top token. The final
default-off Q4 CUDA control preserves its earlier baseline bit-exactly.
Initial 16-position screens on Qwen3-Coder, many-expert Qwen3.8 and GPT-OSS
also pass; these are not broad quality or cross-family speed qualifications.
See the [precision results, methods and retained negative findings](https://github.com/appatalks/unified-memory-scheduler/blob/55675f3b794bf06c12bb0928f4a78a651c8e23ec/benchmarks/qwen4/family-readiness.md)
and [per-position evidence](https://github.com/appatalks/unified-memory-scheduler/blob/55675f3b794bf06c12bb0928f4a78a651c8e23ec/benchmarks/qwen4/precision-results.json).

The installer/backend update, precision-profile integration and installed-app
performance qualification are still required before claiming out-of-the-box
support for the whole family. A local fresh reinstall of Synapse 0.3.0rc1
with an explicitly configured candidate passed Q4 chat and restart/reload
smokes, but its F32 research profile was disabled. That is not a stock
installer or all-format qualification. MTP and Strata remain unqualified.

See the
[recommended settings by model](docs/benchmarks/recommended-settings.md),
[benchmark details](docs/benchmarks/README.md), [model guide](docs/benchmarks/model-guide.md),
[compatibility limits](docs/compatibility.md) and
[technical white paper](docs/whitepaper/synapse-whitepaper.pdf).

**Research only:** The [Amazon Ergo 1.1T MXFP4 study](https://github.com/appatalks/unified-memory-scheduler/blob/752b0a9519f39a582c1748a7edc768fe568457c1/docs/research/ergo-1t-mxfp4.md)
ran the official 626 GB checkpoint at **0.39 tok/s** mean decode on the same
hardware from NVMe, without further quantization. This used a standalone
llama.cpp research build; it is not a Synapse compatibility claim.

**Research only:** The [Qwen4 FP8 and Q4 screen](https://github.com/appatalks/unified-memory-scheduler/blob/7a794d4cbaf60d3b2fb2694c496979a1612d7abe/docs/research/qwen4-fp8-q4-screen.md)
records narrow text and image checks. Q4 MTP output diverged from target-only;
FP8 MTP was not tested. Neither result qualifies Synapse support or MTP.

## Install

### Let your agent set it up

Prefer guided setup? Paste this into your AI coding agent with terminal access:

```text
Set up SYNAPSE from https://github.com/appatalks/Synapse on this computer.
Read its README and installation guide, check my operating system and Python
version, look for an existing llama-server, and ask where my GGUF models are.
Explain the proposed setup and ask for my approval before installing software,
downloading models, changing existing settings or backends, modifying drivers,
or restarting services. Use the documented per-user installation for my
platform; do not use sudo by default. After approval, start the app, verify the
local endpoint and report any remaining steps. Do not download model weights
or replace an existing backend without approval.
```

### Install it yourself

On **Linux or macOS**, with Python 3.10+ and curl:

```bash
curl -fsSL https://raw.githubusercontent.com/appatalks/synapse/main/install.sh | bash -s -- --launch
```

The installer runs per-user and opens the app. A compatible llama-server and
your own GGUF model are required. Linux can optionally build experimental
NVIDIA acceleration; drivers, toolkits and models are not installed
automatically. It prefers a checksummed release and labels a source fallback as
a preview. You can [review the installer](install.sh) first or supply an existing
backend with `--llama-server /path/to/llama-server`.

**Windows:** use the [PowerShell installer](docs/installing.md#windows-managed-install)
for Desktop/Start Menu shortcuts and the `synapse` command. It detects an existing
llama.cpp backend or asks for its `llama-server.exe` location and remembers it.
When the backend is missing, it offers to download and configure a verified
official Windows build with your consent. Ollama is not a compatible replacement.
Python 3.10+ and your own GGUF model are required.
The [portable download](docs/installing.md#windows-portable-app) remains available.
See the [installation guide](docs/installing.md) for all platforms and options.

On all three platforms, setup can optionally install/configure the
[Pi coding agent](docs/installing.md#optional-pi-coding-agent) with your consent.
Existing Pi installations and credentials are preserved.

## Open it. Pick a model. Go.

1. In **Chat → Model Controls**, select an existing GGUF or explicitly download
   one from the model library. For split models, download all shards and select
   the first.
2. Load the model and chat. Use [Auto Tune](docs/application_notes.md#auto-tune)
   to check capacity and measure supported engines on your system.
3. Open **Monitor** for hardware and generation metrics, or **Connect an app**
   to use the local API. [See the monitor](assets/screenshot-testing.png).

[Strata](https://github.com/Niko1221/Strata) inspired this project; SYNAPSE is
independent and does not bundle Strata. Experiments and backend research live
in [unified-memory-scheduler](https://github.com/appatalks/unified-memory-scheduler).

---

**Network access:** loopback by default; remote LAN clients require a token, while connections from the host do not. Manage the token from Connect an App on the host. Uses unencrypted HTTP. [Details](docs/application_notes.md#network-access).

[Installation](docs/installing.md) · [Monitoring](docs/monitoring.md) ·
[Application notes](docs/application_notes.md) · [Development](docs/releasing.md) · [MIT license](LICENSE)
