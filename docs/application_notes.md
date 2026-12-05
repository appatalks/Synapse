# Application notes

[Back to SYNAPSE](../README.md).

## Runtime requirements and local data

No account, hosted inference or model uploads. Chats stay in the page.
The app needs only Python and a browser; models and an appropriate
[llama.cpp backend](https://github.com/ggml-org/llama.cpp) are separate.
The reference backend revision is b11669.
[Platform and sensor limits](monitoring.md).

## Model library

Open **Model Controls → Model library** to browse curated GGUFs, their
download sizes, licenses, and test limitations. Catalog entries are not
necessarily tested or qualified by SYNAPSE. Select a local file or explicitly
confirm a download to the chosen directory. Downloads use revision-pinned
HTTPS URLs and verify every file's size and SHA-256 before publishing the
complete model, including all shards of split models. Cancelled or failed
partial downloads are removed; existing files are never overwritten. A file
found by name and size is identified as local, but is not automatically
re-hashed.

The library also scans the chosen library folder, configured local search
roots, and the last-used model for GGUF files without reading model weights.
Split files appear once under their first shard; missing shards are reported.
The scan is bounded and does not upload, move or modify models. A discovered
file is not automatically validated for quality or compatibility. Clover's
architecture is listed with a warning because the default installed backend
does not support it. If a separate matching provider is registered, the
library identifies that binding; integrity and runtime checks still occur
before the model can load.

Speed percentages are historical measurements for the exact file and
specified hardware/context, not guaranteed predictions or quality
rankings. Where no comparable acceleration measurement exists, the
library says so. Auto Tune measures supported paths on your machine.
Model downloads require substantial disk space and may have separate
license terms; no model is downloaded without confirmation.

## Vision projectors

Select the matching projector GGUF in Model Controls or pass `mmproj` to
`POST /api/v1/model/load`. A curated bundle downloaded and verified by SYNAPSE
selects its companion when chosen from the library. A receipt detects file
identity, size or modification-time changes; local files found by size are not
re-hashed or automatically paired.
The backend must confirm that it loaded the projector, or loading fails
instead of silently continuing text-only. Image inputs can be sent through
the OpenAI-compatible API; the built-in chat does not attach images.

Vision currently uses Standard execution without expert caches or speculative
decoding. Auto Tune tests Standard with the selected projector and keeps its
measurements separate from text-only measurements. Projector activation does
not establish model or image-answer quality.

Auto Tune now includes every split-model shard in its identity. Previously
saved choices for split models must be measured again.

## Hybrid eligibility pre-check

In **Chat → Model Controls**, select a local GGUF in the browser or enter its
path and choose **Check hybrid eligibility**. Selecting a file or finishing a
path edit also runs the check. It reads bounded GGUF metadata and the installed
profile policy without mapping weights, starting a backend, allocating a GPU
cache, or unloading the active model. Select the first shard of a split GGUF.

The result separates two questions:

- **Hybrid candidate:** the file has a complete routed-MoE descriptor accepted
  by the installed plan policy. Generic version-2 profiles use dimensions, not
  a model-name allowlist; an unfamiliar architecture can still be a candidate.
  A candidate is **not** a tested or quality-qualified configuration.
- **Automatic defaults:** what Automatic would select now. It may prefer native
  fitting for a small single-file MoE even when Require hybrid is a candidate.
  The cache-budget heuristic does not establish actual VRAM fit or speed.

When there is no candidate, the result explains whether the installation lacks
a hybrid profile, the descriptor is missing/incomplete, or the model does not
match a bound training plan and generic causal dispatch is disabled. Missing
expert metadata does not prove a model is dense.

Kernel/operation support, tensor layouts, precision requirements, all split
shards, available RAM/VRAM, runtime activation and layer coverage remain
**unverified until loading**. An unsupported operation can still reject a
candidate; the Mistral study is one example. If a selected hybrid load fails,
the error is reported rather than silently retrying as standard execution.
No pre-check establishes a speedup or equivalent answer quality.

The read-only API is `POST /api/v1/model/precheck` with
`{"model": "/absolute/path/to/model.gguf"}`. It returns `hybrid_candidate`,
the detected `architecture`/`layout`, separate `automatic` and `required_hybrid`
decisions with `reason_code`, default context/cache/plan/transfer information,
and explicit `scope`/`limitations`. It evaluates profile defaults, not manual
run settings. Invalid or unreadable GGUF metadata returns an error, not a
standard-mode success result. Changing the path invalidates the displayed
result; checks run again at load time.

## Auto Tune

**Allow experimental Hybrid acceleration** is the main engine control in
Model Controls. Checked keeps **Automatic**: it permits GPU + CPU expert
sharing when compatible and reuses a matching Auto Tune winner, rather than
assuming Hybrid is always faster. Unchecked selects **Standard only** for
loading and Auto Tune. Advanced performance retains explicit engine overrides
for troubleshooting. The explanation identifies the currently running engine
and actual context independently of the checkbox; checked can still mean
Standard is active.

Automatic manages context and run settings from the installation policy or
matching measured choice; manually displayed values are not submitted.
Switching from Standard to Automatic can therefore change context, as the
control's explanation warns. Standard-only makes context and run settings
editable. Toggling back restores your in-page manual values for the same
model. Changing engine turns speculative decoding off; reselect a compatible
draft before loading if needed. No engine toggle unloads or reloads a model.

**Context tokens** offers presets from 4K through 256K, an explicit
**1M (experimental)** override, plus **Custom...** for an exact value within
512-1,048,576 tokens. Saved
non-preset values remain visible as Custom. Choosing a preset counts as an
explicit context edit, just like typing a custom value; engine policy and
model/backend capacity checks still apply. Unload the model before changing
context. Presets do not guarantee that a context fits or is quality-qualified.
Contexts above 256K require Standard official llama.cpp execution, F16
attention cache, no speculative decoding, and a GGUF advertising at least
the requested context. The backend must declare `--no-kv-offload`; Synapse
uses host RAM for the attention cache and verifies CPU allocation, precision
and the exact requested slot context before becoming ready. GPU-cache or
shorter-context fallback is rejected. These restrictions also apply to custom
values above 256K. Hybrid/provider paths retain their existing limits.

**1M is not fully quality-qualified.** On the local RTX 5070 Ti 16GB,
GPU-only F16 attention cache required 20 GiB and failed to fit. A host-RAM
cache loaded the full context and passed short text/vision checks, but a
full-window retrieval trial processed only about 40% of its first prompt
after roughly 160 minutes and was stopped before producing an answer.
Full-window prompts may take hours and need substantial RAM. This option
does not reproduce the research F32 precision profile or qualify earlier
speed gains. Auto Tune remains capped at 256K and does not select 1M by default.

**Auto Tune** in Model Controls measures near-capacity input on your system and
applies a passing configuration, then offers copyable VS Code/OpenAI-client limits.
Balanced daily use tests up to 32K; Maximum Context can test up to the model limit
or 256K and take an hour or more. Hybrid trials require an installed compatible
profile and the Hybrid checkbox to be enabled. Tuning temporarily owns the model; cancellation restores the previous
configuration when possible. It tests input capacity, short anchor-retrieval
replies and fixed-length generation speed for every engine the installation
supports for the model. Balanced picks the faster generator and Maximum Context
the faster long-prompt run; Automatic then reuses that choice on this machine
([automatic engine choice](installing.md#automatic-engine-choice)). It is not a
general answer-quality check or an exhaustive speed search. With Hybrid off,
only Standard is tested and applied; that restricted run does not replace an
existing Automatic engine winner or turn Hybrid back on.

On a declared-capable native llama.cpp backend, Linux/NVIDIA MoE tuning
with F16 KV also compares native GPU expert-cache budgets. These are
Standard-backend trials, not experimental CPU-expert sharing or drafting.
Only configurations that pass the input/answer/generation checks can win,
and the same 5% selection margin applies. GPU cache allocation and KV
precision must appear in backend output; an ignored/disabled cache is
an error, not an uncached fallback. A cache budget that leaves expert
layers uncached is also rejected instead of being reported as fully active.
Allocation failures try a smaller
budget; missing activation stops cache trials. CPU-only, non-qualified
platforms, dense models and unsupported backends keep ordinary trials.
Cache budgets, context and thread counts remain internal measured settings,
not new engine switches.

Native cache budgets now scale with detected NVIDIA VRAM rather than
stopping at 12 GiB. The backend must still pass actual allocation,
precision and input checks. Auto Tune can test two intermediate budgets
between observed fitting/OOM sizes, preserving the 5% selection margin.
Completed native cache trials retain the backend's cumulative hit/miss
and upload counters; these are load-level diagnostics, not pure per-token
decode counters or a reason to choose a slower configuration.

Synapse detects llama.cpp support for `--moe-cache-cpu-share` separately
from native cache support. This is diagnostic only: Synapse does not set
the flag or compare miss placement policies in Auto Tune. Teardown
statistics include `cpu_misses` only when the backend reports it. Zero
means no misses ran on the CPU in that bucket; cache activation still
requires the GPU allocation and KV precision markers, not counters.

When a qualified optional Strata component/profile is installed, Auto
Tune also compares that model-bound provider without another user switch.
It must confirm full routing, the bound cache, F16 and MTP before ready.
Its controller/library/Python dependency identity is recorded separately;
its winner side-store leaves legacy native choices readable by older
apps. Balanced can recommend a faster supported context; Maximum keeps
the selected capacity. Installer/backend upgrades and registration still
require consent, and the native backend remains available.

A separately registered causal provider is available only for its exact
qualified model, build, machine and driver. Automatic uses it when the
identified native backend cannot load that model; Auto Tune can measure
and remember it. Loading verifies the model and component hashes, actual
context, F16 cache, GPU placement, execution and library bindings. An
unsupported or unverified configuration fails rather than falling back.

A shared local context preference can be registered in
`~/.config/synapse/context-policy.json` (or the platform/XDG configuration
directory) as `{"schema_version":1,"default_context":131072}`. It applies
to new model loads and Auto Tune, not just the last model's saved settings.
Automatic measures that exact capacity rather than reusing a shorter
winner; models with a smaller advertised limit use that limit with an
explanation. Manual explicit context overrides remain available. Without
the preference, existing defaults and saved controls are unchanged.

The capacity probe requests low reasoning effort on native llama.cpp as
well as disabling thinking where supported, so models that do not
understand `/no_think` can return the bounded JSON answer. This does not
change reasoning preferences for normal chats. Backend identity also
includes matching native shared libraries; changing those invalidates
older measured choices without rewriting saved files.

Maximum Context prioritizes verified capacity and long-prompt request time,
not fastest generation. Its saved winner may use a much larger context and
decode more slowly than a previous manual run. The checkbox does not establish
a matched engine benchmark or preserve a previous manual context.

[Tuning scope, saved results and client settings](installing.md#auto-tune) ·
[Optional Q8 attention cache](installing.md#optional-q8-attention-cache).

## Experimental speculative decoding

Start SYNAPSE with `--experimental-speculation` to enable the explicit
**Speculative decoding** selector under **Model Controls -> Advanced performance**.
It stays Off unless you select a method and a matching local draft GGUF.

- **DFlash:** Standard execution only, with a compatible target-trained DFlash
  draft. Existing API requests supplying `draft_model` without `draft_type`
  retain DFlash behavior.
- **Native MTP:** the official llama.cpp adapter supports Standard, Automatic,
  and experimental Hybrid execution with a matching native nextn draft. Strata's
  `qwen4exp-mtp` files and runtime directories are not native MTP drafts.
  Architecture, embedding dimensions, declared vocabulary sizes, and nextn
  metadata are checked before launch; the backend must validate the remaining
  tensor/tokenizer compatibility.

The API uses `draft_type: "none" | "dflash" | "mtp"`, `draft_model`, and
`draft_tokens`. MTP defaults to at most four proposals per verification.
Hybrid MTP allows at most 31 proposals plus one target token, explicitly opts
into the native hybrid-MTP path, and keeps the expert bank in the target context
rather than the draft context. Every target slot must report active speculation
before Ready; a backend that falls back to target-only execution fails verification.

Drafts require additional VRAM. A target-only expert bank that fits may fail once
a draft is added; reduce an unbound causal bank explicitly in Require hybrid
mode rather than expecting an automatic fallback. Installed profiles and default
execution settings are not rewritten. Auto Tune preserves the selected method
when restoring a previous model, but its capacity trials do not benchmark drafting.

MTP drafts may come from the stock model even when the target is modified.
Acceptance, fit and speed must be measured against that exact target. Activation
checks and accepted-token timings do not establish native-reference equivalence,
general answer quality, or refusal behavior. Hybrid MTP remains experimental.

Successful activation is not a speed recommendation. The local SC117 IQ3_S
screen on the RTX 5070 Ti 16GB, at 16K context with four draft proposals, was
slower with MTP in both Standard and Hybrid execution. Keep drafting Off unless
benchmarks of your exact target, settings and hardware demonstrate a benefit.

## Updates without reinstalling

To stop the app and its owned model backend cleanly, run `synapse --stop`
(`python SYNAPSE.pyz --stop` for the standalone app). Add `--port PORT` if
it is not listening on 8080. Active chat/tuning work is cancelled; saved
settings are retained. The command reports an error if no supported app is
listening or shutdown does not complete. Avoid force-killing the app, which
can leave its backend running.


Click the **version in the sidebar**. It lights up when a newer compatible
public release is found. Managed installs can download a verified update and
restart after your confirmation. Models, backends and local profiles are not
replaced. Source/pip installs get release information, not overwritten files.

Update checks contact GitHub for release metadata only, never prompts or
hardware data. Use `--no-update-check` to disable automatic checks.
Checksums verify the downloaded artifact's integrity; they are not a separate
publisher signature. [Installation and update details](installing.md).

## Benchmark interpretation and experimental compatibility

The [README performance table](../README.md#why-use-it) contains matched
three-run, 512-token technical-screen medians at 16K context, not universal
speed or quality guarantees. The monitoring screenshot illustrates the UI,
not a separate benchmark result.

Later GPT tuning reached a separate 50.06 tok/s technical median, but that is
**not** the matched comparison in the README or a sustained cross-workload
60 tok/s result.

Not every MoE is hybrid-compatible: the
[Mistral Small 4 study](benchmarks/mistral/mistral4-compatibility.md) records its FP32
operation requirement and unpromoted prototype. Its
[isolated native integration and research timings](benchmarks/mistral/mistral4-native-experimental.md)
are experimental only: strict native equivalence still fails, so it is not
included in the README's headline performance table.

[Detailed compatibility status and evidence](compatibility.md).

## Engine lineage

The engine builds on llama.cpp's upstream expert-cache machinery, including
[ggml-org/llama.cpp#29887](https://github.com/ggml-org/llama.cpp/pull/29887),
already included in our pinned backend. That cache uploads misses for GPU
execution; SYNAPSE's experimental hybrid dispatcher extends the tensor/slot
machinery with CPU cold-expert execution and guarded causal admissions.
The PR's published speedups are not an additional multiplier on SYNAPSE's results.
[Local upstream-cache investigation and the pinned-host-loading result](benchmarks/gpt-oss/upstream-pr29887.md).

The experiments, native patches, benchmark methodology and full history live in
[unified-memory-scheduler](https://github.com/appatalks/unified-memory-scheduler).

## Network access

SYNAPSE binds to `127.0.0.1` by default. To serve the full UI and API on a
trusted IPv4 LAN, start it with `--host 0.0.0.0`, or bind to one specific LAN
address, for example `--host 192.168.1.20`. The app prints a random access token
that remains valid until shutdown. Use that token as the password for the
browser's Basic Authentication prompt (username `synapse`), or as a Bearer
token for API requests. All routes, including model controls and monitoring,
require authentication for remote clients on a non-loopback bind. Connections
from this computer do not require a token. Open **Connect an app** on the host
to reveal, copy or rotate the remote token; rotating it immediately invalidates
the previous token. The generated Python example includes the Bearer token when
network access is enabled. Token management is restricted to the host computer.
This local exemption is based on the TCP peer address; do not put a reverse
proxy in front of the listener or rewrite requests to appear local.

This listener uses plain HTTP, so the token and requests are not encrypted on
the network. Use it only on a trusted LAN; use a VPN for access from other
networks. SYNAPSE does not provide TLS or forwarded-host proxy support. Do not
port-forward the listener or expose it directly to the public internet. Remote
browsers should connect using this machine's LAN IPv4 address and the printed
port; host and origin checks reject mismatched destinations.

No universal speedup, fit guarantee or quality qualification is implied.

[Installation](installing.md) · [Monitoring](monitoring.md) ·
[Development](releasing.md) · [MIT license](../LICENSE).
