# Project Qwen4-200: Engineering Checkpoint

2026-12-05. **Not production-qualified.** No engine installation or performance
default was changed. The full initiative is ongoing; this records its first
implemented and measured iteration.

## Local Application Update

The production environment-isolation guard is packaged in the local
`0.3.1rc1` preview and the managed application has been reinstalled from its
tested archive. Installed archive identity, backend arguments and saved
configuration hashes were checked after installation. No backend, experimental
kernel, model profile or performance default was changed.

For this application update, all 175 lifecycle tests pass, along with 14 Auto
Tune tests, 7 telemetry tests, 45 update/installer tests (4 platform skips),
69 browser tests and 2 archive tests. The earlier interrupted lifecycle run
below remains a historical checkpoint, not the result of this update.
The CUDA prototype is still standalone research and is not included in the app.

Canonical research report and machine-readable evidence live in UMS:

- [Research report](https://github.com/appatalks/unified-memory-scheduler/blob/research/qwen4-native-qualification/benchmarks/qwen4/project-qwen4-200.md)
- [Machine-readable checkpoint](https://github.com/appatalks/unified-memory-scheduler/blob/research/qwen4-native-qualification/benchmarks/qwen4/project-qwen4-200.json)
- [Existing numerical qualification](https://github.com/appatalks/unified-memory-scheduler/blob/55675f3b794bf06c12bb0928f4a78a651c8e23ec/benchmarks/qwen4/family-readiness.md)

The new report/artifact are currently local, uncommitted changes in the sibling
`unified-memory-scheduler-qwen4-pub` worktree. The first two public links will
resolve only after approved research publication. Commit/push approval is required;
research must publish before any production backend pin changes.

## Selected SC117 Targets

Subsequent comparisons will use
[SC117/Qwen4-35B-A3B-abliterated-UD-GGUF](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF)
at revision `e37cb4dda0a125f1c3e62d882235c7513ee670f6`:

- UD-Q4_K_M: two shards totaling 35.18 GB, including its IQ4_NL PLE table.
- UD-Q8_K_XL: two shards totaling 62.29 GB, including its Q8_0 PLE table.
- Full 16-bit reference: deferred by the user. The repository's F16 artifact
  is a small LoRA adapter, not a full model; no adapter substitution was selected.

The user selected the mounted external model root on Extreme Pro for acquisition.
The pinned UMS intake manifest records each file's exact size and SHA-256.
Download completion, checksum verification and runtime qualification are separate
gates. All four shards are now downloaded and their SHA-256 hashes verified;
Synapse's read-only intake confirms two shards per tier, `qwen4exp`, 40 trunk
layers plus one MTP block and an advertised 1M-token context. This is not a
full-context or runtime qualification. These SC117 weights differ from the earlier ggml-org baseline; existing
measurements must not be relabeled as SC117 results. Both quantization recipes
are mixed-precision, and their different PLE precisions must remain visible in
future comparisons. Installed backends and saved model settings stay unchanged.

## Arithmetic Follow-Up

A matched 16-position comparison now holds GPU placement, cache size, F32 KV
and Flash Attention off constant. Production arithmetic still fails the strict
gate, so KV precision and Flash Attention do not explain the difference alone.

On an observer-qualified unfused path, the first substantial divergence is the
first attention projection: a Q6_K tensor within the mixed Q4_K_M file. An
isolated test reproduces its discrepancy using unchanged stored weights. The
native matrix operation uses a Q8_1 activation operand; this is one identified
arithmetic mechanism, not proof of damaged intelligence or a full-model diagnosis.

UMS now has a standalone Q6_K/F32-input CUDA prototype that reads quantized
weights directly. The real projection passes its unchanged coefficient gate and
takes about 32 us versus 291 us for expanded-F32 reference execution. Native
execution is still faster at about 22 us. **This is not an end-to-end speedup.**
Nine additional shape checks and CUDA memcheck pass; the source compiles for
sm_86 and sm_120, but only sm_120 has runtime evidence. 22 Python research tests
pass. The prototype is not installed or integrated into Synapse. Graph/expert
integration, full-model correctness, held-out coding and Ampere runtime remain
pending. Tracing changed fused production logits, so only unfused tracing was
used for the attributed intermediate comparisons.

## Measured Desktop Results

Actual host: Ryzen 9950X, 132.58 GB RAM, RTX 5070 Ti sm_120, 16,303 MiB VRAM.
Under-load samples report Gen3 x8 PCIe; maximum-link reporting conflicts with
sysfs and needs investigation. The Ampere laptop was not available.

Model: **ggml-org Q4_K_M**, revision `139730111990ae9f6dee8c4660d15a3b7a127c95`.
Backend: existing isolated b12969 default-off precision research package.
Unsloth UD-Q4_K_M/UD-Q4_K_XL and external Strata packs are different artifacts.

| Execution | Output length / requests | Median accepted-output t/s |
| --- | --- | ---: |
| Standard, no cache/drafts | 2,048 / 9 | 71.54 |
| Existing native 8 GiB cache | 2,048 / 9 | 92.51 |
| Existing native 10 GiB cache | 2,048 / 6 | 106.99 |
| Existing native 8 GiB cache, one workload | 8,192 / 2 | 104.04 |
| Native MTP depth 2, no cache | 256 / 9 | 68.88 |

The 2K/8K endurance runs suppress EOS, exclude 64 warmup tokens and use greedy,
reasoning-off prompts. These are not high-reasoning engineering evaluations.
Configured context was 16K, but short benchmark prompts occupied only 53-63 tokens.
A separate occupied-input test used 3,768 tokens, prefilled at 603-623 t/s and
completed 256 outputs in 8.31-8.83 seconds. No 128K occupied-context qualification
or direct streamed TTFT measurement was completed.

## Promotion Blockers

- Strict reference CPU/CUDA comparison passes 128/128 positions. Matched 4/8 GiB
  cache capacities are bit-exact at 128 positions.
- Ordinary production F16/Flash-auto arithmetic versus CPU F32 coefficient
  reference fails the unchanged gate at 128/128 positions, with 5 top-token
  differences. Multiple controls differ; arithmetic attribution remains open.
- Free-running cache and MTP outputs differ from uncached outputs. Answer smokes
  pass but do not establish preserved intelligence or sampling distribution.
- First endurance requests still read storage; later repeats read zero. Peak
  sampled process swap was zero, but zero paging is not qualified.
- A whole-process CUDA activity budget points toward H2D traffic (59.53% of summed
  GPU durations), not a measured decode-only critical path. Nsight Compute
  counters are blocked by `ERR_NVGPUCTRPERM`.
- Cross-family speed/behavioral qualification, Ampere, 32K-output/multi-hour soak,
  and occupied 128K/256K/512K/1M context remain pending.

## Production Integration

Synapse now prevents the three research precision variables
`GGML_CPU_BF16_F32`, `GGML_CPU_REFERENCE_F32`, and `GGML_CUDA_REFERENCE_F32`
from leaking into production backend launches. Strict UMS reference probes remain
unchanged. This is an isolation guard, not a claimed universal speedup.

Future qualified techniques must enter capability detection, Auto Tune measurement
and EngineChoices reuse. Do not hardcode model names, promote the 10 GiB result
globally, substitute lower-precision weights or silently fall back from an
unverified path. Runtime fallback needs a separately qualified alternative.

Verification: focused environment lifecycle test, 14 Auto Tune tests, 69 browser
tests and two release tests pass; 20 UMS Qwen4 tests pass. The full lifecycle
suite was interrupted during Strata teardown and must complete before release.