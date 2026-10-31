---
name: benchmark-transformers
description: Run standalone BERT and GPT RTL correctness, cycle profiling, and full-top Vivado synthesis benchmarks in this hardware project. Use for transformer baseline or optimization comparisons and critical-path analysis; excludes unified-top and CNN benchmarks.
---

# Benchmark BERT and GPT

Benchmark `bert_encoder_top` and/or `gpt_decoder_top` directly, according to user scope. Never substitute the unified accelerator or module extrapolation.

## Canonical configuration

Read `system_verilog/TRANSFORMER_BENCHMARK.md` for existing optimizations and historical results. Defaults are P=16, sequence 32, hidden 64, FFN 256, four heads, two logical layers; U250 `xcu250-figd2104-2L-e`, Vivado 2022.1, 10 ns. Preserve these for comparable experiments unless the user chooses otherwise.

The retained tables are under `system_verilog/mem/{bert,gpt}` (gitignored). Legacy remote exports may instead be named `sst2` and `tinystories`. Copy them into an isolated snapshot, record their origin and hashes, and verify against their accompanying goldens. Do not train or regenerate input samples merely to benchmark hardware. If retained weights fail because their quantization predates the RTL constants, preserve the failed snapshot and re-export the existing trained checkpoint with the current exporter in export-only mode; record checkpoint/exporter hashes and rerun verification. This is a new quantization baseline, not a bit-exact comparison to the old export. A legacy GPT export may instead contain identity gamma=1/beta=0; if all entries and the old exporter confirm this convention, convert identity gamma to the current Q3.4 encoding 16, preserve learned matrix weights and prompt, and verify with the independent Python integer model. Do not infer a generic rescaling for learned gamma/beta tables. Ensure the checkpoint and vocabulary exist before invoking export-only, since a missing checkpoint can fall through to training. Missing memories must be recovered or reported; zero/empty ROMs invalidate synthesis.

## Run

From the repository root, choose a new output directory for each source configuration:

```bash
python3 system_verilog/python/benchmark_transformers.py simulate --out benchmark_results/<run>
# On the Vivado host, after sourcing its settings64.sh:
python3 system_verilog/python/benchmark_transformers.py synth --out benchmark_results/<run>
```

Use `--models bert` or `--models gpt` for one model. The runner preserves inputs, hashes RTL/memories/testbenches/scripts, rejects overwrites, checks simulation success and requires matching successful simulation before synthesis. It supports `--part`, `--clock-ns`, and `--timeout`; it deliberately does not expose P sweeps. Other P values require correctly repacked weights and matching testbench parameters first. GPT's supplied runner has positional arguments which are not all propagated; do not rely on them for configuration changes.

For remote execution, use session-provided SSH configuration without embedding credentials in reusable files. Transfer only necessary source, memories, and simulation artifacts to a unique remote directory. For a remote snapshot without Git metadata, invoke the Tcl entrypoint directly after local simulation passes, retain a source-provenance JSON and compare remote SHA-256 hashes with the local simulation manifest. The Python runner expects a Git checkout. Do not transfer Git history or credential configuration merely to satisfy it. Default to sequential synthesis. Independent runs may overlap after checking server load, free memory and any host policy; cap concurrency and Vivado threads, and prevent duplicate queued launches. Preserve source hashes and logs locally; leave large checkpoints on the host if needed and document their location. Never copy credential files into the snapshot.

Direct remote command (create `<out>` first):

```bash
vivado -mode batch -log <out>/vivado.log -journal <out>/vivado.jou \
  -source system_verilog/vivado/benchmark_transformers.tcl \
  -tclargs xcu250-figd2104-2L-e bert_encoder_top 16 10.0 <out>
```

Repeat with `gpt_decoder_top` when requested. The Tcl entrypoint `system_verilog/vivado/benchmark_transformers.tcl` passes all weight paths through the existing module synthesis flow and adds 50 detailed critical paths, per-block timing and unconstrained-path checks. A critical warning or missing completion marker needs investigation, not a passing label.

## Interpret correctly

- Both complete top tests must pass their integer goldens: BERT's 64 CLS features, logits and class; GPT's generated sequence. Inspect actual testbench code: the current GPT test exercises cached decode only despite comments claiming both modes. Its Icarus check reads internal token storage due to unpacked-array propagation; this does not verify the external port in another simulator.
- `simulation.log` includes top/core/head-0 state occupancy from a read-only observer. Map numeric states to current enums. Core and head counts overlap; never add them to top counts. Head 0 represents concurrent heads, not their aggregate serial latency. Idle/setup accounting can differ slightly from the top's cycle counter.
- Report BERT inference cycles and GPT prompt length, generated-token count, first-output latency, and steady-state token spacing separately. Do not divide total token count including input prompt by total time and call it generation throughput.
- Report LUT, FF, BRAM tiles, DSP, WNS, actual data-path delay, source/destination, logic depth and fan-out. `clock_ns-WNS` is a slack-derived effective minimum period (includes clock effects), not necessarily the report's data-path delay. `1000/(clock_ns-WNS)` MHz is only a same-constraint post-synthesis estimate, not measured or routed Fmax.
- At a fixed feasible frequency, latency = cycles/frequency and throughput = frequency/cycles. For comparisons at different frequencies, throughput ratio = (old_cycles/new_cycles)*(new_frequency/old_frequency). Timing improvements alone do not improve throughput if the clock stays fixed.
- Inspect hierarchical utilization and top paths to select optimizations. Distinguish cycle bottlenecks from clock bottlenecks. Already implemented max/sum trees, iterative division (`DIV_CYCLES=8`), KV caching, BERT CLS-only final-layer execution, FFN `K_PAR=2`, the shared LayerNorm, direct KT writes, the single X RAM and score streaming are part of the baseline. Open ideas are in `ideas.md`.
- Post-synthesis timing omits routed interconnect; I/O without delay constraints is not interface timing closure. Vectorless power is an estimate. Do not interpret resource-only replica counts as demonstrated multi-instance throughput.

Retain manifests, compile/simulation logs, CSV, generics, utilization, detailed timing, high-fanout reports, checkpoint, and tool logs. Document fresh versus historical results and compare one optimization at a time using identical model inputs, part, tool and clock.
