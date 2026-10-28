---
name: benchmark-lenet
description: Run and document direct full-top LeNet RTL simulation and Vivado synthesis sweeps in this hardware project. Use for LeNet baseline or optimization benchmarking across one or more P values; do not use for unified-top or other-model benchmarks.
---

# Benchmark LeNet

Benchmark the complete `lenet` top directly. Do not estimate it from layers or smaller modules.

## Fixed baseline

- Default sweep: `P = 1, 2, 4, 8, 16, 32`.
- FPGA: `xcu250-figd2104-2L-e`.
- Vivado: 2022.1 on `vivado.cse.iitd.ac.in`.
- Constraint: 10.000 ns (100 MHz).
- Functional test: `system_verilog/tb/tb_lenet.sv`.
- Synthesis entrypoint: `system_verilog/vivado/benchmark_module_synth.tcl`, top `lenet`.
- Results document: `system_verilog/LENET_BENCHMARK.md` unless the user chooses another path.

Keep the part, tool version, clock, RTL revision, memory contents, and synthesis strategy identical when comparing an optimization with its baseline.

Before launching Vivado, inspect `system_verilog/LENET_BENCHMARK.md`, `system_verilog/BENCHMARKS.md`, and retained raw reports. A prior direct full-top measurement may be reused when all fixed-baseline inputs above match exactly and the user accepts reuse. Label its provenance clearly. Never present extrapolated or mismatched results as reused direct measurements.

## Workflow

1. Record `git rev-parse HEAD` and `git status --short`. Preserve unrelated user changes.
2. Run `scripts/prepare_sweep.sh` from this skill. It regenerates lane-packed memories for each requested `P`, snapshots the ten explicit ROM inputs under `benchmark_mem_sweeps/lenet/p<P>/`, and runs the self-checking RTL simulation. Stop rather than synthesize a configuration whose simulation fails. The conv reduction parallelism comes from the `K_PAR` environment variable (default 5). The conv front end comes from `LINE_BUF` (default 1: line buffers and a sliding window, `K_PAR` uncapped; 0: two-port RAM im2col reads, `K_PAR` capped at `P+1`). Snapshots go to `benchmark_mem_sweeps/lenet/p<P>_k<K_PAR>_lb/` (or `p<P>_k<K_PAR>/` with `LINE_BUF=0`), and the synthesis Tcl takes the same values as optional sixth (`K_PAR`) and seventh (`LINE_BUF`, default 1) arguments.
3. Transfer the exact working tree to an isolated remote directory. Use the SSH instructions supplied by the user; never copy credentials into reports, scripts, commits, or the skill.
4. For every requested `P`, run the complete top directly:

   ```bash
   vivado -mode batch \
     -log <out>/vivado.log -journal <out>/vivado.jou \
     -source system_verilog/vivado/benchmark_module_synth.tcl \
     -tclargs xcu250-figd2104-2L-e lenet <P> 10.0 <out>
   ```

   Run points sequentially unless the server's resource policy clearly permits concurrency. The Tcl script resolves the matching `benchmark_mem_sweeps/lenet/p<P>/` memories and passes all ROM filenames explicitly.
5. Retain `summary.csv`, `utilization.rpt`, `utilization_hierarchical.rpt`, `timing_summary.rpt`, `post_synth.dcp`, and Vivado logs for every point. Generate a vectorless `power.rpt` when power is part of the requested comparison; label it as an estimate.
6. Reject a result containing a synthesis error, an unexplained critical warning, missing/empty ROM initialization, or a `P` value whose functional test did not pass.
7. Document actual measurements, not extrapolations: total cycles, layer/stage cycles, 100 MHz latency, LUT, FF, BRAM tiles, DSP, WNS, critical-path delay, and estimated Fmax. Calculate post-synthesis critical-path delay as `10 - WNS` ns and estimated Fmax as `1000 / (10 - WNS)` MHz. Always retain the critical-path column in future baseline and optimization tables. If WNS is negative, state that the 100 MHz constraint is missed.

## Layer cycle accounting

Include a stage table with `Conv1`, `Pool1`, `Conv2`, `Pool2`, `Conv3`, `FC1`, `FC2`, `Control`, and `Total` for every `P`. Derive it from the `tb_lenet.sv` state-transition trace; do not infer stage cycles from synthesis results. Convolution stage values include the two-cycle post-processing drain, and the five unassigned start/controller transitions belong in `Control`. Confirm that the stage sum equals the reported total cycles.

## Reporting

Make the baseline source state and limitations explicit. Post-synthesis timing is not routed timing, and vectorless power is not board-measured power. Link or name the raw artifact directory and distinguish fresh from reused measurements. For later optimizations, report absolute results and percentage deltas against the matching baseline row, and rerun functional simulation before accepting the comparison.
