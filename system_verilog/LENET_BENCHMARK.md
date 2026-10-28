# LeNet Baseline Benchmark

This is the optimization baseline for the complete `lenet` RTL top. Every row is synthesized directly; no layer/module extrapolation is used.

## Baseline configuration

- Source revision: `a3781c0cc372f8ba23e17436d4e3cc14fde4c5ee` (`baseline`)
- FPGA: `xcu250-figd2104-2L-e`
- Tool: Vivado 2022.1, build 3526262
- Clock constraint: 10.000 ns (100 MHz)
- Synthesis top: `lenet`
- Sweep: `P = 1, 2, 4, 8, 16, 32`
- Inputs and weights: deterministic offline LeNet fixture generated independently for each `P`
- Functional testbench: `system_verilog/tb/tb_lenet.sv`
- Remote result directory: `~/Hardware-Project-lenet-baseline/benchmark_results/lenet_baseline_a3781c0_xcu250_2L_100mhz/`

The generator repacks all ten ROM images for each lane count. The synthesis script passes every ROM filename explicitly, preventing empty default memories from being optimized away.

## Functional baseline

All configurations produced the same expected logits:

```text
[3584, -1, -3586, 3587, 2, -3583, 3581, -4, -3580, 3584]
```

| P | Result | Cycles | Latency at 100 MHz (ms) | Speedup vs P=1 |
|---:|---|---:|---:|---:|
| 1 | PASS | 426,922 | 4.26922 | 1.000x |
| 2 | PASS | 213,934 | 2.13934 | 1.996x |
| 4 | PASS | 117,870 | 1.17870 | 3.622x |
| 8 | PASS | 59,510 | 0.59510 | 7.174x |
| 16 | PASS | 40,876 | 0.40876 | 10.444x |
| 32 | PASS | 38,916 | 0.38916 | 10.970x |

Cycles cover accelerator execution and exclude host-side input loading.

### Layer/stage cycle breakdown

Stage boundaries come from the `tb_lenet.sv` state-transition trace. Convolution values include their two-cycle post-processing drain. The five control cycles are the initial/start transitions not assigned to a compute stage.

| P | Conv1 | Pool1 | Conv2 | Pool2 | Conv3 | FC1 | FC2 | Control | Total |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 118,394 | 7,057 | 240,110 | 2,401 | 48,011 | 10,092 | 852 | 5 | 426,922 |
| 2 | 59,594 | 3,529 | 120,110 | 1,201 | 24,011 | 5,052 | 432 | 5 | 213,934 |
| 4 | 39,994 | 2,353 | 60,110 | 601 | 12,011 | 2,532 | 264 | 5 | 117,870 |
| 8 | 20,394 | 1,177 | 30,110 | 301 | 6,011 | 1,332 | 180 | 5 | 59,510 |
| 16 | 20,394 | 1,177 | 15,110 | 151 | 3,211 | 732 | 96 | 5 | 40,876 |
| 32 | 20,394 | 1,177 | 15,110 | 151 | 1,611 | 372 | 96 | 5 | 38,916 |

Conv1 stops scaling beyond `P=8` because it has six output channels. Conv2 stops beyond `P=16` because it has sixteen, and FC2 is capped by its ten outputs. Only Conv3 and FC1 materially improve at `P=32`, so total speedup is nearly saturated.

## Direct post-synthesis results

| P | LUT | FF | BRAM tiles | DSP | WNS (ns) | Critical path (ns) | Estimated Fmax (MHz) | 100 MHz status | Vectorless power (W) | Provenance |
|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| 1 | 2,449 | 2,101 | 23.5 | 7 | +2.187 | 7.813 | 127.99 | Met | 3.008 | Fresh run |
| 2 | 3,415 | 2,683 | 27 | 17 | +2.125 | 7.875 | 126.98 | Met | 3.045 | Fresh run |
| 4 | 5,280 | 4,056 | 33 | 33 | +1.899 | 8.101 | 123.44 | Met | 3.113 | Fresh run |
| 8 | 9,151 | 6,825 | 40.5 | 64 | -0.656 | 10.656 | 93.84 | Missed | 3.235 | Fresh run |
| 16 | 16,163 | 11,813 | 50.5 | 128 | -9.152 | 19.152 | 52.21 | Missed | Not measured | Existing direct run |
| 32 | 29,912 | 22,239 | 70 | 256 | -26.380 | 36.380 | 27.49 | Missed | Not measured | Existing direct run |

`Critical path = 10.000 - WNS`. `Estimated Fmax = 1000 / critical path`. These are post-synthesis, pre-place-and-route estimates. Vectorless power is a low-confidence Vivado estimate, not measured board power. The `P=16` and `P=32` resource/timing rows are reused from the direct full-top measurements in `BENCHMARKS.md`; they have the same revision, lane-packed memories, part, clock, Vivado version, and synthesis flow. They are measurements, not extrapolations. The newly started `P=16` rerun was cancelled at the user's request before power reporting, and `P=32` was not rerun.

### Baseline observations

- The 100 MHz constraint is met through `P=4`; `P=8` is the first failing point.
- `P=8` gives the lowest cycle/Fmax-combined latency among these direct measurements. Wider configurations save relatively few cycles while their critical paths grow sharply.
- From `P=16` to `P=32`, cycles improve only 4.8%, while LUTs rise 85.1%, FFs 88.3%, BRAM 38.6%, and DSPs 100%.

## Reproduction

Prepare and functionally verify all memory packings with the project skill:

```bash
.agents/skills/benchmark-lenet/scripts/prepare_sweep.sh
```

Then run each complete top on the Vivado host:

```bash
for p in 1 2 4 8 16 32; do
  out="benchmark_results/lenet_baseline_a3781c0_xcu250_2L_100mhz/p${p}"
  mkdir -p "$out"
  vivado -mode batch \
    -log "$out/vivado.log" \
    -journal "$out/vivado.jou" \
    -source system_verilog/vivado/benchmark_module_synth.tcl \
    -tclargs xcu250-figd2104-2L-e lenet "$p" 10.0 "$out"
done
```

Each point retains the checkpoint, utilization, hierarchical utilization, timing, high-fanout, clock-utilization, vectorless-power, summary CSV, log, and journal artifacts.

## Optimization comparison rules

An optimization result is comparable only when it uses the same part, clock constraint, Vivado version, lane-specific memories, and synthesis flow. It must pass the matching self-checking RTL simulation before its synthesis numbers are accepted. Report both absolute values and percentage changes against the corresponding baseline `P` row.
