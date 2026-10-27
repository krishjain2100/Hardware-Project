# Benchmark Procedure and Change Log

This document records how the baseline numbers in `BENCHMARKS.md` were obtained. It is intended to make the results reproducible and to distinguish measurement infrastructure/correctness fixes from accelerator optimizations.

## 1. Baseline source and scope

- Starting Git revision: `99c2e75` (`Wrapper Done`)
- RTL top: `system_verilog/rtl/unified_accelerator_top.sv`
- Testbench: `system_verilog/tb/tb_unified_accelerator.sv`
- Requested sweep: `P = 1, 2, 4, 8, 16, 32`
- No datapath optimization was applied before baseline measurement.

The first local checks were read-only: repository status, source inventory, runner/testbench inspection, and RTL elaboration at each requested `P`.

## 2. Local functional flow

The repository runner compiles all RTL with Icarus Verilog and selects a workload with a plusarg:

```bash
./system_verilog/run_unified_accelerator.sh mlp
./system_verilog/run_unified_accelerator.sh lenet
./system_verilog/run_unified_accelerator.sh audio
./system_verilog/run_unified_accelerator.sh bert
./system_verilog/run_unified_accelerator.sh gpt
./system_verilog/run_unified_accelerator.sh all
```

The explicit unified elaboration check used for each `P` was:

```bash
iverilog -g2012 -Wall -Wno-timescale \
  -I system_verilog/include \
  -s tb_unified_accelerator \
  -Ptb_unified_accelerator.P=<P> \
  -o /tmp/unified_p<P>.vvp \
  system_verilog/rtl/*.sv \
  system_verilog/tb/tb_unified_accelerator.sv
```

The results were not all successful. `P=1/2/4/8` abort in testbench elaboration because ten fixed logit indices are applied to a `P`-wide output. The wrapper also has low-`P` input-address truncation. These failures are retained in the results instead of being converted into estimated numbers.

Dedicated per-model testbenches are used where the unified wrapper/testbench prevents a valid low-`P` run. For LeNet the authoritative command is:

```bash
python3 system_verilog/python/gen_lenet_golden.py --p <P>
iverilog -g2012 -s tb_lenet -Ptb_lenet.P=<P> \
  -I system_verilog/include \
  -o /tmp/tb_lenet_p<P>.vvp \
  system_verilog/tb/tb_lenet.sv system_verilog/rtl/*.sv
vvp /tmp/tb_lenet_p<P>.vvp
```

The recorded cycle count is the accelerator execution interval reported by the testbench. Host-side memory loading before `start` is excluded. At the fixed 100 MHz reporting clock, latency in milliseconds is `cycles / 100000`.

## 3. Memory initialization tables

The `system_verilog/mem/` directory is checked into Git and self-contained with all pre-quantized, bit-exact `.mem` and `.hex` tables for all 5 models. Simulations run immediately out of the box without requiring external datasets or re-quantization.

If re-exporting weights from the trained PyTorch checkpoints is desired:

```bash
python3 system_verilog/python/gen_lenet_golden.py --p <P>
python3 system_verilog/python/gen_audio_cnn_vectors.py --parallelism <P>
python3 system_verilog/python/train_bert.py --export-only --p <P> --outdir system_verilog/mem/sst2
python3 system_verilog/python/train_tinystories.py --p <P> --outdir system_verilog/mem/tinystories
```

`export_mlp_tables.py` is the functional MLP exporter, but it requires PyTorch, FashionMNIST, and the ignored `verilog/MLP/models/mlp_fp32.pt` checkpoint. Those artifacts were absent locally and remotely. For synthesis only, deterministic nonzero ROMs with identical dimensions and packing were created with:

```bash
python3 system_verilog/python/gen_mlp_synth_roms.py --p <P>
```

These synthetic MLP contents prevent empty ROMs from being optimized away. They are not trained weights and are never used to claim classification accuracy.

## 4. Remote transfer

The existing remote checkout was revision `839b569`, older than the baseline. It was left untouched. Files were synchronized into `~/Hardware-Project-benchmark`:

```bash
rsync -az --exclude-from=.rsyncignore ./ \
  <user>@vivado.cse.iitd.ac.in:Hardware-Project-benchmark/
```

`.rsyncignore` excludes Git/agent metadata, caches, simulator dumps, old output directories, and the large audio preprocessing archive. Generated `.hex` and `.mem` files are deliberately transferred because synthesis reads them.

Credentials are entered interactively and are not stored in this repository.

## 5. Remote Vivado environment

The remote shell setup is:

```bash
source /tools/Xilinx/Vivado/2022.1/settings64.sh
cd ~/Hardware-Project-benchmark
```

Tool version:

```text
Vivado v2022.1 (64-bit)
SW Build 3526262
```

The course brief says to use the FPGA with the largest LUT/FF capacity. Vivado's installed-part database was queried, and the exact user-selected part was confirmed:

```text
xcu250-figd2104-2L-e
LUTs: 1,728,000
FFs: 3,456,000
BRAM tiles: 2,688
DSPs: 12,288
Speed grade: -2L
```

The fixed baseline clock constraint is 10.000 ns (100 MHz). All `P` points and later optimization comparisons must use the same part, clock, Vivado version, and synthesis flow.

## 6. Vivado batch synthesis

No GUI is required. The batch script is `system_verilog/vivado/benchmark_synth.tcl`. A run is launched with:

```bash
mkdir -p benchmark_results/baseline_xcu250_2L_100mhz/p<P>

vivado -mode batch \
  -log benchmark_results/baseline_xcu250_2L_100mhz/p<P>/vivado.log \
  -journal benchmark_results/baseline_xcu250_2L_100mhz/p<P>/vivado.jou \
  -source system_verilog/vivado/benchmark_synth.tcl \
  -tclargs xcu250-figd2104-2L-e <P> 10.0 \
  benchmark_results/baseline_xcu250_2L_100mhz/p<P>
```

For a successful run the script writes:

- `post_synth.dcp`
- `utilization.rpt`
- `utilization_hierarchical.rpt`
- `timing_summary.rpt`
- `high_fanout.rpt`
- `clock_utilization.rpt`
- `power_vectorless.rpt`
- `summary.csv`
- `vivado.log` and `vivado.jou`

The power figure is a vectorless post-synthesis estimate, not measured board power. Post-synthesis timing is an estimate; implemented timing should be used later if place-and-route is added to the fixed flow.

## 7. Baseline-enabling changes

These changes are measurement/correctness infrastructure, not performance optimizations:

1. `train_bert.py --export-only` generates bit-exact `mem/sst2/` tables from the trained `best_sst2_model.pt` checkpoint along with `input_tokens.mem` for the token sequence.
2. `gen_mlp_synth_roms.py` was added to create structurally representative nonzero MLP ROMs when the trained checkpoint is unavailable.
3. `benchmark_synth.tcl` was added for repeatable Vivado batch reports.
4. `.rsyncignore` was added for repeatable remote synchronization.
5. `lenet.sv` changed `c2_pp_addr[PING_AW-1:0]` to `PING_AW'(c2_pp_addr)`. The original selected ten bits from a seven-bit signal at `P=16`; Icarus inserted X bits and Vivado refused synthesis. The explicit cast performs the intended zero-extension.

The original unmodified Vivado attempt is recorded as a failed baseline attempt with error `[Synth 8-524] part-select [9:0] out of range of prefix 'c2_pp_addr'`.

## 8. Updating the results ledger

After every run:

1. Confirm synthesis completed without `ERROR` or `CRITICAL WARNING` that invalidates the design.
2. Copy LUT, FF, BRAM, DSP, and WNS from the raw reports into `BENCHMARKS.md`.
3. Record functional pass/fail and exact accelerator cycles from simulation.
4. Keep unsupported/failed configurations visible.
5. For each later optimization, report absolute values and percentage deltas against the same baseline.

Do not compare results produced with different memory packing, part, clock, Vivado version, or synthesis strategy without clearly labelling the difference.

## 9. Warning and error inventory

The complete line-by-line record is `benchmark_results/baseline_xcu250_2L_100mhz/p16/vivado.log` on the remote machine. The inventory below preserves every distinct message class observed so far. Repeated per-bit/per-instance messages are grouped; final counts are taken from the completed log.

### Baseline-blocking Vivado error before the address cast

```text
ERROR: [Synth 8-524] part-select [9:0] out of range of prefix 'c2_pp_addr' [system_verilog/rtl/lenet.sv:320]
ERROR: [Synth 8-6156] failed synthesizing module 'lenet'
ERROR: [Synth 8-6156] failed synthesizing module 'unified_accelerator_top'
ERROR: [Common 17-69] Command failed: Vivado Synthesis failed
```

Impact: fatal. No resource or timing result existed until the explicit zero-extension fix described above.

### RAMs dissolved into registers

Vivado emitted `[Synth 8-4767]` for several memories, including `flat_mem_reg`, `buf_a_flat_mem_reg`, and `buf_b_flat_mem_reg`:

```text
WARNING: [Synth 8-4767] Trying to implement RAM 'flat_mem_reg' in registers. Block RAM or DRAM implementation is not possible; see log for reasons.
Reason is one or more of the following :
    1: RAM has too many ports (16). Maximum supported = 16.
    2: No valid read/write found for RAM.
RAM "flat_mem_reg" dissolved into registers
```

```text
WARNING: [Synth 8-4767] Trying to implement RAM 'buf_b_flat_mem_reg' in registers. Block RAM or DRAM implementation is not possible; see log for reasons.
Reason is one or more of the following :
    1: RAM has multiple writes via different ports in same process. If RAM inferencing intended, write to one port per process.
    2: Unable to determine number of words or word size in RAM.
    3: No valid read/write found for RAM.
RAM "buf_b_flat_mem_reg" dissolved into registers
```

The same template occurred for `buf_a_flat_mem_reg`. One-word memories also produced:

```text
WARNING: [Synth 8-4767] Trying to implement RAM 'memory_reg' in registers. Block RAM or DRAM implementation is not possible; see log for reasons.
Reason is one or more of the following :
    1: Only 1 word in RAM
RAM "memory_reg" dissolved into registers
```

Impact: non-fatal but important. These arrays consume LUTs/FFs instead of BRAM and substantially increase synthesis memory/time. They are optimization candidates.

### Unsupported 3D RAM patterns

```text
WARNING: [Synth 8-5856] 3D RAM logits_ram_reg for this pattern/configuration is not supported. This will most likely be implemented in registers
WARNING: [Synth 8-5856] 3D RAM logits_reg for this pattern/configuration is not supported. This will most likely be implemented in registers
WARNING: [Synth 8-10225] Potential Runtime issue for 3D-RAM or RAM from Record/Structs for RAM logits_ram_reg
WARNING: [Synth 8-10225] Potential Runtime issue for 3D-RAM or RAM from Record/Structs for RAM logits_reg
```

Impact: non-fatal. Confirms register implementation for the logit arrays and can inflate LUT/FF use.

### ROM removed because its write-enable is inactive

The standalone LeNet synthesis emitted:

```text
WARNING: [Synth 8-7257] Removed RAM (conv1/u_weights/myBram/memory_reg) due to inactive write enable.
WARNING: [Synth 8-6014] Unused sequential element conv1/u_weights/myBram/memory_reg was removed.
```

Impact: potentially correctness-relevant. The first attempted standalone synthesis used empty default filename parameters and was discarded. The canonical per-model script now supplies every LeNet/AudioCNN ROM filename explicitly. If this warning persists with explicit files, compare the inferred ROM contents and first-layer RTL output against simulation before accepting utilization.

### Undriven ROM elements

Vivado emitted `[Synth 8-3848]` repeatedly for LayerNorm ROM entries, for example:

```text
WARNING: [Synth 8-3848] Net gamma_rom[0][63] in module/entity layernorm does not have driver. [system_verilog/rtl/layernorm.sv:60]
WARNING: [Synth 8-3848] Net beta_rom[0][63] in module/entity layernorm does not have driver. [system_verilog/rtl/layernorm.sv:61]
```

Impact: potentially correctness-relevant. It suggests some ROM entries are not driven after elaboration and may be optimized to constants. This must be checked against the generated memory depth/packing before trusting transformer synthesis equivalence.

### Removed or trimmed logic

Examples of the repeated `[Synth 8-6014]` and `[Synth 8-3936]` messages are:

```text
WARNING: [Synth 8-6014] Unused sequential element sum_acc_reg was removed. [system_verilog/rtl/layernorm.sv:169]
WARNING: [Synth 8-6014] Unused sequential element div_quotients_reg[31] was removed. [system_verilog/rtl/softmax.sv:142]
INFO: [Common 17-14] Message 'Synth 8-6014' appears 100 times and further instances of the messages will be disabled.
WARNING: [Synth 8-3936] Found unconnected internal register 'd_base_reg' and it is trimmed from '16' to '4' bits. [system_verilog/rtl/mlp_core.sv:98]
WARNING: [Synth 8-3936] Found unconnected internal register 's0_k_reg' and it is trimmed from '16' to '14' bits. [system_verilog/rtl/matmul_v2.sv:80]
```

Impact: usually benign width/unused-logic optimization, but the large number of removals in LayerNorm/Softmax may indicate disconnected functionality and must be compared with simulation and the synthesized hierarchy.

Later optimization also emits the related per-bit message:

```text
WARNING: [Synth 8-3332] Sequential element (s2_prod_reg[13][37]) is unused and will be removed from module post_proc__parameterized0.
INFO: [Common 17-14] Message 'Synth 8-3332' appears 100 times and further instances of the messages will be disabled.
```

Impact: high product bits are expected to be discarded by requantization, but the exact retained slice should be range-checked before intentionally narrowing the multiplier pipeline.

### Unconnected or unloaded ports

Vivado emitted `[Synth 8-7129]` at least 100 times before suppressing further repeats. Examples:

```text
WARNING: [Synth 8-7129] Port a_idx[0] in module matmul_v2__parameterized10 is either unconnected or has no load
WARNING: [Synth 8-7129] Port a_nnz[15] in module matmul_v2__parameterized10 is either unconnected or has no load
WARNING: [Synth 8-7129] Port addr[15] in module bram__parameterized60 is either unconnected or has no load
INFO: [Common 17-14] Message 'Synth 8-7129' appears 100 times and further instances of the messages will be disabled.
```

Impact: the sparse-address ports are expected to be unused while `ZERO_SKIP=0`; unused high address bits are expected when a common wide interface drives shallower memories. Each other instance should still be audited.

The standalone LeNet top also reports constant output bits because it has only ten classes but exposes a `P`-lane result bus:

```text
WARNING: [Synth 8-3917] design lenet has port pred_group_lane[15] driven by constant 0
WARNING: [Synth 8-3917] design lenet has port pred_group_addr[0] driven by constant 0
```

Impact: expected for `P=16` and a single ten-class output group. A group-count/valid-lane interface would express this more cleanly; the constant lanes do not need BRAM remediation.

### Synthesis/report-flow warnings

The completed standalone LeNet run also emitted the following tool-flow messages:

```text
WARNING: [Synth 8-7080] Parallel synthesis criteria is not met
WARNING: [Vivado 12-180] No cells matched 'get_cells -hierarchical -filter {PRIMITIVE_GROUP == LUT}'.
WARNING: [Vivado 12-180] No cells matched 'get_cells -hierarchical -filter {PRIMITIVE_GROUP == FLOP_LATCH}'.
WARNING: [Vivado 12-180] No cells matched 'get_cells -hierarchical -filter {PRIMITIVE_GROUP == BRAM}'.
WARNING: [Vivado 12-180] No cells matched 'get_cells -hierarchical -filter {PRIMITIVE_GROUP == DSP}'.
```

`[Synth 8-7080]` only means Vivado did not parallelize that synthesis phase. The four `[Vivado 12-180]` messages came from the first summary-script implementation, not from RTL. Its zero-valued CSV counters were discarded; `utilization.rpt` remained correct. The script now extracts CLB LUT, CLB register, BRAM-tile, and DSP totals from `report_utilization -return_string`, removing these warnings on subsequent runs.

### Case-equality replacement

```text
WARNING: [Synth 8-589] replacing case/wildcard equality operator === with logical equality operator == [system_verilog/rtl/ffn_core.sv:164]
WARNING: [Synth 8-589] replacing case/wildcard equality operator === with logical equality operator == [system_verilog/rtl/layernorm.sv:82]
```

Impact: simulation/synthesis semantic difference in the presence of X/Z. Synthesized hardware has only 0/1, but X-based control assumptions in simulation should not be relied upon.

### Incomplete case statements

```text
INFO: [Synth 8-155] case statement is not full and has no default [system_verilog/rtl/decoder_block.sv]
INFO: [Synth 8-155] case statement is not full and has no default [system_verilog/rtl/unified_accelerator_top.sv:282]
INFO: [Synth 8-155] case statement is not full and has no default [system_verilog/rtl/unified_accelerator_top.sv:334]
```

Impact: informational but worth reviewing for unintended latch/hold behavior or illegal-state recovery.

### Icarus warnings and failures

```text
system_verilog/rtl/encoder_block.sv: sorry: constant selects in always_* processes are not currently supported (all bits will be included).
system_verilog/rtl/decoder_block.sv: sorry: constant selects in always_* processes are not currently supported (all bits will be included).
system_verilog/rtl/matmul_v2.sv: vvp.tgt sorry: Case unique/unique0 qualities are ignored.
```

Impact: simulator limitations. Constant-select sensitivity becomes conservative, and `unique` runtime checking/optimization is not modelled; neither message alone invalidates arithmetic results.

Before memory regeneration, the unified run also reported missing `$readmemh` files for MLP/BERT/GPT and excess words for some AudioCNN ROMs. Those runs were discarded, not used as benchmark results. At `P=1/2/4/8`, Icarus aborts unified-testbench elaboration at the fixed ten-logit display expressions; the dedicated LeNet testbench remains valid and passes at all six requested `P` values.

The first canonical BERT Icarus run reached Layer 1 but hit the imposed 300-second wall-time cap after cycle 88,005. It is not reported as a completed benchmark. It also emitted:

```text
WARNING: tb/tb_bert_encoder_top.sv:190: Excess hex digits (1 of '0065') while reading 11-bit words.
```

The value is numerically 101 and truncates to the expected 11-bit token, but the testbench memory width/file format should be aligned to remove ambiguity. Transformer simulation is moved to Vivado XSIM for the canonical result if Icarus cannot complete within the cap.

Vivado XSIM compiled the same BERT RTL and completed in 97,365 cycles. Initial elaboration without an explicit global timescale failed with:

```text
ERROR: [XSIM 43-4099] "system_verilog/rtl/addBias.sv" Line 2. Module addBias doesn't have a timescale but at least one module in design has a timescale.
```

Rerunning elaboration with `xelab --timescale 1ns/1ps` fixed the simulator setup without changing RTL. The completed XSIM run then failed functional verification with 44 mismatches: 42 `[CLS]` features and both logits. This is a design/golden mismatch, not an XSIM failure, and is recorded as BERT correctness **FAIL**.

The canonical GPT XSIM run completed in 72,290 cycles and failed all five generated-token comparisons. The six prompt tokens matched. Python expected `[55, 127, 482, 151, 202]`; RTL produced `[370, 370, 370, 106, 395]`. This is recorded as GPT correctness **FAIL** while retaining the execution-cycle profile.

## 10. Proposed warning-remediation/optimization steps

These are proposals, not completed optimizations. Each must be implemented and benchmarked separately against the frozen baseline.

| Priority | Warning / symptom | Likely root cause | Proposed fix | Expected tradeoff | Required verification |
|---:|---|---|---|---|---|
| 1 | `[Synth 8-4767]` on BERT/GPT `buf_a_flat_mem_reg` and `buf_b_flat_mem_reg` | Multiple lane writes in one process plus scalar reads prevent a legal one/two-port BRAM template. | Store transformer activations as packed `P×8` rows in explicit `packed_row_ram` banks. Convert loader/consumer logic to row address + lane selection, with one muxed write port per bank. If simultaneous lane access is required, bank by lane deliberately. | Large FF/LUT reduction and faster synthesis; may add one-cycle synchronous-read latency or banking control. | Bit-exact BERT/GPT simulation; cycle delta; BRAM increase; FF/LUT decrease; ensure no new write hazards. |
| 2 | `[Synth 8-4767]` on `flatten_hwc.flat_mem_reg` | The output combinationally reads `P` independent scalar elements, producing too many asynchronous ports for BRAM inference. | Remove the scalar flatten memory. Because source data is already HWC-packed, stream/repack rows directly into the FC input RAM; otherwise use `P` byte-wide banks with synchronous reads. | Removes a large register array; streaming version may also remove flatten-copy cycles. Banking may consume several BRAMs. | AudioCNN bit-exact logits for every `P`; stage-cycle comparison; BRAM/LUT/FF comparison. |
| 3 | `[Synth 8-5856]` / `[Synth 8-10225]` on 3D logit arrays | Packed-lane × unpacked-depth arrays with variable indexing do not match Vivado RAM templates. | Flatten to a one-dimensional packed array or use `packed_row_ram`; for only ten logits, consider explicit registers because the array is small and document that choice. | Cleaner inference and warnings; small resource effect for ten logits. | All output groups and argmax correct at `P<10`, `P=16`, and `P=32`. |
| 4 | `[Synth 8-3848]` on `gamma_rom`/`beta_rom` | Vivado does not reliably propagate an `initial` copy from `gamma_mem`/`beta_mem` into a second unpacked packed array. | Eliminate the duplicated `gamma_rom`/`beta_rom` arrays. Read/slice `gamma_mem` and `beta_mem` directly, or instantiate a packed ROM with one supported initialization pattern. | Prevents constants/undriven entries and removes duplicate storage; may add a registered ROM read. | LayerNorm unit test plus BERT/GPT bit-exact tests; inspect synthesized ROM contents/netlist. |
| 5 | `[Synth 8-6014]` removes LayerNorm/Softmax state and datapath registers | Some removal is ordinary unused logic, but large-scale removal can mean outputs or control are disconnected. | Trace each removed signal from producer to top-level consumer. Delete genuinely dead registers; repair disconnected valid/data paths before optimizing arithmetic. | Lower source complexity; correctness fix if a path is accidentally unused. | Assertions that every started block reaches `done` and emits expected valid count; post-synthesis functional simulation. |
| 6 | `[Synth 8-7129]` on `a_idx`/`a_nnz` | Sparse ports remain present when `ZERO_SKIP=0`. | Put sparse address logic and ports behind a `generate if (ZERO_SKIP)` block or tie unused inputs explicitly in a wrapper. | Warning reduction and minor logic cleanup; no cycle change when zero-skip is disabled. | Dense matmul unit tests and unchanged synthesis resources within noise. |
| 7 | `[Synth 8-7129]` on high address bits; `[Synth 8-3936]` width trimming | Common 16-bit addresses feed smaller memories/counters. | Parameterize every port/counter with the actual `$clog2(depth)` and use explicit sized casts at boundaries. | Fewer FF/LUT bits and clearer lint; possible interface churn. | Compile/elaborate all six `P`; address-boundary tests; unchanged model outputs. |
| 8 | `[Synth 8-589]` replaces `===` with `==` | Synthesizable control uses four-state simulation equality. | Replace `===` with `==` after reset/valid logic guarantees known values. Add assertions for X during simulation instead of encoding X behavior into hardware control. | Aligns simulation and synthesis semantics; no intended resource/cycle change. | X assertions, reset tests, and bit-exact regressions. |
| 9 | `[Synth 8-155]` incomplete case statements | Some FSM/output cases omit an explicit default. | Add safe defaults at the start of combinational blocks and explicit recovery/default branches for FSMs. | Better illegal-state recovery and lint cleanliness; sometimes adds a small mux. | FSM transition assertions and reset/restart tests. |
| 10 | Unified wrapper/testbench fails below `P=10` | Ten logits are exposed on a `P`-wide single-group bus; input address slices are fixed for `P=16`. | Make output access group-addressed, widen host addresses from calculated maximum depth, and make stimulus row counts `(elements+P-1)/P`. Keep transformer `P` propagation explicit. | Enables a real full-design `P` sweep; modest control/interface cost. | Unified bit-exact regression for all five workloads and all supported `P` values. |

The first implementation candidate should be transformer buffer repacking or AudioCNN flatten streaming, not cosmetic warning suppression. A warning is considered fixed only when the inferred-resource report changes as intended and functional simulation still passes.

## 11. Per-model synthesis sweep

The full unified top is synthesized once at canonical `P=16`. It instantiates all five models simultaneously and is expensive because several transformer arrays dissolve into registers. The requested `P` tradeoff is therefore also measured per model with `benchmark_module_synth.tcl`, matching the course brief's instruction to synthesize layers/models and extrapolate:

```bash
vivado -mode batch \
  -source system_verilog/vivado/benchmark_module_synth.tcl \
  -tclargs xcu250-figd2104-2L-e <top> <P> 10.0 <output-directory>
```

Initial sweep tops are `lenet` and `audioCNN`, because their functional tests pass across the supported `P` values and their cycle tradeoffs are already measured. BERT/GPT remain internally fixed at `P=16` in the unified wrapper; transformer `P` sweeps are not called full-system results until parameter propagation and memory packing are corrected.

The first completed point is LeNet `P=16`:

```text
CLB LUTs:      13,350
CLB Registers:  9,171
BRAM tiles:        37.5
DSPs:             128
WNS at 10 ns:    +2.483 ns
```

This corresponds to a 7.517 ns post-synthesis data-path delay and an estimated 133.03 MHz Fmax. The BRAM total is 36 RAMB36 plus three RAMB18 primitives. These are pre-place-and-route figures.
