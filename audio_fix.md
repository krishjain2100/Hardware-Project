# DS-CNN-S (audioCNN): synthesis issues and options

Status as of 2026-11-09. RTL is `submission/03_DSCNN_SpeechCommands/HDL/rtl/audioCNN.sv`, at the configuration used in the unified top: `P=8, K_PAR=16, IMAGE_SLOTS=3`.

## 1. What we measured

Vivado 2022.1, `xcu250-figd2104-2L-e`, 10 ns clock, Default directive, real weight ROMs. Run from `~/report_synth/results/audio/` on the course server.

| | audioCNN | Rest of NPU (MLP+LeNet+BERT+GPT+glue) | Unified estimate |
|---|---:|---:|---:|
| LUT | **394,486** (88,672 LUTRAM; 60.6k F7 + 22.5k F8 muxes) | 165,828 | 560,314 (32.4% of U250) |
| FF | 14,637 | 86,777 | 101,414 (2.9%) |
| BRAM tiles | **0** | 313 | 313 (11.6%) |
| DSP | 8 | 864 | 872 (7.1%) |
| WNS | **−1.900 ns, about 84 MHz** | +0.775 ns (108 MHz, in-context) | about 84 MHz |

- **Where the area goes.** The audioCNN top level holds 386,597 of the 394,486 LUTs. All 24 MAC lanes together take about 4.2k LUT, and `global_avg_pool` takes 4.2k. Almost everything else is memory and read multiplexing.
- **Critical path.** It runs from `pixel_reg[2][2]` to `g_audio_mac[2].g_lane[1].u_mac/.../partial_sum_q_reg[20]`: 11.745 ns, 57 logic levels (22 CARRY8), 68% routing. The engine-2 operand select feeds the MAC adder tree in the same cycle.
- **Synthesis cost.** The run took 2 h 50 min wall clock and peaked at 39.8 GB. Cross-Boundary/Area Optimization alone took about 2 h 10 min. Two audio runs in parallel with the other jobs were OOM-killed (exit 137) on the 62 GB server. Every earlier P=8/P=16 attempt ran with a 10–40 min bound, which is why none of them produced a report.

## 2. Why: the memory coding style

| Array (audioCNN.sv) | How it is read | What Vivado builds |
|---|---|---|
| `input_mem` (l.42), byte-wide, written 8 lanes per cycle | `K_PAR`=16 async reads per cycle (l.276) | `Synth 8-4767`: **registers** (multi-write, byte-indexed) |
| `stage0_mem`, `stage4_mem` (l.43–44), `(* ram_style="distributed" *)` | 16 async reads per cycle (l.290, l.308) | LUTRAM **replicated once per read port** |
| `mid_a/b`, `fmap_a/b` (l.47–50) | async, several ports | LUTRAM |
| Weight ROMs `weights[]` (l.137), `rom_style="block"` | `always_comb`, P×K_PAR = **128 reads per cycle** (l.145–156) | Cannot be block RAM (asynchronous, 128 ports), so it becomes LUT ROM + muxes |
| `layer_weights`, `layer_bias`, `mac_weights`, `mac_operands`, `selected_bias` (l.122–123, l.317–318) | 3-D packed arrays | `Synth 8-10225` "potential runtime issue for 3D-RAM" |
| `gap` (l.52) | indexed by pooling | `Synth 8-4767`: registers |

**Sanity check on the LUTRAM count.** A distributed RAM costs about ⌈depth/64⌉ × width LUTs per read port. `stage0_mem` is 3 slots × 125 × 8 words deep and 64 bits wide: ⌈3000/64⌉ × 64 = 3,008 LUTs per port, so about 48k for 16 ports. `stage4_mem` is the same size. Their sum (about 96k) has the same order as the measured 88,672 LUTRAM. Read-port replication explains the LUTRAM, and the asynchronous weight reads explain most of the logic LUTs and F7/F8 muxes.

Why LeNet is different: LeNet's weights go through `bram.sv` with synchronous reads, so it uses 25 BRAM tiles and only 15.7k LUTs. Audio reuses LeNet's MAC tree, but not its memory style.

## 3. What now differs from the slides / docs

| Where | Claim | Reality for current DS-CNN-S |
|---|---|---|
| `presentation/slides.tex` (results slide), report Table 4 | DS-CNN-S "0.50 ms at 100 MHz" | The cycle count (50,162) is correct, but audio does not close 100 MHz. At 84 MHz: **0.60 ms** first result, 0.216 ms per streamed result (18,178 cycles) |
| `arjav_ppt/unified_top_presentation.md` | "audio 88.2 MHz" at P=8 | That figure is the **retired two-conv AudioCNN** (`system_verilog/BENCHMARKS.md` l.191: 7,694 LUT, 73.5 BRAM). It is not DS-CNN-S |
| `arjav_ppt/unified_top_presentation.md` | Full unified top 423,405 LUT / 525.5 BRAM / 4,630 DSP | Older full-top run (baseline transformers, earlier audio). Current module-sum estimate: 560,314 / 313 / 872 |
| `arjav_ppt/softmax_presentation.md` | "final Audio build ... 183 MHz" | Not reproducible for DS-CNN-S at P=8, K=16 (84 MHz). Probably the retired model or a small-P point |
| `system_verilog/AUDIO_README.md` "Synthesis status" | P=8, K=16 "no measured clock speed / resource count" | Now measured (table above) |
| Report §8 | — | Already updated: audio row, totals, and "unified design limited to about 84 MHz post-synthesis" |

The slide statements about the architecture (three engines, shared MAC tree, three slots, bit-exact results, 91.27% INT8 accuracy) are unaffected. Only resource and clock claims are affected.

## 4. Options

### A. Keep the RTL; report what we measured (current state, no extra work)
- The report already shows the measured row, the 84 MHz limit, and where the area goes.
- Optional: relabel the "At 100 MHz" column for DS-CNN-S, or add "(84 MHz post-synth: 0.60 ms)".
- Optional: correct the stale numbers in `arjav_ppt/*` and `AUDIO_README.md` (section 3).
- Risk: an examiner may ask why audio is 70% of the area while LeNet is 4%. Answer: async multi-port reads mean LUTRAM/LUT ROM instead of BRAM, as in section 2.

### B. Timing-only fix: one pipeline register before the MAC tree
- Register `mac_operands` / `mac_weights` / `selected_bias` (l.317–318) before `mac_tree_array`, which cuts the 57-level path.
- Cost: +1 cycle per output group. That is the same kind of cost as the registered-MAC reuse, roughly +1–2% cycles.
- Likely result: closes 100 MHz. Area stays about the same.
- Needs: the 4-clip trained sweep, `run_unified_cnn_stream.sh`, and one audio re-synth (about 3 h, alone on the server).

### C. Real fix: move memories to BRAM (large area win, most work)
1. **Weight ROMs.** Make reads synchronous and bank them by `k` (K_PAR banks of P×8 bits, one address per bank per cycle), the same pattern as LeNet's `bram.sv`. 22,604 weights is about 22 KB, so a handful of BRAM36 tiles. This removes most of the logic LUTs and F7/F8 muxes.
2. **Pointwise feature reads.** 16 consecutive channels span only 2–3 P-wide words (`POINT_WORDS`), so 2–3 synchronous BRAM ports are enough.
3. **Depthwise reads (3×3 window).** Use a line buffer (as in LeNet) or bank by position, instead of 16 random reads.
4. **`input_mem`.** Make it word-wide (one P×8 write per cycle, not 8 byte writes), so it infers RAM, not registers.
- Every read gains one cycle of latency, so the term generators and valid pipeline must shift by one.
- Expected: tens of thousands of LUTs instead of about 395k, some BRAM tiles, and synthesis in minutes rather than hours. All of this is unmeasured until re-synthesised.
- Needs: RTL rework in Harit's module, full re-verification (4-clip trained, synthetic, stall/reset regressions, unified stream), and re-synthesis.

### D. Cheaper area reduction: lower K_PAR (16 → 4)
- LUTRAM copies and weight-read muxes scale roughly with K_PAR, so expect about 4× less memory LUT.
- Cost: throughput. Historical sweep: K=4 gave 104,311 first / 46,311 interval vs 41,159 / 18,159 at K=16, so about 2.5× slower.
- It needs no RTL change (parameter only), but it contradicts the "K=16 selected" story in the slides. It also needs a re-synth and a re-run of the cycle sweep for the registered-MAC RTL.

### E. Extrapolate instead of re-synthesising after B/C/D
If a 3 h re-synth is not possible after a change:
- Keep the measured parts: MAC lanes about 4.2k LUT, pool 4.2k LUT, control and FFs from the current run.
- Re-estimate memories with the formula from section 2: LUTRAM = ⌈depth/64⌉ × width × read ports. For BRAM, count tiles as ⌈bits/36 Kb⌉ per bank, rounded up per port pair.
- Label the row "extrapolated" and give the calculation, as Project_Details asks.
- The earlier measured P=1/K=1 point (18,437 LUT, 2,457 FF, 0 BRAM, +1.976 ns WNS) is a second anchor. It is not a substitute for the P=8 measurement, because cost does not scale linearly with P×K_PAR here.

## 5. Recommendation

- **For the submission:** use **A** (already in the report). Add the 84 MHz note to the results table, and fix the stale slide/notes numbers so the viva doesn't contradict the report.
- **If there is a day left:** do **B**. It is small, low-risk, and probably brings the whole NPU back to 100 MHz.
- **C** is the proper fix and the best viva answer ("we know why, and here is the BRAM layout"), but it is a multi-day RTL plus verification task.
- Do not start any re-synthesis without agreeing on it first. Each audio run occupies the server for about 3 h and about 40 GB.
