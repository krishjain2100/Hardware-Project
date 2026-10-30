# 20-minute waveform demo guide

The printable instructor-format scenario list is
[DEMO_SCENARIOS_SHEET.md](DEMO_SCENARIOS_SHEET.md).

The waveform is the primary evidence. Every trace below comes from a self-checking
SystemVerilog testbench; the accompanying `PASS` line confirms the checks
listed for that scenario. Use GTKWave's **Zoom Full**, then zoom near a
`result_valid` or `ap_done` edge. Show buses in decimal and logits in **signed**
decimal. Do not infer real FPGA time from the 10 ns simulation clock.

## Prepare and open the traces

Run every command in this table from the **repository root**. Commands that
need `system_verilog/` as their working directory use a subshell, so your
terminal stays at the root afterward. The `.fst` files are ignored build
artifacts; the `.gtkw` layouts are checked in. `run_bert_top.sh` defaults to
`P=16` (its sixth positional argument changes P).

| Segment | Generate | Open in GTKWave |
|---|---|---|
| MLP (2 min) | `(cd system_verilog && PYTHON=../.venv/bin/python sh demo/run_demo.sh mlp_net)` | `(cd system_verilog && gtkwave demo/waves/mlp_net_p16.fst demo/gtkw/mlp_net_overview.gtkw)`; logits: `(cd system_verilog && gtkwave demo/waves/mlp_net_p16.fst demo/gtkw/mlp_net_result.gtkw)` |
| LeNet digits (3 min) | `(cd system_verilog && PYTHON=../.venv/bin/python sh demo/run_demo.sh lenet_pipeline)` | `(cd system_verilog && gtkwave demo/waves/lenet_pipeline_p8.fst demo/gtkw/lenet_pipeline.gtkw)`; logits: `(cd system_verilog && gtkwave demo/waves/lenet_pipeline_p8.fst demo/gtkw/lenet_result.gtkw)` |
| Audio keywords (2 min) | `WAVE=1 bash system_verilog/run_audio_throughput_sweep.sh` | `(cd system_verilog && gtkwave out/audio_throughput_sweep/p8_k16_slots3/stream.fst demo/gtkw/audio_stream.gtkw)` |
| BERT sentiment (2 min) | `WAVE=1 PYTHON=../.venv/bin/python bash system_verilog/run_bert_top.sh` | `(cd system_verilog && gtkwave demo/waves/bert.fst demo/gtkw/bert.gtkw)` |
| GPT continuation (2 min) | `WAVE=1 bash system_verilog/run_gpt_top.sh` | `(cd system_verilog && gtkwave demo/waves/gpt.fst demo/gtkw/gpt.gtkw)` |
| LeNet P/K optimization (3 min) | `bash system_verilog/demo/run_lenet_wave_sweep.sh` | Example: `(cd system_verilog && gtkwave out/lenet_wave_sweep/p8_k5_8_3_s3_m2_n4_stall0_reset0_pack1_wsmall/stream.fst demo/gtkw/lenet_sweep.gtkw)`; replace the configuration directory for other runs |
| Unified accelerator top (optional, up to 4 min) | `WAVE=1 bash system_verilog/run_unified_accelerator.sh all` | `(cd system_verilog && gtkwave demo/waves/unified_all_p8.fst demo/gtkw/unified_all.gtkw)` |

Scenarios 1–6 take 14 minutes. Allow one minute for the architecture
introduction and one minute for the closing summary. Show the unified top
only if time remains; skip it when the core demo needs the remaining slot.
`run_demo.sh` creates vectors before running. Its MLP model
needs the official FashionMNIST IDX files in
`verilog/MLP/data/FashionMNIST/raw/`; the direct IDX loader in
`python/weight_gen/export_mlp_tables.py` avoids a `torchvision` dependency.
On a fresh machine, run `bash system_verilog/demo/download_fashion_mnist.sh`
to download and checksum the four official dataset files first. If
`mem/mlp/mlp_fp32.pt` is absent, it trains the documented 20-epoch model
before producing vectors, so **prepare this trace well before the demo**.
The generator writes `mem/demo/mlp_quant.env`; the demo runner passes those
calibrated multipliers and shifts into the MLP instance so the RTL and Python
reference use exactly the same integer model.
The audio runner requires the local trained DS-CNN-S checkpoint and Speech
Commands clips. BERT and GPT require their exported ROMs.

## What to say while the waveforms are on screen

### 1. FashionMNIST MLP

Point to `start`, then the nonoverlapping `l0_busy`, `l1_busy`, and `l2_busy`
intervals: the same engine processes FC1, FC2, and FC3 in order. At
`result_valid`, `pred_class`, `golden_pred`, and `true_label` agree, `correct`
is high, and `h1_bad`, `h2_bad`, and `logit_bad` remain zero. In the result
view, the ten signed logits show that the chosen class is the largest logit.
The `PASS` line in `demo/logs/mlp_net_p16.log` checks all four images.

### 2. MNIST LeNet

This is the **three-slot** pipeline run. `c1_c2_overlap=1` first shows Conv2
working on image 0 while Conv1 is still producing its pooled rows. Later,
`cross_image_overlap=1` identifies cycles where Conv1 works on a newer image
while Conv2 works on an earlier image; read `c1_img` and `c2_img` beside the
busy signals to name them. Conv2's `busy` goes high soon after its `start`,
even while its input reader waits. Watch `p1_we` and `p1_committed` first;
`c2_read_issue` remains low until a committed Pool1 row is available, and
`c2_mac_issue` follows once its line-buffer window is ready. The one-cycle
start gap does not mean Pool1 finished in one cycle. In `lenet_streaming.gtkw`,
`p1_committed` advances before Conv1 finishes the whole image.

For image 0 in the generated trace, Conv1 becomes busy at about cycle 134.5
and Conv2 at 135.5. The first Pool1 row is written at 433.5; Conv2 issues
its first row read at 434.5 and its first MAC at 1629.5. Thus Conv2 is
registered as busy long before it has enough pooled data to calculate its
first output. These timestamps are simulation events, not FPGA timing.
The tail runs Conv3, FC1, FC2.

`input_ready` means a free input slot, so it is a **host admission signal**,
not an image-completion pulse. For output timing, use `result_valid` and
`result_id`. `first_latency_cycles` is the time from image 0's accepted
`start` to its first result. `result_gap_cycles` is the distance between
successive results; it becomes 4,176 cycles in this three-slot schedule.
At each result, `pred` equals `golden_pred` and the label, and `correct` is
high. The checker counters (`p1_bad`, `p2_bad`, `c3_bad`, `fc1_bad`,
`logit_bad`) stay zero. The result view exposes all ten signed logits.

The older `lenet` command keeps two slots for the original screenshots. Its
four-image result gaps include a 5,104-cycle bubble because the third image
waits for a slot; use `lenet_pipeline` to demonstrate sustained throughput.

### 3. Audio DS-CNN-S

At `start && input_ready`, a clip is admitted. The three `dut.stage` traces
and `stage_done` show separate compute engines, with overlap on different
clips. `result_valid` presents `result_id` and `pred_class`; asserting
`result_ready` releases the slot. The testbench checks every final feature,
pooled value, logit, and class against its integer reference. Read the four
`RESULT` lines and final `PASS audio stream` in the same run's
`simulation.log` to name the clips and classes. These cycles describe
simulation throughput; there is no completed full-width audio FPGA timing
report.

### 4. BERT SST-2

`fsm_state`, `embed_busy`, `enc_busy`, and `cls_busy` show embedding, two
encoder passes, and classification. `enc_layer_id` distinguishes the passes;
`enc_is_last_layer` marks the second pass, which only needs the `[CLS]` row.
At `ap_done`, compare the two signed logits and show `prediction` selecting
the larger. Use the testbench's `PASS` line for the bit-exact Python check.

### 5. GPT TinyStories

Show `kv_cache_en=1`, then `cur_pos_out` advancing as tokens are generated.
`dec_layer_id` identifies the folded transformer layer, and `lm_busy` /
`lm_done` mark the vocabulary projection. `last_gen_token` changes and
`gen_tokens_count` grows after each decode step. At `ap_done`, read the
generated token IDs and `PASS` check in the simulation log. The waveform
shows token timing; the log turns token IDs into text.

### 6. LeNet optimization: change P, then K_PAR

All five runs use four images, three slots, the same deterministic integer
test input, and **separately packed weight ROMs** for each configuration.
Each `PASS stream` line means all Pool1/Pool2 rows, final logits, prediction,
ordering, and stream drain passed. Never apply one run's ROM file to another
`P` or `K_PAR` setting.

First open `P=4, K=8/8/8`, then `P=8, K=8/8/8`, then `P=16, K=8/8/8`.
At each `result_valid` rising edge, read `ticks`; subtract successive values
to obtain the completion interval. Keep `result_id` and `c1_busy` visible.
The first image latency shrinks as P widens, but the P=8 to P=16 completion
interval stops improving when Conv1's reduction service rate dominates.

Next hold `P=8` and open `K=8/8/8`, `5/8/3`, and `5/8/2`. The first two
reduction choices can sustain the same image interval, while `5/8/2`
slows the tail enough to make the interval longer. A lower `K_PAR` may save
hardware resources, but **the waveform alone does not prove area savings**.
If discussing LUT/BRAM or timing, use the matching full-top Vivado report in
`LENET_BENCHMARK.md` or `README_LENET_STREAMING.md` and state its exact source
revision and configuration. The sweep itself is an RTL cycle comparison.

The sweep prints `first`, `interval_mean`, `interval_min`, and `interval_max`
and stores one `simulation.log` and `stream.fst` per configuration under
`out/lenet_wave_sweep/`. For a fair visual comparison, use the same GTKWave
zoom scale and cursor measurement for each pair.

Measured in the four-image self-checking sweep (functional RTL cycles):

| P | Conv1/Conv2/Conv3 `K_PAR` | First image | Mean result interval |
|---:|:---:|---:|---:|
| 4 | 8/8/8 | 15,303 | 8,209 |
| 8 | 8/8/8 | 7,873 | 4,176 |
| 16 | 8/8/8 | 5,570 | 4,176 |
| 8 | 5/8/3 | 9,148 | 4,176 |
| 8 | 5/8/2 | 10,123 | 4,581 |

### 7. Optional: unified accelerator top, all five workloads

Prepare the command in the table before the demo. Show its saved wrapper trace
only if time remains after scenarios 1–6.
`model_sel` selects MLP/FashionMNIST (`000`), LeNet/MNIST-shaped deterministic
validation input (`001`), DS-CNN-S/Speech Commands V1 (`010`),
BERT/SST-2 (`011`), and GPT/TinyStories (`100`) in sequence. `active_model`
and the five engine `busy` signals show the shared public top dispatching
one workload at a time; `done`, `pred_class`, and `gen_tokens_count` show
results. The testbench resets between workloads. Use the runner's final
`ALL ACCELERATOR WORKLOADS PASSED` banner alongside the waveform. Its checks
are workload-specific: MLP class, selected LeNet logits, all audio logits,
both BERT logits, and selected GPT token IDs. The runner repacks BERT and GPT
ROMs for the wrapper's default `P=8`. The waveform is a functional simulation trace of
one unified RTL top, not a post-synthesis or on-board measurement.
