# LeNet and AudioCNN demo rehearsal

Use this order for each model: **task → network → one computation → complete result → optimization evidence**. Aim for 6–8 minutes per model. Explain one zoomed region at a time; do not try to narrate every changing wire.

This guide follows the current **submission** RTL and case 1 inputs. Audio is the 12-class **DS-CNN-S**, not the retired 40×100, two-convolution AudioCNN. Existing development-demo notes sometimes describe stronger reference checks than the submission demo performs.

Preparation run: both submission demos completed. All 40 LeNet logits and all 48 audio logits matched separately computed local Python outputs. LeNet produced 7, 2, 1, 0 with first latency 9,149 and all result gaps 4,176 cycles. Audio produced yes, no, on, off with first latency 50,161 and all result gaps 22,161 cycles; its overlap counter reached 26,666. Pipeline traces and the three focused LeNet traces in section 4 are already generated under `testing/results/`. These are functional simulation results.

## 1. The explanation pattern to memorize

For any signal, answer four things:

1. **What is it?** Data, address, control, or testbench measurement?
2. **When does it change?** On a clock edge, a write, a state transition, or combinationally?
3. **Why now?** Which prerequisite became true?
4. **What does it prove?** A computation completed, data became safe to read, an image advanced, or the host accepted a result?

Example: “`p1_committed` counts Pool1 words that have been written. It advances after a valid pool write. Conv2 uses it to avoid reading unwritten data. This permits Conv2 to start consuming the map before Conv1 finishes the image.”

Most state updates happen on the rising clock edge. Testbench inputs are generally driven on falling edges to avoid races. Combinational outputs can settle after a register changes. A pipeline means a request and its result need not appear in the same cycle.

## 2. LeNet: explain the model first

Say:

> “This recognizes handwritten digits from zero to nine. We pad a 28×28 grayscale image to 32×32 and scale pixels to 0–15. Convolutions learn local patterns, pooling reduces spatial size, and the fully connected layers combine the features into ten scores. The largest score selects the digit.”

| Step | Operation | Output shape |
|---|---|---|
| Input | Padded MNIST image | 32×32×1 |
| Conv1 | 6 filters, 5×5, valid convolution, ReLU | 28×28×6 |
| Pool1 | 2×2 max pool, stride 2 | 14×14×6 |
| Conv2 | 16 filters, 5×5 across 6 channels, ReLU | 10×10×16 |
| Pool2 | 2×2 max pool, stride 2 | 5×5×16 |
| Conv3 | 120 filters, 5×5 across 16 channels, ReLU | 1×1×120 |
| FC1 | 120 inputs → 84 neurons, ReLU | 84 |
| FC2 | 84 inputs → 10 raw scores | 10 logits |

A convolution output is `bias + sum(input × weight)` over its window and input channels. A filter's weights are reused at different positions. Different filters produce different channels.

Weights and intermediate activations are INT8; accumulators and final logits are signed INT32. Hidden-layer requantization rounds and right-shifts, clamps to the activation range, and applies ReLU. The four hidden shifts here are 0, 2, 4, 3. The final logits can be negative. Softmax is unnecessary for choosing the maximum.

### Screen A: input and whole-image flow

Use `lenet_pipeline.gtkw`, or add these signals in Vivado.

| Point to | What to say |
|---|---|
| `in_group_we`, `start` | “The host writes packed pixel words, then submits the image.” At P=8, 1024 pixels require 128 writes. |
| `input_ready` | “An input slot is available.” It is not a result pulse; another image may be admitted while the accelerator is busy. |
| `allocated` | “These bits show occupied slots.” Three slots allow up to three resident images, and are recycled. |
| `c1_busy`, `c2_busy` | “These engines have work assigned.” Busy includes waiting/setup; it does not mean a multiplication happens every cycle. |
| `c1_img`, `c2_img` | “These identify which image each convolution is processing.” Read IDs only with the corresponding activity signals. |
| `c3_busy`, `fc1_busy`, `fc2_busy` | “The tail processes Conv3, then FC1, then FC2.” |
| `result_valid`, `result_ready` | “The answer is available; the host accepts it on a clock edge with both high.” |

### Screen B: zoom into one Conv1 window

Use `lenet_conv1.gtkw`. Choose a region inside the digit rather than its all-zero border.

> “For this output coordinate, each output channel needs 25 products. `K_PAR=5` computes five terms together, so the kernel-row index walks 0, 1, 2, 3, 4. The six channel accumulators work in parallel using different filters. After the pipeline drains, the completed output becomes valid.”

| Signal | Why it changes / what to inspect |
|---|---|
| `c1_out_y`, `c1_out_x` | Select the output position whose window is being processed. |
| `c1_kernel_row` | Advances through the five kernel rows for that position. |
| `c1_term[0..4].x` | Five input values supplied together from the current window row. |
| `c1_mac_first` | Marks the first accumulated chunk for a new output, replacing the previous output's sum. |
| `c1_lane[n].acc` | Accumulates products for channel n. A constant accumulator can be correct when a chunk sums to zero. |
| `c1_out_we` | Completed convolution output is valid; interpret output data with this qualifier. |

**P versus K:** P controls parallel output lanes; K controls terms reduced together for each output. Here Conv1 physically needs only six output lanes although P=8. The 25 products are reduced over five issue cycles, not necessarily five cycles from initial image submission to output.

Line buffers retain nearby image rows, and the sliding window reuses neighboring pixels. Explain this with the RTL/window behavior; a busy trace alone does not measure external-memory traffic.

### Screen C: ReLU and fused pooling

Use `lenet_pool1.gtkw`.

> “A valid convolution value moves through requantization and ReLU. Negative values become zero. Pooling keeps the maximum of a 2×2 patch, so a pooled result is written only when that patch is complete. The pooled outputs feed the next buffer directly.”

Point to `c1_out_we`, `c1_relu_valid`, `c1_lane[0].conv`, `.relu`, `.pool`, `p1_we`, and `p1_addr`. Compare values at their valid events, allowing for pipeline delay. During an odd output row, each completed pair of columns can produce a pooled output; do not expect a pool write for every convolution output.

**Visible optimization:** pool writes occur as convolution progresses. The RTL connects these stages directly, avoiding a separate full-map pooling pass. A single trace illustrates this design; it does not by itself quantify saved BRAM.

### Screen D: why Conv2 starts early but sometimes waits

Return to the pipeline view.

> “Conv2 can be launched before the full Pool1 map is ready, but it cannot consume an unwritten word. The committed-word watermark controls reads. It then needs enough rows to build a complete convolution window before issuing arithmetic.”

| Signal | Meaning |
|---|---|
| `p1_we` | A pooled word is written. |
| `p1_committed` | Number of safe packed Pool1 words for the active Conv2 slot; not a count of image scanlines. |
| `c2_read_row` | Pool1 RAM word address, despite the word “row” in its name. |
| `c2_read_issue` | Actual request to read an available word. |
| `c2_waiting` | Testbench interpretation of waiting at the producer watermark with no buffered/in-flight data. |
| `c2_working` | Active without that particular wait; still not a MAC enable. |
| `c2_mac_issue` | Actual issue of convolution terms to the arithmetic pipeline. |

At P=8, Pool1 stores 196 words, each holding six channels. Thus a watermark of 14 is fourteen pixel-position words, corresponding to one pooled scanline, not fourteen scanlines.

First show same-image producer/consumer overlap. Then find `cross_image_overlap=1` and different `c1_img`/`c2_img`: Conv1 is processing a newer image while Conv2 handles an older one. Show tail activity overlapping the front end as well.

### Screen E: the final digit

Use `lenet_result.gtkw`.

> “FC2 has ten outputs, arranged as two groups of five physical lanes. The first write fills classes 0–4 and the second fills 5–9. Once all logits are valid, the maximum determines the digit.”

Watch `fc2_we`, `fc2_addr`, `logits_valid` where available, `best_class`, `result_valid`, and all ten signed `logit[n].value` probes. `pred` is testbench readback and may update after the hardware result becomes valid. `result_id` can be assigned earlier when the image enters the tail; do not treat its change as completion.

Case 1, first image:

```text
class:   0   1    2    3     4    5     6    7    8    9
logit: -22  46  194  154  -220  -75  -792  931  -90  119
```

The first group makes class 2 the provisional maximum (194); the second changes it to class 7 (931). That is a useful answer to “why did the prediction change?”: the running maximum had not seen every class yet. The four final predictions are **7, 2, 1, 0**.

### LeNet optimization argument

> “Pipelining improves how often we finish images. It does not make every individual image finish in that same interval. The first result includes pipeline fill; subsequent results overlap their work.”

Measure `first_latency_cycles` and `result_gap_cycles`. The current three-slot trained demo is expected to show roughly 9,149 cycles for the first image and **4,176 cycles between results**. Use the actual run log for the exact counting convention.

The existing separate P/K sweep uses deterministic inputs and matching packed ROMs; it is a hardware configuration comparison, not the trained digit example. Its documented cycle results are:

| P | K1/K2/K3 | First latency | Mean result gap |
|---:|---|---:|---:|
| 4 | 8/8/8 | 15,303 | 8,209 |
| 8 | 8/8/8 | 7,873 | 4,176 |
| 16 | 8/8/8 | 5,570 | 4,176 |
| 8 | 5/8/3 | 9,148 | 4,176 |
| 8 | 5/8/2 | 10,123 | 4,581 |

Explain: widening P eventually stops improving throughput because another stage limits it. Reducing K3 to 3 preserves the interval here; reducing it to 2 makes the tail too slow. These are documented development-sweep results, not measurements from today's submission demo. Use matched traces at equal zoom if presenting the comparison live.

### LeNet P/K sweep demo scenario

Use the separate `submission/06_LeNet_PK_Sweep/HDL/tb/demo/tb_lenet_stream.sv` top. This compares hardware configurations using deterministic test data; it is separate from the trained MNIST recognition demo. Keep `IMAGE_SLOTS=3`, `IMAGES=4`, and `STALLS=0` fixed for the comparisons below.

| Run | P | C1_K_PAR | C2_K_PAR | C3_K_PAR | ROM folder under `06_LeNet_PK_Sweep/HDL/mem/` |
|---|---:|---:|---:|---:|---|
| A | 4 | 8 | 8 | 8 | `p4_k8_8_8` |
| B | 8 | 8 | 8 | 8 | `p8_k8_8_8` |
| C | 16 | 8 | 8 | 8 | `p16_k8_8_8` |
| D | 8 | 5 | 8 | 3 | `p8_k5_8_3` |
| E | 8 | 5 | 8 | 2 | `p8_k5_8_2` |

The launcher sets these testbench parameter overrides before elaboration, without editing the testbench. It also sets `ROM_DIR` to the matching folder for every run: the testbench default stays `p8_k8_8_8` even if P changes. The script explicitly selects the matching P4/P8/P16 input packing. It derives ROOT from its location inside `submission`.

Keep [run_lenet_sweep.tcl](submission/06_LeNet_PK_Sweep/HDL/tb/demo/run_lenet_sweep.tcl) and [lenet_sweep_waves.tcl](submission/06_LeNet_PK_Sweep/HDL/tb/demo/lenet_sweep_waves.tcl) together in the sweep's `HDL/tb/demo` directory on the VM. Open the Vivado project containing the current submission LeNet RTL, shared modules/include path, and `tb_lenet_stream.sv`. Save any current waveform work first: the launcher closes the current simulation.

For all five cases, enter in the Vivado Tcl console:

```tcl
set lenet_sweep_cases {p4_k8_8_8 p8_k8_8_8 p16_k8_8_8 p8_k5_8_3 p8_k5_8_2}
source /home/cs5240045/submission/06_LeNet_PK_Sweep/HDL/tb/demo/run_lenet_sweep.tcl
```

For a first trial, use `set lenet_sweep_cases {p8_k8_8_8}` instead. The launcher compiles and runs each case sequentially, logs the selected signals, saves its WCFG, and closes simulation to finalize the WDB. **No manual WDB-path setting is needed.** It uses `xsim.simulate.wdb` and a custom simulation Tcl script, as documented in [AMD UG900](https://www.amd.com/content/dam/xilinx/support/documents/sw_manuals/xilinx2022_1/ug900-vivado-logic-simulation.pdf). It restores the previous project simulation properties after the sweep.

Outputs go into `HDL/tb/demo/waves/<timestamp>_<process-id>/`, for example:

```text
p4_k8_8_8.wdb       p4_k8_8_8.wcfg
p8_k8_8_8.wdb       p8_k8_8_8.wcfg
p16_k8_8_8.wdb      p16_k8_8_8.wcfg
p8_k5_8_3.wdb       p8_k5_8_3.wcfg
p8_k5_8_2.wdb       p8_k5_8_2.wcfg
```

The console prints the absolute output directory. Before another sweep in the same console, use `unset -nocomplain lenet_sweep_output` to generate a fresh output directory, or set that variable to a new absolute directory yourself. Existing WDB/WCFG files are protected against overwrite. If running only the waveform script manually, it saves `lenet_sweep_flow.wcfg` beside itself and uses the already-launched simulation's WDB destination.

Check the simulation log for errors or `$fatal` failures. A WDB can contain a partial run, so file creation alone is not a correctness pass. After a complete default run, `accepted=received=4`, `busy=0`, `result_valid=0`, and `input_ready=1`. The launch workflow has been checked with Tcl command mocks and the signal paths elaborated with Icarus; it still requires an actual Vivado run on the VM.

**First compare A, B, C: increasing P.** Point to the gaps between successive `result_valid` assertions. The documented gap falls from 8,209 cycles at P4 to 4,176 at P8, but stays 4,176 at P16. More output lanes help until another part of the pipeline sets the completion rate. First-result latency still improves at P16; latency and steady-state throughput are different measurements.

**Then compare B, D, E: reducing convolution parallelism.** B versus D changes both K1 and K3: it shows that the selected smaller configuration retains the documented 4,176-cycle gap, but cannot isolate the effect of either parameter alone. D versus E changes only K3, from 3 to 2. The documented gap grows to 4,581 cycles, indicating that the slower Conv3/tail path now limits throughput. Show the engine activity alongside the result spacing; do not claim a hardware-resource saving from cycle traces alone.

| Waveform signal | How to explain it |
|---|---|
| `min_gap`, `max_gap` | Measured gaps in testbench cycles between observed results. Read after at least two results. `min_gap` initially contains 2147483647 as a sentinel, not a measurement. |
| `first_done`, `accepted_tick[0]` | Subtract to obtain the first image's admission-to-completion latency. `first_done` alone includes input-loading time before admission. |
| `c1_busy`, `c2_busy`, `c3_busy`, `fc1_busy`, `fc2_busy` | Show where work overlaps and which portions become longer across configurations. Busy includes setup/waiting; it is not a product counter. |
| `c1_bank`, `c2_bank`, `c3_bank`, `image_ids` | Identify the clips occupying the engines. Different active slots demonstrate different images in flight. |
| `cross_overlap` | Counts clocks with Conv1 and Conv2 busy on different slots. |
| `allocated`, `max_active` | Show occupied slots and peak occupancy; neither is a compute-engine count. |
| `accepted`, `received` | Both should finish at four in the default demo. |

At the testbench's 10 ns clock, a 4,176-cycle gap is 41.76 microseconds of simulated time. This does not establish achievable FPGA frequency. Use equal time scales for waveform comparisons and report current counter values separately from the older documented table above.

Say:

> “We first widen output parallelism until throughput stops improving. Then we reduce the convolution reduction parallelism while checking whether the result interval stays unchanged. This finds a balanced configuration: increasing hardware everywhere is unnecessary, but reducing the bottleneck too far lowers throughput.”

## 3. AudioCNN: explain the model first

Say:

> “This classifies a one-second audio clip into twelve categories. Python converts the waveform into a 49×10 matrix of MFCC features. The hardware receives those features, not microphone samples. The CNN extracts time-frequency patterns, averages each final feature channel, and produces twelve scores.”

| Step | Operation | Output |
|---|---|---|
| Preprocessing, outside RTL | 16 kHz mono audio; 40 ms frames every 20 ms; 10 MFCC coefficients | 49×10×1 INT8 |
| Initial convolution, stage 0 | 10×4 kernel, stride 2×2, SAME padding, 64 filters | 25×5×64 |
| Four depthwise-separable blocks, stages 1–8 | Each: 3×3 depthwise then 1×1 pointwise, stride 1, SAME padding | 25×5×64 |
| Global average pool, stage 9 | Average each channel over 125 positions | 64 |
| Classifier, stage 10 | 64 → 12 | 12 INT32 logits |

Batch normalization is folded into exported convolution weights/biases. Hidden convolutions apply requantization and ReLU. There is no standalone batch-normalization engine to locate in the waveform.

**Depthwise versus pointwise:** depthwise filters each channel spatially without mixing channels. Pointwise mixes all 64 channels at the same position. A regular 3×3, 64→64 convolution needs 36,864 weights; one depthwise-plus-pointwise pair needs `9×64 + 64×64 = 4,672`, about 7.9× fewer. This is an architectural operation-count comparison, not a measured FPGA speedup.

Classes in order: **yes, no, up, down, left, right, on, off, stop, go, unknown, silence**.

### Screen A: three engines and stage numbers

Use `audio_stream.gtkw`.

| Engine | `dut.stage[e]` values | Work |
|---|---|---|
| 0 | 0 | Initial convolution |
| 1 | 1, 2, 3, 4 | DW1, PW1, DW2, PW2 |
| 2 | 5, 6, 7, 8, 9, 10 | DW3, PW3, DW4, PW4, global average pool, classifier |

> “There are three independently scheduled compute engines. The middle engine reuses its MAC hardware across four layers; the tail reuses its hardware across its layers. Different clips can occupy the three engines together.”

`stage[e]` identifies the layer, **not whether the engine is currently active**. Engine 0 can show stage 0 throughout the run, including idle periods. `stage_done[e]` pulses at the final write of an engine's last assigned layer, not after every depthwise or pointwise layer. Engine boundaries hand off whole feature maps; this audio implementation does not use LeNet's committed-row streaming.

`overlap_cycles` is a testbench counter. It increments when engines 0/1 or engines 1/2 are simultaneously in TERM. It counts qualifying cycles, not MACs, and does not separately count the 0/2-only overlap case. Its increase is stronger activity evidence than merely seeing three static stage numbers.

### Screen B: explain a computation at clock level

For a deeper Vivado demonstration, add `dut.state[1]`, `dut.stage[1]`, `dut.term[1]`, `dut.group[1]`, `dut.pixel[1]`, and optionally `dut.mac_acc[8]` (engine 1 lane 0 at P=8). These are not included in the compact exported audio FST. Add them in Vivado and restart/run the simulation to capture history.

| `state[e]` encoding | Meaning / next event |
|---|---|
| 0 IDLE | Wait for a queued clip at this engine. |
| 1 INIT | Set term index to zero for the next group. |
| 2 TERM | Issue up to K_PAR reduction terms per lane. |
| 3 MAC_WAIT | Drain the registered MAC before reading the final sum. |
| 4 WRITE | Store completed output group; advance group, pixel, or layer. |
| 5 HOLD | Tail retains the result until accepted. |

At P=8, K_PAR=16:

| Operation | Terms per output | TERM cycles per group |
|---|---:|---:|
| Initial convolution | 40 | 3: term = 0, 16, 32 |
| Depthwise | 9 | 1: term = 0; unused terms masked/zeroed |
| Pointwise | 64 | 4: term = 0, 16, 32, 48 |
| Global average pool | 125 | 16: pool processes at most 8 positions/cycle |
| Final FC | 64 | 4 |

Each convolution map has 125 positions and 8 channel groups per position. `group` advances after a WRITE; when group 7 completes, it resets and `pixel` advances. After pixel 124 and its last group, the layer advances. GAP and FC have one output position. Pooling bypasses MAC_WAIT because it uses the separate pooling datapath.

Say:

> “The wait cycle is required because our shared MAC registers partial sums. The last issued products have to reach the accumulator before we store the result. Removing the wait without changing the datapath could write an incomplete sum.”

#### Read state, layer, and slot together

The Vivado labels `engine_0_state`, `engine_1_state`, and `engine_2_state` show three **independent copies of the same FSM**. Each engine has its own control registers and MAC lanes. One engine can be in TERM while another is in WRITE or IDLE.

- **State:** what the engine is doing this cycle, such as issuing arithmetic or storing an output.
- **Layer:** which network operation it is performing, such as layer 2 = PW1.
- **Slot:** which stored clip owns that work. `sample_ids[slot]` gives its clip ID.

For example, `engine_1_state=TERM`, `engine_1_layer=2`, `engine_1_slot=1` means “engine 1 is issuing pointwise-convolution products for the clip in slot 1.” Layer and slot registers can retain old values during IDLE; they do not prove activity on their own.

#### What each FSM state actually does

| State | What happens | Why / when it leaves |
|---|---|---|
| **IDLE (0)** | Checks the pending bit for the slot at its scheduling cursor. It issues no new MAC work. | When that slot has work, the engine captures its slot number, clears its pending bit, advances the scheduling cursor, and enters INIT at its first assigned layer, pixel 0, group 0. Engine 0 receives work from `start`; engines 1 and 2 receive work after the previous engine finishes its entire assigned map sequence. |
| **INIT (1)** | Sets the reduction-term index to zero for a new output group. | Always moves to TERM on the next rising edge. INIT does not explicitly clear the MAC accumulator: the first TERM issue marks the new sum with `first`, which replaces the old accumulated value when that issue reaches the accumulator. |
| **TERM (2)** | Supplies the next chunk of operands and weights. For convolution/FC, each of P lanes issues up to K_PAR products per cycle. | Advances the term index until the final chunk has been issued. Then goes to MAC_WAIT. Layer 9 instead feeds the pooling datapath and goes directly to WRITE after its final chunk. |
| **MAC_WAIT (3)** | Issues no new products. The last registered partial sum reaches the accumulator. | Always moves to WRITE on the next rising edge. This one-cycle drain is required by the registered MAC implementation. |
| **WRITE (4)** | Stores the completed group. Hidden convolution results are requantized and passed through ReLU; GAP stores pooled features; FC stores signed, bias-added logits. | Chooses the next group, pixel, or layer. If the engine has finished all its assigned layers, engines 0/1 return to IDLE; engine 2 enters HOLD. |
| **HOLD (5)** | Engine 2 exposes the completed result: `result_valid=1`. It retains the logits while waiting for acceptance. | In this demo, a rising edge with `result_ready=1` returns engine 2 to IDLE and frees the retiring slot. Engines 0/1 do not use HOLD. |

Reset returns all three FSMs to IDLE. The repeated computation path is:

```text
IDLE → INIT → TERM (one or more cycles) → MAC_WAIT → WRITE
          ↑                                          │
          └──── more groups, pixels, or layers ────────┘

Final WRITE of engine 0/1 → IDLE + handoff to next engine
Final WRITE of engine 2   → HOLD → result accepted → IDLE
Layer 9 exception:         TERM → WRITE (no MAC_WAIT)
```

#### Follow one pointwise output group in the waveform

With P=8 and K_PAR=16, one pointwise output group produces eight output channels at one pixel. Each output channel needs 64 products:

```text
State:  INIT | TERM | TERM | TERM | TERM | MAC_WAIT | WRITE
term: reset |   0  |  16  |  32  |  48  |    48    |  48
Work: setup | issue four chunks of 16   | drain    | store
```

This is **seven state cycles per output group**, excluding initial scheduling and result handshakes. The term register stays at 48 after the final issue; it need not reach 64. No new products are issued in MAC_WAIT or WRITE even though that term value remains visible.

After WRITE, the control checks these conditions in order:

1. More output-channel groups? Increment `group`, then INIT.
2. Otherwise, more spatial positions? Reset `group`, increment `pixel`, then INIT.
3. Otherwise, more layers assigned to this engine? Increment `stage`, reset `pixel` and `group`, then INIT.
4. Otherwise, finish this engine's work for the clip: IDLE for engine 0/1, HOLD for engine 2.

For a 64-channel convolution map, that means groups **0–7** at each pixel **0–124**. A single WRITE is only one group, not a whole layer. `stage_done[e]` is asserted during the final WRITE of the engine's **last assigned layer**: layer 0, 4, or 10 respectively.

#### Explain the zoomed-out state rows

The solid-looking green bands contain many short INIT/TERM/MAC_WAIT/WRITE transitions. Zoom into several clocks to distinguish them. Long IDLE regions mean that engine has no next queued clip to process; long HOLD regions mean the final answer is waiting for the host.

Engine 0 can finish its initial-convolution work and become IDLE while engines 1 and 2 continue through their longer layer sequences. That is normal pipeline behavior. To demonstrate overlap, show two engines in TERM at the same time and compare their slots. The engines are working on different clips, not both modifying the same clip's layer simultaneously.

`done` pulses when engine 2 enters HOLD, whereas `result_valid` remains high throughout HOLD. Thus completion and host acceptance are separate events. With output backpressure enabled, the slot is released on acceptance, not merely when arithmetic finishes.

Say:

> “Each engine repeatedly prepares one output group, issues its products, waits for the last partial sum, and writes the answer. It then advances through groups, pixels, and layers. The three engines do this independently for different clips. Only the final engine holds a completed classification until the host accepts it.”

### Screen C: final scores and handshakes

The first clip is “yes”:

```text
class:   0    1     2     3    4     5     6     7    8     9   10    11
logit: 968  169  -500  -213  150  -150  -450  -137  -96  -544   27  -234
```

At `result_valid=1`, class 0 has the maximum score, so `pred_class=0` means “yes.” The four predictions are **0, 1, 6, 7 → yes, no, on, off**.

At P=8 the output read interface exposes two groups: address 0 contains classes 0–7 with mask `11111111`; address 1 contains classes 8–11 with mask `00001111`. Changing `out_group_addr` changes which stored logits the host reads; it does not recompute the CNN. The twelve `rtl_logit_*` probes show the internal logits directly.

`pred_class` is a combinational argmax of the stored logits and can change while they are being filled. Treat it as the answer only at `result_valid`. `result_ready` acknowledges that result and lets the slot be reused. `received` counts host-consumed results; `busy` remains high while any slot is allocated.

### Audio optimization argument

| Optimization | Concrete explanation / evidence |
|---|---|
| Depthwise separable model | DW spatial filtering and PW channel mixing are separate stages; fewer operations than equivalent dense convolutions. |
| P output lanes | Eight channels computed together; 64 channels require eight groups. |
| K reduction parallelism | Pointwise term index jumps by 16; 64 products take four issue cycles per lane. |
| Three-engine pipeline | `overlap_cycles` increases; later results arrive closer together than the first-result latency. |
| Reuse within engines | The same engine changes `stage` and operates on successive layers rather than instantiating a separate engine for each layer. |
| Global average pooling | Stage 9 reduces 125 positions/channel to 64 features before the small classifier. |

The current registered-MAC development run reports **50,161 first-result cycles** and **22,161 cycles between results** at P8/K16/three slots. Read the submission run log for its actual measurements. The earlier 41,159 / 18,159 numbers belong to the older combinational MAC. Do not claim the MAC reuse itself reduced cycles: it added a drain cycle per convolution/FC output group. Resource/timing benefits require synthesis evidence.

## 4. Run and open the demo

All commands below start at the repository root. No training or dataset download is needed for the bundled submission cases.

```bash
# Main traces, default case 1.
bash testing/scripts/run.sh demo 2
bash testing/scripts/run.sh demo 3

gtkwave testing/results/02_LeNet_MNIST/demo/default/wave.fst system_verilog/demo/gtkw/lenet_pipeline.gtkw
gtkwave testing/results/03_DSCNN_SpeechCommands/demo/default/wave.fst system_verilog/demo/gtkw/audio_stream.gtkw

# Separate LeNet views; distinct directories retain every trace.
OUTPUT_DIR="$PWD/testing/results/demo_lenet_result" VIEW=result bash testing/scripts/run.sh demo 2
OUTPUT_DIR="$PWD/testing/results/demo_lenet_conv1" VIEW=conv1 bash testing/scripts/run.sh demo 2
OUTPUT_DIR="$PWD/testing/results/demo_lenet_pool1" VIEW=pool1 bash testing/scripts/run.sh demo 2

gtkwave testing/results/demo_lenet_result/02_LeNet_MNIST/demo/default/wave.fst system_verilog/demo/gtkw/lenet_result.gtkw
gtkwave testing/results/demo_lenet_conv1/02_LeNet_MNIST/demo/default/wave.fst system_verilog/demo/gtkw/lenet_conv1.gtkw
gtkwave testing/results/demo_lenet_pool1/02_LeNet_MNIST/demo/default/wave.fst system_verilog/demo/gtkw/lenet_pool1.gtkw

# Independently compute the same bundled inputs locally.
.venv/bin/python submission/02_LeNet_MNIST/Python/inference.py --case 1
.venv/bin/python submission/03_DSCNN_SpeechCommands/Python/inference.py --case 1
```

For Vivado setup and paths use [testing/README.md](testing/README.md). Select `tb_demo_lenet` or `tb_audio_stream` as the simulation top. Add selected signals before Restart → Run All. Save a waveform configuration for each view. Show signed data/logits in signed decimal, masks in binary, and indices in unsigned decimal. Zoom Full for pipeline flow, then zoom into a few clocks for arithmetic. The testbench clock period is 10 ns; cursor difference divided by 10 ns gives cycles, not a verified FPGA operating frequency.

## 5. Questions you should be ready to answer

**Why is this wire changing while valid is low?** It can be a provisional value, old value, or combinational response. The interface only promises meaningful results with its valid/write qualifier.

**Why is this signal X/red?** It may be uninitialized storage before its first write. Check reset and validity. An unknown on a valid result needs investigation; do not dismiss that as normal.

**Why is the accumulator unchanged?** Input/weights may be zero, products may cancel, or no new MAC result may arrive that cycle. Read enable, term index, and pipeline latency together. Constant data alone does not prove zero skipping; these CNN demos do not demonstrate sparse skipping.

**Why does Conv2 say busy while it waits?** Busy tracks an assigned operation. Data readiness controls reads and MAC issue separately.

**Why not increase P and K indefinitely?** More multipliers, wider weight/data access, and routing cost; stages can become limited by another engine or memory supply. The slowest stage limits sustained throughput.

**Three slots means only three images?** No. It bounds in-flight storage. Consumed results release slots for an arbitrarily long ordered stream.

**What happens if the host does not accept a result?** With backpressure enabled, the output holds; occupied slots eventually prevent new admissions. The normal trace acknowledges quickly, so a long stall is not demonstrated by that trace.

**Does PASS prove Python equivalence?** In the submission demos, no. LeNet checks pooled-address order, result order/count and label correctness; audio checks ordering, argmax consistency, pipeline overlap and drain. LeNet's retained `c3_bad`, `fc1_bad`, and `logit_bad` counters are not numerical-reference comparisons here. Compare every printed logit with local Python, or use the optional external-reference correctness workflow in testing/README.md. A correct class alone is weaker than matching every logit.

**Does matching four examples establish accuracy?** No. It validates those examples. Dataset accuracy is a separate evaluation; functional RTL equivalence and model accuracy answer different questions.

**Can the waveform prove lower FPGA area or higher MHz?** It proves functional sequencing and cycle counts. Area and achievable clock need matching synthesis/timing reports. Simulation's chosen clock is not timing closure.

## 6. Basic viva Q&A: input, parameters, and implementation

### “How are you taking the input?”

**Short answer:** “For this simulation, the testbench reads preprocessed input values from a HEX file using `$readmemh`. It sends them to the accelerator through an addressed, packed input port. The accelerator stores them, then starts inference when the testbench asserts `start`.”

The complete path is:

```text
image / WAV → Python preprocessing → packed input HEX
            → testbench array → input write signals → DUT input memory
            → inference → logits → predicted class
```

The DUT is the **design under test**, meaning the actual accelerator RTL. The testbench plays the role of the external host. File loading, driving the clock, and printing results are simulation support, not a camera or microphone interface implemented in the accelerator.

### “Exactly what goes into LeNet?”

“A 28×28 grayscale digit is padded with two zero pixels on each side to make 32×32. Pixel intensities are quantized to 0–15 and stored in 8-bit lanes. There are 1,024 input values per image. At P=8 we send eight pixels per clocked write, so one image requires 128 writes.”

The supplied input is `submission/inputs/lenet/case_1.hex`. It contains four packed images, not PNG file bytes. The image is traversed in row-major order. Address g carries flattened pixels `8g` through `8g+7`.

### “Exactly what goes into AudioCNN? Is it raw sound?”

“The input to RTL is a 49×10 MFCC feature matrix, not raw audio. Python takes a one-second, 16 kHz mono clip and extracts ten coefficients per frame using 40 ms windows spaced 20 ms apart. That produces 49 frames and 490 signed INT8 feature values.”

At P=8, `ceil(490/8)=62` packed words are sent. The last word has two real coefficients and six padding lanes. The audio RTL checks the input index against 490, so those extra lanes do not become input features. The supplied batch is `submission/inputs/audio/case_1.hex`.

MFCC means **mel-frequency cepstral coefficients**: a compact representation of a short frame's spectral shape. Here the two input axes are time frame and coefficient index. Feature extraction is outside the hardware inference timing.

### “Which signals send one input word?”

| Signal | Spoken explanation |
|---|---|
| `in_group_data` | “The packed input values: eight 8-bit lanes, so 64 data bits at P=8.” |
| `in_group_addr` | “The destination word index within the next input image or clip.” |
| `in_group_we` | “Write enable: store this word on the rising clock edge when input is ready.” |
| `input_ready` | “The next input slot is available for loading.” |
| `in_group_mask` | “Lane mask on the interface. Audio uses it to gate lane writes. LeNet's input RAM writes whole words, so I supply complete words.” |
| `start` | “Submit the fully loaded sample for computation.” |

**Sequence:** wait for readiness → write all words → deassert write enable → pulse `start` for one cycle → wait for the result while other slots may accept more inputs.

### “Does start send the image? Can you start after the first pixel?”

“No. The write port loads the image. `start` submits the complete input already stored in the slot. This demo loads all words before asserting start.”

LeNet's early Conv2 consumption happens **inside** inference, between convolution stages. It does not mean this host interface starts Conv1 after receiving only one input pixel.

### “How is HEX packed? Is it decimal or floating point?”

“HEX is the text representation used to initialize binary words. It is not a different numerical precision. Each input line represents a packed 64-bit word at P=8. Lane 0 occupies bits 7:0, the least significant byte; lane 7 occupies bits 63:56.”

For example, lane values `[1,2,3,4,5,6,7,8]` pack as `0807060504030201`. An INT8 byte `FF` means −1 when interpreted as signed two's complement. A 32-bit logit `FFFFFFFF` means −1. Use signed decimal in the viewer for weights, audio features, accumulators, and logits.

### “What parameters are you using?”

Start by distinguishing **learned model parameters** from **hardware configuration parameters**:

> “The weights and biases are learned model parameters. P, K_PAR, slot count, and quantization shifts configure the hardware implementation. P and K are selected before simulation/synthesis; they are not runtime input signals.”

| Setting | LeNet demo | Audio demo |
|---|---|---|
| Input shape | 32×32×1 | 49×10×1 |
| Output classes | 10 | 12 |
| P, maximum output parallelism | 8; some layers trim physical lanes | 8 |
| Reduction parallelism | Conv1/2/3 K = 5/8/3 | K_PAR = 16 |
| Resident slots | 3 | 3 |
| Weights / activation storage | INT8 | INT8 |
| Bias / accumulator / logit width | INT32 | INT32 |
| Hidden-layer right shifts | 0, 2, 4, 3 | 10, 6, 7, 6, 7, 6, 7, 6, 7 |
| Output backpressure | Enabled by testbench | Enabled by testbench |
| Number of demo inputs | 4 images | 4 clips |

`NUM_IMG=4` / `IMAGES=4` is the **testbench workload size**, not a four-input limit of the accelerator. `ROOT`, `ROM` / `ROM_DIR`, and `INPUT_FILE` locate simulation files; they are not learned quantities. The table describes the elaborated demo instances, which can override a module's default parameters.

### “What is P? Is P=8 eight images at once?”

“P is output-lane parallelism, not image count. The MAC hardware can work on multiple output channels or neurons together. For an audio layer with 64 output channels, P=8 divides them into eight groups. The three slots separately control how many samples can be in flight.”

For LeNet, physical lane trimming means P=8 does not force every layer to use eight lanes: Conv1 uses six, and FC2 uses two groups of five internally. The external host port still has eight lanes.

### “What is K_PAR? Is it the kernel size?”

“K_PAR is the number of reduction terms processed together per output lane. It is not the spatial kernel dimension. For example, a 5×5 single-channel kernel has 25 terms; Conv1 K_PAR=5 handles five terms per issue cycle. Audio's 1×1 pointwise convolution still has 64 terms because it reduces across 64 input channels.”

Changing K_PAR changes the schedule and parallel arithmetic, not the mathematical kernel shape. The LeNet implementation processes kernel-row chunks, so use its actual row schedule rather than assuming every layer takes exactly `ceil(total_terms/K_PAR)` issue cycles.

### “Where do weights and biases come from? Are you training in hardware?”

“Training is done offline in Python. We export quantized weights and biases into memory files. The RTL initializes its weight/bias memories from those files and performs inference. There is no backpropagation or weight update in this demo.”

LeNet's supplied files are under `submission/02_LeNet_MNIST/HDL/mem/p8_k5_8_3/`; audio's are under `submission/03_DSCNN_SpeechCommands/HDL/mem/p8/`. They are separate from input files. Weights stay the same when we select a different input case.

### “How many learned parameters are there?”

“This LeNet has 61,706 weights and biases in total. Audio has 22,016 convolution/classifier weights, plus 588 exported biases, giving 22,604 scalar values in its folded inference model.”

LeNet's count is `(25+1)×6 + (150+1)×16 + (400+1)×120 + (120+1)×84 + (84+1)×10`. Audio's weight count is `40×64 + 4×(9×64 + 64×64) + 64×12`; its bias count is `9×64 + 12`. Training-time batch-normalization state is folded into audio's inference parameters, so this is not a count of every tensor in the training checkpoint.

### “Why use eight-bit data but 32-bit accumulation?”

“Eight-bit operands reduce storage and datapath width. Multiplication and summation need more range: many small products can produce a large sum. We accumulate with 32-bit values, then requantize hidden outputs back to eight bits. The final classifier retains 32-bit scores.”

The activation shifts are part of the exported integer model. They are not arbitrary display settings. Changing them without matching the reference model changes the computation.

### “What are stride, padding, channels, and filters?”

“A filter is one learned set of convolution weights. Each output filter produces one output channel. Stride is how far the window moves between output positions. Padding adds boundary values, usually zeros, so windows can cover image edges.”

LeNet uses valid 5×5 convolutions: `32−5+1=28` positions per axis in Conv1. Its two-pixel input padding is a preprocessing step. Audio's initial SAME-padded stride-two convolution produces `ceil(49/2)×ceil(10/2)=25×5` positions. Its later stride-one SAME-padded layers keep that spatial size.

### “Why pooling? Is pooling learned?”

“Pooling reduces spatial information without learned weights. LeNet takes the maximum over each 2×2 region, reducing height and width by two. Audio averages each final channel across all 125 positions, yielding 64 numbers for the classifier.”

Max pooling keeps a strong local response; global average pooling summarizes the whole map per channel. They are different operations and occur at different points in these two networks.

### “What exactly comes out? Is 931 a probability?”

“The outputs are signed integer logits, not probabilities. We select the index with the largest value. For LeNet, class index 7 means digit seven; for audio, class index 0 means yes. Softmax would preserve the ordering, so we do not need it for classification.”

The host reads packed INT32 output groups using `out_group_addr`, `out_group_data`, and `out_group_mask`. The mask excludes unused lanes in a partial final group. Read the complete result while `result_valid` is asserted, then acknowledge it with `result_ready`.

### “Where does the correct answer come from? Are labels fed into the network?”

“Labels are only for reporting whether a prediction matches the dataset. They do not feed the accelerator's arithmetic. The hardware computes logits from the input and trained weights; argmax produces the prediction.”

LeNet's `true_label` and `correct` signals belong to the testbench. Audio prints class names from a class-index lookup. Python independently computes reference logits; it does not supply the RTL's answer.

### “What does reset do?”

“Reset returns the control logic to its initial state and clears slot ownership and pending-work state. In-flight work is discarded. We then load fresh inputs and submit them again.”

It is an active-high reset in these demos. Do not say reset zeros every RAM location: correctness comes from resetting control/validity and writing the necessary data before reading it. Trained ROM contents are not retrained or erased by reset.

### “What is the difference between done, busy, and result_valid?”

“Busy means there is outstanding work. Done indicates completion according to that module's interface. Result_valid means a result is available to consume. With backpressure enabled, result_valid stays asserted until acceptance; it is the signal I use with result_ready for output transfer.”

An available input slot can make `input_ready` high even while `busy` is high. This is how the host submits another sample without waiting for the whole accelerator to become idle.

### “Is this Verilog, HLS, simulation, or an FPGA run?”

“The accelerator is hand-written SystemVerilog RTL, not HLS-generated. This demonstration is behavioral RTL simulation using Icarus or Vivado XSim. The testbench supplies a 10 ns clock period. Synthesis and timing analysis are separate steps; the waveform itself is not a board measurement.”

### “Can I change the input or hardware parameters?”

“For a different bundled input, select another INPUT_FILE/case and keep the weights fixed. A new image or WAV must be preprocessed and packed in the same numerical format. P/K changes require re-elaboration and configuration-compatible weight packing; for LeNet we use the separately prepared P/K configurations.”

Changing the input should change the prediction when the model recognizes a different class. Changing only a supported hardware parallelism setting should preserve the numerical model outputs while changing the schedule. Compare against the same integer reference to verify that.

### Thirty-second answer if asked “Explain your inputs and parameters”

> “We preprocess inputs in Python and load packed HEX values through the testbench. LeNet receives 1,024 padded pixel values, and audio receives 490 MFCC coefficients. With P=8, each write carries eight bytes, so we use 128 writes per image and 62 per audio clip. After loading, start submits the sample. We use three reusable slots, INT8 weights and activations, and INT32 accumulators. LeNet's convolution reduction factors are 5/8/3; audio uses 16. The hardware computes logits, selects the maximum class, and holds the result until the host accepts it.”

## 7. Last-minute revision: questions from our waveform walkthrough

### Why is result_ready slightly later than result_valid?

**`result_valid` means the accelerator has an answer; `result_ready` means the host accepts it.** This testbench waits for valid, reads the logits/prediction, then asserts ready. That sequence creates the small delay. Acceptance happens on a rising clock edge with both high. Ready does not inherently have to come later in every interface implementation.

### Why does best_class fluctuate? Why is class 7 selected instead of 1023?

**`best_class` is a running maximum; `1023` is a validity mask, not a score.**

For the first image, FC2 first writes classes 0–4: `−22, 46, 194, 154, −220`. Class 2 leads with 194. Then classes 5–9 arrive: `−75, −792, 931, −90, 119`. Class 7 wins with 931. Thus the visible sequence is initial value 0 → provisional class 2 → final class 7.

```text
logits_valid =   31 = 0000011111 → classes 0–4 have arrived
logits_valid = 1023 = 1111111111 → all ten classes have arrived
```

Display `logits_valid` in binary and logits in signed decimal. Treat the prediction as final when `result_valid` is high. Old or provisional values while valid is low are not a new completed answer.

### Why does FC2 produce groups of five? Where is five defined?

**Five is the derived FC2 lane count `PF2`, not a hard-coded kernel size.** In `submission/02_LeNet_MNIST/HDL/rtl/lenet.sv`:

```systemverilog
localparam int GF2 = (`CNN_FC2_OUT + P - 1) / P,
               PF2 = (`CNN_FC2_OUT + GF2 - 1) / GF2;
```

With ten outputs and top-level P=8:

```text
GF2 = ceil(10/8) = 2 groups
PF2 = ceil(10/2) = 5 physical output lanes
```

The `fc2` instance receives `.P(PF2)`, so its own P is five. Five lanes compute classes 0–4, then reuse the same arithmetic for classes 5–9 with different weights. Each output still uses all 84 FC1 inputs. These are groups of neurons for one image, not batches of images. The external host read port remains eight lanes wide.

### Does evenly distributing outputs save resources or latency?

**It chooses the minimum number of lanes that preserves the group count.**

| FC2 lanes | Groups for ten neurons | Main MAC issue cycles | Consequence |
|---:|---:|---:|---|
| 8 | 2, split 8+2 | 2×84 = 168 | Six lanes unused in the last group |
| 5 | 2, split 5+5 | 2×84 = 168 | Same group count with three fewer lanes |
| 4 | 3, split 4+4+2 | 3×84 = 252 | Less parallel hardware, more cycles |

Five instead of eight means 37.5% fewer FC2 output lanes, not a measured 37.5% reduction in total FPGA area. Multipliers, accumulators, and lane logic can shrink; all ten neurons' weights are still required. Pipeline overhead is additional to the issue-cycle counts. Say: “We remove unnecessary parallel hardware without adding a computation group.”

### Why and when does result_id change?

**It identifies the image, not its predicted digit. It is assigned when the image enters the Conv3/FC tail.**

```systemverilog
if (state == S_IDLE && tail_pending[tail_next]) begin
    c3_bank <= tail_next;
    result_id <= image_ids[tail_next];
    // ...
end
```

The tail is free and that image has completed Conv2, so the controller selects it and retains its identity through Conv3 → FC1 → FC2. Changes therefore occur near the start of `c3_busy`, before `result_valid`. Image 0 causes no visible ID transition because reset already set the register to zero.

At `result_valid=1`, `result_id=0`, `pred=7` means “image zero completed and is classified as digit seven.” While valid is low, a new ID can coexist with the previous image's displayed prediction; do not interpret that combination as a completed result.

### What is the tiny dip/spike near the end of fc1_busy or fc2_busy? Is bias addition happening?

**It is an activity-indicator gap during the final matmul-to-bias/post-processing handoff.** The FC module defines:

```systemverilog
assign busy = mm_busy | pp_busy | mm_finished;
```

Matmul can stop while the final result passes through bias addition, before post-processing asserts busy. `d_valid` and `bias_valid` are not directly included in this expression, and `mm_finished` registers `mm_done` on the following clock edge. This can produce a brief low interval followed by a final high interval as the pipeline drains.

The dip is consistent with the bias handoff; to identify its exact cycle, inspect `dut.fc2.mm_busy`, `dut.fc2.d_valid`, `dut.fc2.bias_valid`, `dut.fc2.pp_busy`, and `dut.fc2.mm_finished` (use `fc1` for FC1). It is not a new inference or an electrical glitch.

The LeNet controller waits for **`fc1_done` / `fc2_done`**, not a falling busy edge. Completion logic checks bias and post-processing validity before asserting done. Say: “Busy briefly under-reports the handoff, but the explicit completion signal still controls sequencing.”

### Why are Pool1 writes and Conv2 waiting signals periodic?

**Pooling completes a row after every two Conv1 output rows.** During the first row it keeps partial maxima; during the second, every completed pair of columns produces a pooled value. Conv1 has 28 columns, so this makes 14 Pool1 writes per pooled row, with gaps between bursts.

That is why `p1_committed` advances through 14, 28, 42, 56, 70, etc. It counts packed pixel-position words, not scanlines. Initially Conv2 repeatedly catches up with the producer: no available word → wait; new word arrives → read; catch up → wait. `c2_working` only means active without that particular wait, not necessarily issuing MACs. The clock is constant; enable signals are changing.

### MAC issue starts around 60 words, not 70—why?

**The first 5×5 window needs four full rows plus the first five pixels of the fifth row, not the entire fifth row.** This corrects the earlier rough explanation given during the walkthrough.

```text
4 full Pool1 rows × 14 words = 56
First 5 words of row five    =  5
Total required              = 61 words
```

The last required zero-based address is **60**; the committed count is **61**. Once the read/window pipeline delivers those pixels, `c2_mac_issue` can rise. The line buffer retains the preceding rows and selects the five relevant columns from each.

### Why do c2_read_issue pulses become less frequent after MAC starts?

**Conv2 reuses its buffered window for many arithmetic cycles.** At this configuration, each output position takes:

```text
5 kernel rows
× ceil((5 pixels × 6 input channels) / K_PAR=8)
× 2 output-channel groups
= 5 × 4 × 2 = 40 MAC issue cycles
```

After computing that position, a horizontal window move needs only one new pixel-position word. A three-word prefetch FIFO reads ahead, then pauses when full until another word is consumed. Thus reads are frequent during initial window fill and typically spaced farther apart during computation. Fewer RAM reads here show reuse, not a slower clock or necessarily lower arithmetic throughput.

### Why does c2_mac_issue dip periodically, with a short read burst nearby?

**At an output-row boundary, the window needs extra shifts.** A normal horizontal move needs one new pixel; moving from the last output column to the first position in the next row needs five shifts in this implementation. The line-buffer pending-count update uses:

```systemverilog
(out_x == OUT_W-1) ? KERNEL : 1
```

While those shifts are pending, `ready` falls and MAC issue pauses. Consuming extra words frees FIFO space, which permits a nearby burst of reads. The observed rapid read-address progression around 73→78 is consistent with this row-boundary behavior. Not every possible MAC gap has this cause: missing producer data or other engine states can also prevent issue.

To confirm a particular dip, add these from `dut.conv2.g_line_buf.u_line_buf`: **`out_x`, `pending`, `ready`, `fifo_count`**. At the row boundary, the last output column triggers extra pending shifts; ready returns once they finish.

### Why does p1_committed drop from 196 to 56?

**The displayed signal switches from image 0's counter to image 1's counter. No data was lost.** Check that `c2_img` changes from 0 to 1 at the same transition.

The RTL has a committed-word counter for each slot, and selects the counter belonging to Conv2's current slot:

```systemverilog
assign c2_committed = p1_committed[c2_bank];
```

The testbench's waveform probe named `p1_committed` displays this selected `c2_committed` value. Before the switch, image 0 has its complete 14×14 = 196-word Pool1 map. After the switch, image 1 has only 56 words committed so far. Conv1 was already processing image 1 while Conv2 finished image 0, so the next map was partially ready.

### Where did the number 56 come from?

**It is the count observed in the waveform, not a hard-coded initial value.** Each Pool1 write increments the counter for Conv1's current image slot:

```systemverilog
else if (p1_we && c1_bank == N)
    p1_committed[N] <= p1_committed[N] + 1'b1;
```

There had been 56 Pool1 writes for image 1 when Conv2 selected it. One word holds all six channels at one pooled pixel position. Therefore `56 / 14 = 4` complete pooled rows were available. The counter started at zero when Conv1 began that image; the selected waveform probe only switched to it later.

### Where were those 56 words physically stored?

**In image 1's region of the Pool1 RAM, `p1Buffer`.** The packed-memory configuration uses separate address regions for the three image slots:

```text
Pool1 RAM: p1Buffer
  Slot 0: image 0's pooled values ← Conv2 reading
  Slot 1: image 1's pooled values ← Conv1 writing ahead
  Slot 2: another image's region
```

The slot is part of the RAM address:

```systemverilog
w1 = {c1_bank, pool1_addr};   // writer's slot + local word address
r1 = {c2_bank, c2_row_addr};  // reader's slot + local word address
```

Thus Conv1 can write image 1 while Conv2 reads image 0 without overwriting it. When Conv2 switches slots, the 56 words are already there. **The RAM holds the actual activations; `p1_committed[slot]` only counts how many words are safe to read.** Slot numbers are reusable storage locations, whereas image IDs identify successive inputs.

### What streams directly, and where do we buffer data for stop-and-go operation?

**Streaming does not mean no storage.** Some paths forward valid values directly; stored boundaries let engines progress independently.

```text
Host → Input RAM [per image slot]
     → Conv1 [prefetch FIFO + line buffer + window]
     → requant → ReLU → Pool1 [partial maxima]
     → Pool1 RAM [per image slot; Conv2 can consume before full]
     → Conv2 [prefetch FIFO + line buffer + window]
     → requant → ReLU → Pool2 [partial maxima]
     → Pool2 RAM [per image slot; tail waits for complete map]
     → Conv3 → requant → ReLU → FC1 input RAM
     → FC1 → FC2 input RAM
     → FC2 → logit registers → host acknowledgement
```

| Storage | Logical data held | Purpose |
|---|---|---|
| Input RAM | 1,024 pixels per image slot | Hold a loaded image until/during processing |
| Pool1 RAM, `p1Buffer` | 14×14×6 activations per image slot | Conv1 can produce ahead of Conv2 |
| Pool2 RAM, `p2Buffer` | 5×5×16 activations per image slot | Conv2's output can wait for the tail |
| `fc1.u_input` | 120 Conv3 activations | Reuse inputs across FC1 output groups |
| `fc2.u_input` | 84 FC1 activations | Reuse inputs across FC2 output groups |
| Logit registers | Ten signed INT32 scores | Retain the answer until accepted |

These are logical tensor sizes; physical memory allocation can include padding. Input/Pool1/Pool2 have slot regions, while the FC input memories are reused by the sequential tail. Weights and biases also remain stored in their own memories throughout inference.

Conv1/Conv2 outputs stream through requantization, ReLU, and pooling without storing complete **unpooled** convolution maps. Pooling keeps the partial maxima needed for its windows. Conv3 output groups write directly into FC1's input RAM, and FC1 output groups write directly into FC2's input RAM. These direct writes do not mean FC1/FC2 start arithmetic early: each starts after its preceding stage completes.

### At which points can the design pause?

| Condition | What waits / where data remains |
|---|---|
| No free image slot | `input_ready=0`; host waits before loading another input |
| Conv2 reaches the committed watermark | Further Pool1 reads wait for new producer writes |
| Three-word prefetch FIFO is full | RAM read requests pause until a word is consumed |
| Convolution window is incomplete | MAC issue pauses while the window fills/shifts |
| Conv3/FC tail is occupied | Next image's completed Pool2 map waits in its slot |
| Host does not acknowledge the result | Logits remain held; tail waits and slots can eventually fill |

The direct arithmetic pipelines are scheduled and qualified by valid signals; they do not each have an independent ready/valid queue.

### Do we store the whole pooled map? Does reading a word delete it?

**Yes, we reserve the complete pooled-map region per image. No, a RAM read does not delete the word.** Conv2 can start reading while Conv1 is still filling that region, but the region has space for the whole map.

```text
Conv1 unpooled output: 28×28×6 → streamed through pooling
Pool1 stored map:      14×14×6 → full-map capacity per slot
```

After Conv2 reads a Pool1 word, its old value remains in RAM. A later image overwrites that location after the slot is released and reused. Release changes ownership; it does not need to erase the RAM.

Do not confuse this with the **small prefetch FIFO**: consuming a FIFO entry frees that FIFO position for a later word. This implementation does not reclaim individual Pool1 RAM addresses immediately after reading them. Such a circular-buffer design would need additional overwrite protection and lifetime management.

### Is the slot released when Conv2 finishes, or when the final logits finish?

**With backpressure enabled, it is released after the final logits are ready AND the host accepts them.** Conv2 completion alone does not free the slot.

```text
Conv2 finishes → Conv3 → FC1 → FC2
    → result_valid=1: final answer available
    → rising edge with result_valid && result_ready
    → image slot released
```

The RTL uses:

```systemverilog
assign retire = result_valid &&
                (!OUTPUT_BACKPRESSURE || result_ready);

// In the clocked block:
if (retire)
    allocated[c3_bank] <= 0;
```

The demo enables `OUTPUT_BACKPRESSURE`, so host acknowledgement is required. The image's input, Pool1, and Pool2 slot regions share this lifetime, even when an earlier stage no longer needs its data. They are not independently released at each layer boundary. This simplifies ownership and prevents later inputs from overwriting an occupied slot.

### One-minute revision summary

- **31 / 1023:** validity masks for five / ten logits, not scores.
- **Best class 2 → 7:** provisional maximum 194 is replaced by 931.
- **Ready after valid:** the testbench reads, then acknowledges.
- **FC2 five lanes:** minimum lanes preserving two groups; same main compute cycles as eight lanes.
- **Result ID changes early:** selected when the image enters the tail; interpret completed answers with valid.
- **FC busy notch:** bias/post-processing handoff is not fully covered by the busy expression; done controls sequencing.
- **Pool1 bursts:** 14 outputs after each pair of Conv1 rows.
- **First Conv2 MAC:** first window available after 61 words, ending at address 60.
- **Sparse Conv2 reads:** buffered window reused for 40 issue cycles per position.
- **Periodic MAC dip:** extra window shifts at output-row boundaries; verify with pending/ready.
- **196 → 56:** Conv2 switches to a different image slot's committed counter.
- **Where are the 56 words?** Already stored in image 1's Pool1 RAM region while Conv2 processed image 0.
- **Read is not delete:** Pool RAM retains its values; FIFO consumption frees only a FIFO entry.
- **Full-map storage, early consumption:** Pool1 has room for the complete map, but Conv2 need not wait for all of it.
- **Slot release:** final logits ready AND host acknowledgement, not Conv2 completion.

## 8. A short spoken finish

> “For LeNet, we followed a window through parallel MACs, activation and pooling, then showed safe early consumption by Conv2 and overlapping images. For audio, we followed depthwise and pointwise layers across three reused engines. In both cases, the final signed logits determine the class. The waveform explains when work and transfers occur; comparison with Python checks the numerical outputs.”

Implementation sources: [LeNet demo](submission/02_LeNet_MNIST/HDL/tb/demo/tb_demo_lenet.sv), [LeNet RTL](submission/02_LeNet_MNIST/HDL/rtl/lenet.sv), [audio demo](submission/03_DSCNN_SpeechCommands/HDL/tb/demo/tb_audio_stream.sv), [audio RTL](submission/03_DSCNN_SpeechCommands/HDL/rtl/audioCNN.sv). Additional background: [development waveform guide](system_verilog/demo/WAVEFORM_DEMO.md), [current audio implementation notes](system_verilog/AUDIO_README.md).
