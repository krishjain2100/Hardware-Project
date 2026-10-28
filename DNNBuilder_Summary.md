# DNNBuilder (ICCAD 2018): summary and fit for our LeNet

**Paper:** X. Zhang, J. Wang, C. Zhu, Y. Lin, J. Xiong, W. Hwu, D. Chen, *DNNBuilder: an Automated Tool for Building High-Performance DNN Hardware Accelerators for FPGAs*, ICCAD 2018 (UIUC + IBM). File: `3240765.3240801.pdf`.

## TL;DR

- **What it is:** a tool flow that takes a trained Caffe/TensorFlow network and **automatically generates a layer-pipelined RTL accelerator** for a given FPGA. It also chooses each layer's parallelism from the available DSPs, BRAM and DRAM bandwidth.
- **The core hardware ideas:**
  1. **One dedicated pipeline stage per layer, all running at the same time** (fine-grained, so layer *i+1* starts after only a few columns of layer *i*'s output).
  2. A **column-based cache**: keep only a few columns of each feature map on chip, not the whole map.
  3. **Per-layer parallelism balanced to each layer's work** (Equations 1–3, Algorithm 1).
  4. Roofline-based **memory-bandwidth allocation** (Algorithm 2).
- **Headline results:** 4,218 GOPS (YOLO, KU115) and 526 GOPS (ZC706). Compared with a conventional (coarse) pipeline, latency is **7.7x lower** and BRAM **43x lower**. DSP efficiency is up to 99%.
- **Fit for us:** we already have idea 2 (our Priority 3 line buffers are the same thing, row-wise) and a PE equivalent to theirs (`P` × `K_PAR`). What we **don't** have, and what is worth taking, is **ideas 1 and 3**. Our five layer engines already exist but run **one after another**, so about 70–80% of the MAC hardware is idle at any moment. Overlapping the layers and rebalancing their parallelism could raise per-copy throughput about 3x (idealized estimate), for little extra BRAM, and BRAM is our limiting resource.
- **Not worth taking:** the automation tool itself (Caffe parsing, code generation), the DRAM/roofline machinery (our weights and activations are all on chip), and sub-8-bit quantization (it needs MNIST accuracy work).

---

## 1. What problem they solve

Building an FPGA DNN accelerator by hand is slow: RTL, verification, and choosing per-layer parallelism and buffer sizes. Edge use (real-time HD video, batch 1) needs **low latency and little on-chip memory**. Cloud use needs **high throughput**. DNNBuilder automates the whole path from a trained network to a board-level FPGA design and optimizes for both.

### Two accelerator styles (Section 3), and the one they pick

| Style | How it works | Pros | Cons |
|---|---|---|---|
| **Recurrent** (e.g. TPU-like) | One shared compute engine, reused layer by layer; intermediate maps go to on-chip RAM or DRAM | Small area | One engine size fits no layer well (padding, efficiency loss); needs big buffers or DRAM bandwidth for intermediates |
| **Pipeline** (chosen) | One dedicated stage per major layer, all stages running concurrently | Each stage sized for its layer; high throughput on streaming inputs | Naively high startup latency and big inter-stage buffers, which their two techniques fix |

**Our LeNet is a hybrid:** dedicated per-layer engines (pipeline-style hardware), sequenced by an FSM (recurrent-style schedule). We pay for the pipeline hardware without getting the pipeline overlap.

## 2. Design flow (Section 4, Fig. 1)

1. **Design.** Train the network in a deep-learning framework, with flexible per-layer quantization (different bit widths for weights and activations, even between layers *i* and *i+1*).
2. **Generation**, in four steps:
   1. Parsing: `.prototxt`/`.caffemodel` → layers.
   2. Optimization: the resource allocator produces per-layer parallelism and buffer sizes.
   3. Construction: instantiate prebuilt, parameterized RTL components.
   4. Code generation.

   A performance estimator feeds back to *Design*, so the user can, for example, quantize the FC layers more aggressively if the bandwidth is too low.
3. **Execution.** Deploy on the FPGA with FIFO-like data I/O and a DRAM weight interface.

## 3. Architecture (Section 5)

### 3.1 Pipeline stage (Fig. 2)

Each stage has three parts:

- a **reshape buffer**, which holds slices of the input feature map;
- a **weight buffer**, filled from external memory;
- an **IP array** of processing engines (PEs).

Batch norm, scale and activation are folded into the major layers to reduce pipeline depth.

### 3.2 Processing engine: CPF × KPF (Section 5.1, Fig. 3)

- **CPF (Channel Parallel Factor):** the number of *input channels* processed in parallel (reduction parallelism).
- **KPF (Kernel Parallel Factor):** the number of *kernels*, or output channels, processed in parallel.
- Each cycle performs **CPF × KPF MACs**. It fetches CPF activations and CPF × KPF weights, and accumulates KPF partial sums. CPF and KPF are restricted to powers of two.
- **Mapping to ours:** KPF ≈ our `P` (output lanes), and CPF ≈ our `K_PAR` (reduction terms per cycle). Our `K_PAR` runs along contiguous HWC terms of a kernel row rather than strictly along input channels, but it is the same 2-D unrolling. **We already have this PE** (`mac_tree_array`, Priority 2).

### 3.3 Column-based cache (Section 5.2.1, Fig. 4)

- Do not store whole feature maps. The reshape buffer keeps just **two columns** of a K-wide window (column = the slices one sliding step needs, plus one extra column of prefetch so the kernel never stalls). Once a slice is no longer needed it is evicted and the next one streams in.
- **Result:** 43x less BRAM for feature maps in YOLO HD (137 vs 5,920 BRAM18s; up to 320x for CONV1).
- The number of cached columns is also a knob. Caching more columns raises data reuse (the computation-to-communication ratio), which matters when bandwidth is short.
- **Mapping to ours:** this is our **Priority 3 `conv_line_buffer`** (we buffer rows, they buffer columns; same idea). Note that their design caches **one extra column ahead**, so the window never stalls. Our P3 section lists the 4-pixel wrap stall as a remaining cost ("a shadow window would hide the wrap stalls"), and theirs is the same fix.

### 3.4 Fine-grained layer pipeline (Section 3, Sections 7.3/Fig. 8–9)

- Layer *i+1* **starts as soon as a few columns of layer *i*'s output exist**, not after the whole layer *i* finishes.
- **YOLO HD example:** a conventional pipeline gives 457.24 ms to the first result; fine-grained gives **59.04 ms (7.7x lower latency)**. The startup latency is 9.92 ms.
- With streaming video, it even hides the frame-transfer time, because computation starts while the frame is still arriving.

### 3.5 Adaptive memory hierarchy (Section 5.2.2)

Weight buffers are dual-port RAMs streaming from DRAM, with optional ping-pong input buffers when the weights are large. **This is not relevant to us:** all our weights live in on-chip ROMs.

## 4. Automatic resource allocation (Section 6): the most transferable part

### 4.1 Balance the pipeline (Equations 1–3)

```text
L_i = α · C_i / R_i          latency of stage i (C_i = work, R_i = resources given to it)
Σ R_i = R_total
TP  = 1 / max_i L_i          pipeline throughput is set by the slowest stage
best: C_1/R_1 = C_2/R_2 = ... = C_n/R_n   (give each layer resources proportional to its work)
```

**Algorithm 1:**

1. Give layer *i* the share `R_i = C_i / C_total · R_total` of the DSPs.
2. Round down to a power of two.
3. Repeatedly double the resources of the layer with the largest `C_j / R_j` while the budget allows.
4. Split each `R_i` into CPF_i × KPF_i.

### 4.2 Bandwidth (Section 6.2, Algorithm 2, roofline)

Allocate DRAM bandwidth first to the FC layers (memory-bound), then to the CONV layers. Where a layer is memory-bound, cache more columns to raise its computation-to-communication ratio. **This is not relevant to us** (no DRAM traffic).

## 5. Results worth remembering (Section 7)

| Item | Value |
|---|---|
| Platforms | ZC706 (Zynq XC7Z045, edge) at 200 MHz; KU115 (cloud) at 220–235 MHz |
| Networks | AlexNet, ZF, VGG16, YOLO (HD 1280×384) |
| Peak throughput | **4,218 GOPS** (YOLO, KU115, Fix8); 526 GOPS (ZF, ZC706, Fix8) |
| DSP efficiency | up to **99.1%** (VGG16, whose uniform 3×3 conv and 2×2 pool layers balance perfectly) |
| Fine-grained pipeline vs conventional | **7.7x lower latency** (59.04 vs 457.24 ms, YOLO HD) |
| Column cache vs full-map buffering | **43x fewer BRAMs** (137 vs 5,920 BRAM18) |
| vs prior FPGA work | up to **5.15x faster**, up to **5.88x more power-efficient** |
| vs GPUs | up to **4.35x more efficient** than a TitanX (AlexNet, batch 6 vs 128) |
| Quantization | Fix16 and Fix8 with fine-tuning lose ≤2.3% top-1 (AlexNet), and sometimes gain (VGG16 +1.0%) |

Caveats: these are much larger networks, often with DRAM-bound layers, measured on boards with routed designs at 16 or 8 bits. **None of these numbers predicts a speedup for our LeNet.** The transferable part is the mechanisms.

---

## 6. Does it fit our project?

| DNNBuilder idea | Our status | Worth doing? |
|---|---|---|
| CPF × KPF processing engine | **Have it**: `P` × `K_PAR` (Priority 2) | Already done |
| Column cache / sliding window | **Have it**: row line buffers (Priority 3) | Done. Their one-column prefetch would remove our wrap stall (~108 Conv1 cycles), a small gain |
| Fusing BN/ReLU/pool into the major layers | **Have it**: Priority 4 `pool_stream` | Done |
| Per-layer resource sizing | **Partly**: Priority 5 trims dead lanes, but every layer still uses the same `K_PAR` and about the same `P` | **Yes**: balance it to each layer's work |
| **Fine-grained inter-layer pipelining** | **Missing**: the FSM runs Conv1 → Conv2 → Conv3 → FC1 → FC2 one at a time | **Yes, the biggest win** |
| DRAM bandwidth, roofline, ping-pong weight buffers | Not applicable (all on chip) | No |
| Automation tool (Caffe parsing, code generation) | Not applicable (one fixed model) | No |
| Fix8 / lower precision | We are already INT8 | Below 8 bits only with MNIST accuracy evaluation (our Priority 7) |

### Why the missing pieces matter for us

**1. Our hardware is idle most of the time.** In our current best point (P4+5, `P=8`), the stage cycles are:

| Stage | Cycles | Share |
|---|---:|---:|
| Conv1 (+pool) | 4,175 | 32% |
| Conv2 (+pool) | 6,111 | 47% |
| Conv3 | 1,263 | 10% |
| FC1 | 1,332 | 10% |
| FC2 | 180 | 1% |
| **Total (sequential)** | **13,066** | |

Each stage owns its own MAC array, but only one is busy at a time.

**2. The work is badly unbalanced against the parallelism.** By DNNBuilder's Equation 3, the work per layer (MACs per image) against what we give it at `P=8`:

| Layer | MACs/image `C_i` | Share | MAC lanes now (`lanes × K_PAR`) | Ideal cycles `C_i/R_i` |
|---|---:|---:|---:|---:|
| Conv1 | 117,600 | 28.2% | 6×5 = 30 | 3,920 |
| Conv2 | 240,000 | 57.6% | 8×5 = 40 | 6,000 |
| Conv3 | 48,000 | 11.5% | 8×5 = 40 | 1,200 |
| FC1 | 10,080 | 2.4% | 8×1 = 8 | 1,260 |
| FC2 | 840 | 0.2% | 5×1 = 5 | 168 |
| **Total** | **416,520** | | **123** | |

Conv2 does 58% of the work with 33% of the MACs, while Conv3 gets as many MACs as Conv2 for a fifth of the work.

**3. BRAM limits our replication, and pipelining is nearly BRAM-free.** Our chip-level metric is "copies × per-copy throughput", and BRAM caps the copies. Overlapping layers reuses hardware we already pay for. It adds only small buffers, and after Priority 4 the pooled maps total 12.6 kbits. So **inferences/s per BRAM tile**, our real figure of merit, should rise.

## 7. How we would do it

### Step A: per-layer parallelism (Algorithm 1, adapted)

- Give `lenet` per-layer `K_PAR` (and optionally lane) parameters: `K_PAR_C1`, `K_PAR_C2`, `K_PAR_C3`, and an FC `K_PAR`.
- Allocate MACs in proportion to `C_i`. We map MACs to LUTs (not DSPs) and have no power-of-two rule. Our constraint is instead that `K_PAR` should divide the kernel-row length (5, 30 and 80 terms for Conv1, Conv2 and Conv3).
- **Example at about the same MAC budget (~130):**
  - Conv1 6×5 = 30 (3,920 cycles)
  - Conv2 8×10 = 80 (3,000)
  - Conv3 8×2 = 16 (3,000)
  - FC1 4 lanes (2,520)
  - FC2 1 lane (840)

  The slowest stage then costs about **3,920 cycles instead of 6,000**.
- Conv1 is capped at 5 issues per position because a chunk never crosses a kernel row. Letting chunks span window rows (the window already holds all 25 terms) would let Conv1 drop further if it becomes the bottleneck.
- **Cost:** wider weight ROM rows for Conv2 (BRAM), and narrower ones for Conv3 and FC. On its own, without pipelining, this mostly shifts the sequential total, so it pays off with Step B.

### Step B: overlap the layers (fine-grained pipeline)

Our Priority 3 + 4 structure makes this unusually cheap:

1. **Conv1 → Conv2 overlap.**
   - Turn `p1Buffer` into a simple dual-port RAM (one write port for pool1, one read port for Conv2). On FPGA BRAM this costs no extra tiles.
   - Have Pool1 export a "rows written" counter.
   - In `conv_line_buffer`, gate `rd_issue` with `row_addr < rows_written`. The line buffer already stalls on its FIFO occupancy, so this is a one-term change.
   - Conv2 then starts as soon as its first window rows exist, exactly DNNBuilder's "start after a few columns".
2. **Conv2 → Conv3 overlap**, done the same way through `p2Buffer`. Conv3 has a single output position and needs the whole 5×5 map, so it overlaps less. Its window still fills while Conv2 runs, which hides the fill.
3. **FC1/FC2:** FC1 needs all 120 Conv3 outputs, so it stays sequential within one image.
4. **Controller:** replace the single sequential FSM with per-stage start/done plus the row-availability handshakes. Keep the existing self-checking `tb_lenet` and pooled-map checks.

**Expected effect (rough, to verify in simulation):** at `P=8`, single-image latency falls from about 13.1k cycles towards *Conv1 fill + max(Conv1, Conv2) + Conv3 + FC*, roughly 9–10k cycles. That is a latency gain of about 25%.

### Step C (optional): image-level pipelining for throughput

- Double-buffer `p1Buffer`, `p2Buffer` and the FC input RAMs, so that Conv1 can start image *n+1* while Conv2 works on image *n*.
- The steady-state interval becomes about **max stage** instead of the sum: about 6.1k cycles today, or about 3.9k with Step A, against 13.1k sequential. That is **~2.1x (today's balance) to ~3.3x (balanced) more images/s per copy**.
- The extra cost is a second copy of about 12.6 kbits of activation buffers, plus the controller.
- Following the plan doc, report both latency (batch 1) and steady-state images/s.

## 8. Recommendation: does it make sense for us?

**Yes, but only the pipeline and balancing ideas, not the tool.**

- **Do it:** Step B (Conv1/Conv2 overlap via row-availability gating) is the most natural next optimization. It is a small RTL change on top of our line buffers and fused pools, it attacks the 47% Conv2 plus 32% Conv1 sequential cost, and it costs almost no BRAM. It is also exactly what our plan doc lists as Priority 4 stage 3 and Priority 6 ("latency-first: heterogeneous dedicated engines").
- **Then:** Step A balancing, which turns our idle MACs into throughput. Use the `C_i/R_i` table above as the guide, sweep a few `K_PAR` combinations in simulation, and synthesize only the best one or two.
- **Optionally:** Step C, if we want to report a steady-state images/s metric.
- **Skip:** the automation flow, roofline/DRAM bandwidth allocation, and DRAM weight buffering (not applicable). Skip sub-8-bit quantization unless we do the MNIST accuracy evaluation.
- **Keep fixing in parallel:** the class-selection path that limits `P=16` to 83.7 MHz. Pipelining doesn't help it.

**Risks:**

- Ready/valid correctness at the stage boundaries.
- Read-during-write ordering on the now dual-port pooled buffers.
- Conv3's weight ROM (already the largest BRAM user) widens or narrows with its `K_PAR`.

All of these are covered by our existing bit-exact `tb_lenet` (logits plus pooled-map) checks and the random-seed fixtures.
