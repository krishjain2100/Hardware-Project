# Module demo testbenches (matmul, MLP)

Each module has its own testbench, run on the **trained FashionMNIST MLP**
(784 → 256 → 128 → 10, int8 weights and activations, int32 accumulators).
Every hardware output is compared with the python int8 model (`QuantMLP`), which
does exactly the same integer arithmetic as the hardware, so the results must match
bit for bit. Simulation uses Icarus Verilog and the waveforms are viewed in GTKWave.

## Summary

| testbench | module | data | result |
|---|---|---|---|
| `tb/tb_demo_matmul.sv` | `matmul` (`matmul_v2`), P=4 | A = FC2 outputs of 4 test images (4×128), B = trained FC3 weights (128×10) | 40/40 values of C match python; argmax(C + bias) = true label for 4/4 rows. Dense: 1545 cycles, zero skip: 828 cycles |
| `tb/tb_demo_mlp_layer.sv` | `mlp_core`, P=16 | trained FC2 layer: 256 → 128, bias, requant (M=26006, S=24), ReLU. Input = real FC1 outputs of 4 images | 512/512 neurons match (int32 before requant and int8 after), 2059 cycles per image |
| `tb/tb_demo_mlp_net.sv` | `mlp_net`, P=16 | full trained network, 4 test images | h1 (256), h2 (128) and the 10 logits match python for every image; 4/4 classified correctly; 14759 cycles per image |

The same testbenches also pass at other P values: matmul P=16, mlp_layer P=8,
mlp_net P=4, 8 and 16.

The 4 test images are the first images of four different classes in the FashionMNIST
test set:

| image | test index | label | python prediction | python logits (int32) |
|---|---|---|---|---|
| 0 | 0 | 9 Ankle boot | 9 | −9496 −7101 −10567 −11547 −12255 −2663 −9536 3228 −8897 **8658** |
| 1 | 1 | 2 Pullover | 2 | −846 −17973 **9214** −9839 2696 −14759 1435 −17066 −12643 −13616 |
| 2 | 2 | 1 Trouser | 1 | −1152 **18286** −10073 −3670 −6228 −28864 −6002 −32540 −12780 −21966 |
| 3 | 4 | 6 Shirt | 6 | 3073 −11798 −1629 −5056 −2232 −10352 **4599** −16406 −8480 −11222 |

### How to check that everything is fine

1. Each log in `logs/` ends with `PASS`, and its mismatch counts are 0.
2. In the screenshots, the mismatch counters stay at 0 and the "correct" signal is high
   after every result.
3. The values in the zoomed screenshots match the python numbers given in the
   sections below.
4. The cycle counts match the formula in [Cycle counts](#cycle-counts).

## Running

From `system_verilog/`:

```sh
sh demo/run_demo.sh all            # or: matmul [P] | mlp_layer [P] | mlp_net [P]
powershell -ExecutionPolicy Bypass -File demo/take_screenshots.ps1   # optional: [matmul|mlp_layer|mlp_net]
```

- On the first run, `run_demo.sh` creates the trained test vectors in `mem/demo/` with
  `python python/gen_demo_vectors.py`. It then compiles and runs the testbenches, and
  writes `demo/waves/*.fst` and `demo/logs/*.log`.
- `gen_demo_vectors.py` loads the trained model from the MLP project (`../MLP` next to the
  repo, or `verilog/MLP`). If the trained files (`models/mlp_fp32.pt`,
  `models/qparams.pt`) are missing, it trains and quantizes the model first with that
  project's `train.py` and `quantize_export.py`.
- To look at a waveform yourself, open it with one of the saved views:
  `gtkwave demo/waves/mlp_net_p16.fst demo/gtkw/mlp_net_layers.gtkw`

| path | content |
|---|---|
| `tb/` | the three testbenches |
| `gtkw/` | GTKWave views (signal lists with readable names, groups, colors) and FSM state-name filters |
| `run_demo.sh` | compile and run |
| `capture.ps1`, `take_screenshots.ps1` | open GTKWave on a view, zoom, save a png |
| `logs/` | simulator output of each run |
| `screenshots/` | the screenshots explained below |
| `waves/`, `out/` | generated files (git-ignored) |

Reading the waveforms:

- One clock cycle is 10 ns.
- Signed values are shown in decimal.
- `XXX` (red) means the value has not been written yet. It appears before the first
  result.
- Signal names in plain words, such as "k step" or "acc lane 0", are testbench probes of
  internal signals of the module.

---

## 1. matmul

C = A × B with A = 4×128 (FC2 outputs h2 of the 4 images) and B = 128×10 (trained FC3
weights). With P=4, each row of C is computed in 3 column groups: columns 0–3, 4–7 and
8–9. The last group has only 2 valid columns, so its mask is `0011`.

For every A value, the engine reads one packed word of 4 weights and does 4 MACs in
parallel. With zero skip, A is stored as a list of (index, value) pairs of its nonzero
entries only. Since h2 comes after a ReLU, about half of it is zero.

A useful cross-check: C + FC3 bias equals the logits. For example,
C[0][9] = 8898 and bias[9] = −240, so logit 9 = 8658, the same value `mlp_net` produces.

### 01_overview_dense.png: whole dense run

![](screenshots/matmul/01_overview_dense.png)

- `a_row` goes 0 → 3. Each row takes the same time (~385 cycles = 3 groups × 128 + overhead).
- "A values per row" is 128 for every row, because dense mode processes all values,
  including zeros.
- "column group" cycles 0 → 4 → 8 in every row.
- `c_group_valid` pulses 12 times (4 rows × 3 groups).
- `c_group_mask` is `1111`, `1111`, `0011` in every row.
- After each row, the checker shows predicted class = true label: 9, 2, 1, 6.
- "outputs checked" climbs to 40. "mismatches" stays 0.
- `done` rises at 15.5 µs, after 1545 cycles.

### 02_overview_zero_skip.png: same computation with zero skip

![](screenshots/matmul/02_overview_zero_skip.png)

- "A values per row" is now 65, 62, 66, 80. Only the nonzeros of each row are processed.
- The time per row is proportional to its nonzeros. Row 3 has the most and takes the longest.
- Everything else is the same as the dense run: the same 12 groups and masks, and the same
  classes 9, 2, 1, 6.
- `done` rises at 8.4 µs (828 cycles), **1.87× faster** than dense with identical results.

### 03_datapath_dense.png: first cycles, dense

![](screenshots/matmul/03_datapath_dense.png)

- `start` pulses. The FSM goes IDLE → ROW → ISSUE.
- In ISSUE, "k step", `a_addr` and `b_addr` count 0, 1, 2, … together.
- "A index k" stays 0, because the index is not used in dense mode.
- "A value" includes zeros (k = 2, 4, …). These still occupy a MAC cycle.
- W lanes 0–3 are the 4 trained FC3 weights of row k.
- `mac_en` rises two cycles after the first request, because of the memory read and the
  pipeline register. `mac_first` marks the first term, where the accumulator is loaded
  instead of added.
- The accumulator checks by hand:
  - 10 × 21 = **210**
  - 210 + 3 × (−8) = **186**
  - k=2 has A = 0, so acc stays 186
  - 186 + 1 × (−14) = **172**

### 04_datapath_zero_skip.png: first cycles, zero skip

![](screenshots/matmul/04_datapath_zero_skip.png)

- "k step" still counts 0, 1, 2, … but now through the nonzero list.
- "A index k" jumps 0, 1, 3, 5, 6, 7, 8, 10, 14, … These are the original column indices of
  the nonzeros. The zeros at 2, 4, 9, … are skipped.
- `b_addr` follows "A index k", so the matching weight row is read.
- Every "A value" is nonzero.
- acc lane 0 goes 210, 186, 172, …, the same partial sums as in dense mode but without
  the cycles spent on zeros.

### 05_group_output.png: end of the first column group

![](screenshots/matmul/05_group_output.png)

- "k step" reaches 64, the 65th and last nonzero of row 0. It then restarts at 0, and
  "column group" changes 0 → 4.
- The final accumulator values of group 0 come out on `c_group_valid` with row 0, base
  column 0 and mask `1111`.
- C lanes = **−9386, −6940, −10698, −11693**, the same as python's C[0][0..3].
- `mac_first` restarts the accumulators for columns 4–7.

### 06_row_result.png: last group of row 0 and the checker

![](screenshots/matmul/06_row_result.png)

- The group with base column 8 has mask `0011`. Only lanes 0 and 1 are valid:
  C[0][8] = **−8903** and C[0][9] = **8898**. Lanes 2 and 3 are padding.
- The FSM then goes through ROW, and `a_row` becomes 1.
- The checker adds the FC3 bias and takes the argmax: predicted class **9** = true label
  **9**, so "prediction correct" goes high.

---

## 2. MLP layer: `mlp_core` as the trained FC2 layer

What the layer computes:

- raw = h1 · W2 + b2 (int32)
- h2 = ReLU(clamp((raw × 26006 + 2²³) >> 24)) (int8)

How the hardware does it:

1. The 256 inputs are written into the layer's input RAM as 16 words of 16 values each.
2. The internal matmul computes the 128 outputs in 8 groups of 16 neurons. Each group
   takes 256 cycles.
3. Each finished group goes through the bias add, requant and ReLU pipeline and is
   written out.

### 01_overview.png: 4 images

![](screenshots/mlp_layer/01_overview.png)

- For each image there are 16 `in_group_we` writes (the h1 load), then `start`.
- "neuron group base" steps 0, 16, …, 112: 8 groups of 16 neurons.
- There are 8 `out_group_we` pulses (`out_group_addr` 0–7), then `done`.
- Each image takes 2059 cycles (~20.6 µs).
- "neurons checked" climbs to 512 (4 × 128). "mismatches" stays 0.
- "group matches python" is high after every output write.

### 02_load_and_mac.png: input load and the MAC array

![](screenshots/mlp_layer/02_load_and_mac.png)

- `in_group_we` is high for 16 cycles, while `in_group_addr` goes 0 → 15.
- h1 lanes 0–3 show the first 4 of the 16 values in each word.
- After `start`, the FSM goes ROW → ISSUE.
- "x = h1[k]" walks through the h1 values in order: 34, 9, 28, 0, …
- W2 lanes 0–3 are the trained weights of neurons 0–3.
- The accumulator checks by hand: acc lane 0 = 34 × 29 = **986**, then
  986 + 9 × 8 = **1058**.

### 03_bias_requant_relu.png: first output group

![](screenshots/mlp_layer/03_bias_requant_relu.png)

- "k step" ends at 255, so all 256 inputs are used. "matmul group done" pulses, and
  the next group (base 16) starts with `mac_first`.
- 5 cycles later, `out_group_we` writes group 0. The pipeline is: bias read → bias add →
  multiply → round and shift → output register.
- The table below checks each lane: raw = acc + bias, then h2 = round(raw × 26006 / 2²⁴),
  clamped to 0..127.

| lane | raw | raw × 26006 / 2²⁴ | h2 | python |
|---|---|---|---|---|
| 0 | 6451 | 10.0 | 10 | 10 |
| 1 | 2145 | 3.3 | 3 | 3 |
| 2 | −9826 | −15.2 | **0** (ReLU) | 0 |
| 3 | 932 | 1.4 | 1 | 1 |

- "h2 written" and "expected" are latched at the write, so they show the same group.
  They are equal, and "group matches python" goes high.

---

## 3. MLP net: full `mlp_net`

The network is three `mlp_core` layers in a chain, controlled by a small FSM:

- FC1: 784 → 256, with ReLU
- FC2: 256 → 128, with ReLU
- FC3: 128 → 10 logits

The FSM goes IDLE → L0_START → L0_RUN → L1_START → L1_RUN → L2_START → L2_RUN → DONE.

Each layer writes its outputs straight into the input RAM of the next layer. FC3's
logits are stored in `mlp_net`, and the argmax over the 10 logits gives `pred_class`.

### 01_overview_4_images.png: 4 images back to back

![](screenshots/mlp_net/01_overview_4_images.png)

- For each image, "net state" goes L0_RUN → L1_RUN → L2_RUN, and "image" counts 0 → 3.
- The layer `busy` signals show where the time goes: FC1 is the long phase, FC2 is
  shorter, and FC3 is very short.
- Output writes per image: `l0_out_we` pulses 16 times (256 / 16), `l1_out_we` 8 times
  (128 / 16), and `l2_out_we` once (10 logits fit in one group of 16).
- pred_class (hardware) = golden pred (python) = true label: **9, 2, 1, 6**.
- "correct" stays high after every image.
- The h1, h2 and logit mismatch counters all stay 0. The testbench checks every hidden
  value as it is written, not only the final answer.

### 02_one_image_layers.png: one image, layer by layer

![](screenshots/mlp_net/02_one_image_layers.png)

- FC1 runs from 0 to ~126 µs. "L0 neuron group" steps 0, 16, …, 240, and `l0_out_addr`
  goes 0 → 15. This is 85% of the time, because FC1 has 784 inputs × 16 groups.
- FC2 runs ~126–147 µs: 8 groups, and `l1_out_addr` goes 0 → 7.
- FC3 runs ~147–148 µs: 1 group of 128 inputs.
- `pred_class` becomes 9 at the end. Then the next image starts loading (`in_group_we`).

### 03_fc1_to_fc2_handoff.png: FC1 hands h1 to FC2

![](screenshots/mlp_net/03_fc1_to_fc2_handoff.png)

- FC1 finishes its last group: "L0 k step" reaches 783, with neuron group 240.
- `l0_out_we` writes group 15 of h1 into FC2's input RAM.
- `l0_done` pulses. The state goes L1_START → L1_RUN, `l1_start` pulses, and FC2 begins
  reading h1 ("L1 k step" 0, 1, 2, …).
- h1 mismatches = 0.

### 04_logits_and_argmax.png: final logits and class

![](screenshots/mlp_net/04_logits_and_argmax.png)

- FC3 ends at "L2 k step" 127, then `l2_out_we` writes the 10 logits.
- logit 0–9 = −9496 −7101 −10567 −11547 −12255 −2663 −9536 3228 −8897 **8658**, exactly
  python's logits for image 0.
- `pred_class` = **9**, the index of the largest logit (8658).
- Then `l2_done` → `done`, and the state goes DONE → IDLE.
- The checker shows golden pred 9, true label 9, and "correct" high.

---

## Cycle counts

The matmul engine does one input element per cycle for P outputs at once. So one
layer takes about ceil(N / P) × K cycles, where N = outputs and K = inputs, plus a small
pipeline overhead.

| design | formula | cycles |
|---|---|---|
| matmul dense, 4 × 128 × 10, P=4 | 4 rows × 3 groups × 128 = 1536 | 1545 |
| matmul zero skip | 3 × (65 + 62 + 66 + 80) = 819 | 828 |
| mlp_layer FC2, P=16 | 8 × 256 = 2048 | 2059 |
| mlp_net, P=16 | 16 × 784 + 8 × 256 + 1 × 128 = 14720 | 14759 |
| mlp_net, P=8 / P=4 | 2× and 4× the work per layer | 29479 / 58791 |

Doubling P halves the cycle count, as expected.
