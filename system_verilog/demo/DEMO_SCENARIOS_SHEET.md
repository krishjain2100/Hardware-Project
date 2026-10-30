# Demo: Execution (Before Demo Day) - List

**Your names and entry numbers:** ____________________________________________

| No. | Scenario (Diff. models etc.) | Type (Behav./Postsynth.) | Purpose (msg/benefit) + any useful information | Remarks (for instructor) |
|---:|---|---|---|---|
| 1 | 3-layer INT8 MLP + **FashionMNIST** | Behav. | Show clothing-class prediction, FC1 → FC2 → FC3 activity, and zero RTL-versus-Python hidden-layer/logit mismatches. **2 min.** | |
| 2 | INT8 LeNet-5 + **MNIST** | Behav. | Show four digit predictions, Conv1/Conv2 overlap on the same and successive images, and 9,149-cycle first latency followed by 4,176-cycle result intervals in the three-slot stream. **3 min.** | |
| 3 | INT8 DS-CNN-S + **Speech Commands V1** | Behav. | Show `yes`, `no`, `on`, `off` clips entering the audio pipeline and ordered keyword results matching the integer reference. **2 min.** | |
| 4 | INT8 BERT encoder + **SST-2** | Behav. | Show embedding → two encoder passes → sentiment logits, including the final-layer `[CLS]` computation and Python-reference match. **2 min.** | |
| 5 | INT8 GPT decoder + **TinyStories** | Behav. | Show KV-cache-enabled autoregressive steps and the generated token IDs matching the Python reference. **2 min.** | |
| 6 | LeNet-5 architecture + **deterministic 32×32 validation images** | Behav. | Compare `P=4/8/16` at `K_PAR=8/8/8`, then `K_PAR=8/8/8`, `5/8/3`, and `5/8/2` at `P=8`. Show the latency/throughput tradeoff while all test vectors pass. These sweep inputs are validation fixtures, not MNIST images. **3 min.** | |
| 7 | **Unified accelerator top**: MLP + FashionMNIST; LeNet-5 + MNIST-shaped validation image; DS-CNN-S + Speech Commands V1; BERT + SST-2; GPT + TinyStories | Behav. | **Optional if time remains.** Run `model_sel=000` through `100` sequentially through the single `unified_accelerator_top` interface using `WAVE=1 bash system_verilog/run_unified_accelerator.sh all` (`P=8`). Show selected-engine activity, per-workload outputs, and the final all-workloads PASS banner. **Up to 4 min.** | |

**Core demo:** 14 minutes for scenarios 1–6, 1 minute for the architecture
introduction, and 1 minute for the closing summary = **16 minutes**. Use the
remaining **up to 4 minutes** for scenario 7 only if time permits; otherwise
skip it. The full slot is **20 minutes**.

Behavioral simulation is used for every scenario. The LeNet P/K comparison
uses cycle measurements; a waveform alone does not establish FPGA area or
timing. The executable commands and GTKWave views are in
[WAVEFORM_DEMO.md](WAVEFORM_DEMO.md).
