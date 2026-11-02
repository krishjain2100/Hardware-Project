# Demo: Execution (Before Demo Day) - List

**Your names and entry numbers:** ____________________________________________

| No. | Scenario (Diff. models etc.) | Type (Behav./Postsynth.) | Purpose (msg/benefit) + any useful information | Remarks (for instructor) |
|---:|---|---|---|---|
| 1 | 3-layer INT8 MLP + **FashionMNIST** | Behav. | Show clothing-class prediction, FC1 → FC2 → FC3 activity, and zero RTL-versus-Python hidden-layer/logit mismatches. **2 min.** | |
| 2 | INT8 LeNet-5 + **MNIST** | Behav. | Show four digit predictions, Conv1/Conv2 overlap on the same and successive images, and 9,149-cycle first latency followed by 4,176-cycle result intervals in the three-slot stream. **3 min.** | |
| 3 | INT8 DS-CNN-S + **Speech Commands V1** | Behav. | Show `yes`, `no`, `on`, `off` clips entering the audio pipeline and ordered keyword results matching the integer reference. **2 min.** | |
| 4a | INT8 BERT encoder + **SST-2**: complete flow | Behav. | View `t1_bert_flow`. Top FSM EMBED (899 cycles) → ENC_L0 (51,499) → ENC_L1 (5,743) → CLASSIFY (6), with the one physical block reused for the embedding pass and both layers (`enc_layer_id`). Inside a layer: MHSA (4 heads in parallel: PROJ_Q/K/V → SCORES → ATTN_V, then W_O) → LN1 → FFN (FC1, FC2) → LN2, with one shared LayerNorm. The testbench prints the logits; the Python integer reference prints the same for the same input. **45 s.** | |
| 4b | INT8 BERT + **SST-2**: `[CLS]`-only last layer, off vs on | Behav. | Views `t3_bert_cls_off` / `t3_bert_cls_on`, same time scale. Layer 1 computes only the `[CLS]` row: ENC_L1 51,499 → 5,743 cycles, total 103,903 → 58,147 (1.79×), identical logits. PROJ_Q, scores and A·V drop to one row, but PROJ_K and PROJ_V stay at all 32 rows because `[CLS]` attends to every token. Built with and without (one-line patch), not a runtime switch. **45 s.** | |
| 4c | INT8 BERT + **SST-2**: one packed X RAM (FlightLLM-inspired), before vs after | Behav. | Views `t4_bert_before` / `t4_bert_after`. Before (`d1d1bbe`): L0_LOAD and L1_LOAD, 2,176 cycles each, copying activations one byte per cycle into four per-head X copies. After: the embedding pass and LN2 write one packed X RAM directly and all four heads read it in lockstep (identical `x_raddr`). −4,352 cycles; −6 BRAM quoted from Vivado. Paper-inspired: keeping activations on-chip and fusing the transfers is from FlightLLM; the single-RAM form is ours. **30 s.** | |
| 5a | INT8 GPT decoder + **TinyStories**: complete flow | Behav. | View `t1_gpt_flow`. Prefill of the 6-token prompt one position at a time (EMBED → DEC_L0 → DEC_L1 → ADVANCE, 3,458 cycles each, no LM head), then 5 generated tokens (+ LM_HEAD, 5,519 cycles each); `last_gen_token` changes at each `lm_done`. The testbench prints the generated tokens (9 40 53 66 26); the Python integer reference prints the same. **45 s.** | |
| 5b | INT8 GPT + **TinyStories**: KV cache on vs off | Behav. | Views `t2_gpt_kv_on` / `t2_gpt_kv_off`, same time scale; `kv_cache_en` is a runtime input. With the cache each pass computes one row (`num_rows` 1, `mm_c_row` stays 0) and writes the new K at `kt_row = cur_pos`; without it every token recomputes all 32 rows. DEC_L0 1,713 vs 51,499 cycles, 5,519 vs 105,959 per token, total 44,885 vs 529,795 (11.8×), same tokens. **1 min 15 s.** | |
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
