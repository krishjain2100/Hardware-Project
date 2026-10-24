# Find AI hardware optimization papers

> we need to use some research papers for optimziging shit
>
> the code is at @system_verilog/
>
> we have cnn, matmul, mlp, transformers and stuff
>
> we are plalning on having a wrapper that will redirect requests to one of the models and then retun the output
>
> we need some techniques for optimization
>
> find me some reserach papers and stuff for this pls&#x20;
>
> use the skill [$ai-hardware-research](./.agents/skills/ai-hardware-research/SKILL.md)

<details><summary>6 previous messages</summary>

> I’m using the **ai-hardware-research** skill to inspect your RTL and find papers whose techniques fit it. I’ll focus on compute reuse, buffering, precision, and how the wrapper could coordinate the accelerators.
>
> <details><summary>Explored 4 files, ran 3 commands, searched the web</summary>
>
> <details><summary>Explored a file</summary>
>
> - Read `./.agents/skills/ai-hardware-research/SKILL.md`
>
> </details>
>
> - Ran `pwd && rg --files -g 'AGENTS.md' -g '*.sv' -g '*.v' -g '*README*' -g '*SKILL.md'`
>
> Searched the web for `Eyeriss row stationary dataflow energy efficient accelerator convolutional neural networks ISCA 2016 pdf ...`
>
> <details><summary>Explored 3 files</summary>
>
> - Read `./system_verilog/rtl/matmul.sv`
> - Read `./system_verilog/rtl/convLayer.sv`
> - Read `./system_verilog/rtl/mac_array.sv`
>
> </details>
>
> - Ran `for p in /AGENTS.md /home/AGENTS.md /home/harit/AGENTS.md /home/harit/IITD/AGENTS.md /home/harit/IITD/sem5/AGENTS.md /home/harit/IITD/sem5/col8085/AGENTS.md AGENTS.md; do if [ -f "$p" ]; then cat "$p"; fi; done
> rg --files --hidden -g AGENTS.md -g '!\.git' system_verilog
> cat system_verilog/README.md system_verilog/BERT_README.md system_verilog/GPT_README.md`
>
> - Ran `rg -n 'module |parameter |K_PAR|matmul_v2|mac_array|localparam|always_comb| / | % |kv_cache|cls_only|single_token|softmax|layernorm' system_verilog/rtl/{matmul_v2,convLayer,mac_array,mhsa_core,attention_core,ffn_core,softmax,layernorm,decoder_block,encoder_block,mlp_core}.sv`
>
> Searched the web for `Optimizing FPGA based Accelerator Design for Deep Convolutional Neural Networks Chen Zhang FPGA 2015 pdf ...`
>
> <details><summary>Explored 4 files</summary>
>
> - Read `./system_verilog/rtl/mac_array.sv`
> - Read `./system_verilog/rtl/convLayer.sv`
> - Read `./system_verilog/rtl/matmul_v2.sv`
> - Read `./system_verilog/rtl/matmul_v2.sv`
>
> </details>
>
> Searched the web for `site.arxiv.org DNNExplorer 2020 ...`
>
> </details>
>
> Your RTL already uses INT8, an output-stationary MAC array, and GPT KV caching. The next useful targets are more parallel work along the reduction dimension, reuse of overlapping CNN windows, and less intermediate memory traffic.
>
> For the wrapper, there’s an important choice: routing to separate model blocks preserves their dedicated hardware; sharing a compute engine across models could reduce area, but requires scheduling and shared-memory control. I’m selecting papers that help evaluate both.
>
> <details><summary>Explored 2 files, a search, ran a command, searched the web</summary>
>
> Searched the web for `https://people.eecs.berkeley.edu/~ysshao/assets/papers/genc2021-dac.pdf`
>
> Searched the web for `"DNNExplorer" arxiv ...`
>
> Searched the web for `https://chenzhangsjtu.github.io/publications/`
>
> - Ran `sed -n '70,175p' system_verilog/rtl/softmax.sv
> sed -n '145,240p' system_verilog/rtl/layernorm.sv
> sed -n '145,180p' system_verilog/rtl/attention_core.sv
> sed -n '310,365p' system_verilog/rtl/attention_core.sv
> sed -n '98,150p' system_verilog/rtl/mhsa_core.sv
> rg -n 'relu|matmul_v2|SEQ_LEN|D_MODEL|NUM_LAYERS|parameter int P' system_verilog/rtl/ffn_core.sv system_verilog/rtl/gpt_decoder_top.sv
> rg --files --hidden -g AGENTS.md -g '!\.git' -g '*research*' -g '*synth*' -g '*.xdc' -g '*.tcl'
> git status --short`
>
> Searched the web for `'C4.'`
>
> Searched the web for `'61.62'`
>
> <details><summary>Explored 2 files, a search</summary>
>
> - Read `./system_verilog/rtl/softmax.sv`
> - Read `./system_verilog/rtl/attention_core.sv`
> - Searched for `parameter|K_PAR|40,876|Current limitations` in `README.md`
>
> </details>
>
> </details>
>
> I found two concrete targets in the transformer code: cached decoding still sizes attention operations to the full `SEQ_LEN`, and softmax expresses a variable division for every lane. These are worth testing before a larger redesign.
>
> The shortlist now covers shared compute, CNN data reuse, integer nonlinear functions, and attention buffering. FlashAttention is relevant for scaling up sequence length, but its extra control may not pay off for your current 32-token configuration.
>
> <details><summary>Searched the web</summary>
>
> Searched the web for `'NeurIPS'`
>
> Searched the web for `site.proceedings.neurips.cc/paper_files/paper/2022 "FlashAttention: Fast and Memory-Efficient Exact Attention"`
>
> </details>
</details>

**Start with Zhang et al. for compute parallelism, Eyeriss for data reuse, and Gemmini for the shared accelerator architecture.** These fit your code particularly well.

I used the research skill, inspected `system_verilog/`, and checked primary papers and author copies. I’ve focused on techniques transferable to SystemVerilog/FPGA designs without assuming a particular board.

Your code already has several useful optimizations:

- [matmul_v2.sv](./system_verilog/rtl/matmul_v2.sv:1) uses **INT8 inputs, INT32 accumulation, and output-stationary execution**: partial sums stay in the MAC lanes.
- [convLayer.sv](./system_verilog/rtl/convLayer.sv:80) generates convolution addresses directly, avoiding a separate expanded `im2col` matrix.
- The transformer implementation already includes KV caching and some compute sharing.

So the useful next steps go beyond simply adding INT8 or a cache.

**These are the seven papers I’d recommend, in reading order:**

1. **[Optimizing FPGA-based Accelerator Design for Deep Convolutional Neural Networks](https://chenzhangsjtu.github.io//files/2015-FPGA.pdf)** — Chen Zhang et al., **FPGA 2015**.

   Covers loop tiling, parallel execution, banked buffers, and overlapping memory transfers with computation. Its roofline analysis helps determine whether additional multipliers will help or just wait for memory.

   **Apply here:** introduce reduction parallelism alongside your existing output-channel parallelism `P`. Choose both using available memory bandwidth and FPGA resources. The paper uses floating-point arithmetic; the scheduling and buffering ideas transfer to your INT8 design.

2. **[Eyeriss: A Spatial Architecture for Energy-Efficient Dataflow for Convolutional Neural Networks](https://www.rle.mit.edu/eems/wp-content/uploads/2016/04/eyeriss_isca_2016.pdf)** — Yu-Hsin Chen, Joel Emer, Vivienne Sze, **ISCA 2016**.

   Introduces *row-stationary dataflow*, which reuses input pixels, weights, and partial sums close to the processing elements to reduce data movement.

   **Apply here:** add CNN line buffers and sliding-window registers. Adjacent stride-one 5×5 windows share 20 pixels; repeatedly fetching those overlapping pixels wastes bandwidth. This is a practical adaptation of its reuse principle, rather than a full reproduction of Eyeriss.

3. **[Gemmini: Enabling Systematic Deep-Learning Architecture Evaluation via Full-Stack Integration](https://people.eecs.berkeley.edu/~ysshao/assets/papers/genc2021-dac.pdf)** — Hasan Genc et al., **DAC 2021**.

   Combines configurable matrix compute, banked local memory, wider accumulator storage, and peripheral operations such as pooling and activation.

   **Apply here:** use it as the architecture reference for a common compute backend serving CNN, MLP, and transformer operators. Its system-level evaluation also explains why wrapper transfers and shared-memory contention must be measured alongside MAC performance.

4. **[DNNExplorer: A Framework for Modeling and Exploring a Novel Paradigm of FPGA-based DNN Accelerator](https://hanchenye.com/assets/pdfs/ICCAD20_DNNExplorer.pdf)** — Xiaofan Zhang et al., **ICCAD 2020**.

   Combines dedicated pipelined stages with a reusable compute engine. Early stages can stream partial results onward instead of waiting for an entire feature map.

   **Apply here:** investigate a hybrid design with a dedicated CNN window generator and shared matrix compute. The paper studies CNN layer partitioning; extending that idea across your different model families is your engineering experiment.

5. **[I-BERT: Integer-only BERT Quantization](https://proceedings.mlr.press/v139/kim21d.html)** — Sehoon Kim et al., **ICML 2021**.

   Provides integer approximations for Softmax, GELU, and LayerNorm, including polynomial exponential approximation and integer square root.

   **Apply here:** compare these methods with your existing exponential and reciprocal-square-root ROMs. Since your implementation is already integer-based, this is an **area/timing/accuracy comparison**, not an automatic quantization speedup. Your FFN currently uses ReLU, so GELU is relevant only if you change the model.

6. **[FlightLLM: Efficient Large Language Model Inference with a Complete Mapping Flow on FPGAs](https://arxiv.org/pdf/2401.03868)** — Shulin Zeng et al., **FPGA 2024**.

   Explores separate matrix-matrix and matrix-vector execution, structured sparsity, mixed precision, on-chip activation retention during decoding, and sequence-length-aware scheduling.

   **Apply here:** give prompt processing and single-token decoding different schedules, and avoid work on unused sequence positions. Its large-model, HBM-equipped FPGA setup is substantially different from your tiny GPT configuration; borrow mechanisms rather than its headline speedups.

7. **[FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://papers.neurips.cc/paper_files/paper/2022/file/67d57c32e20fd0a7a302cb81d36e40d5-Paper-Conference.pdf)** — Tri Dao et al., **NeurIPS 2022**.

   Tiles attention and maintains running softmax statistics, avoiding storage of the complete attention matrix in external memory.

   **Apply here:** investigate tiled attention if you increase sequence length. Your attention core currently stores score and probability matrices. At 32 tokens, those buffers are small, so extra control may outweigh savings. An INT8 adaptation also needs fresh numerical validation; mathematical equivalence does not guarantee bit-identical fixed-point results.

The reported results below illustrate the different evidence behind these ideas; **they are not a performance ranking**:

| Paper | Evaluation setup | Reported result | Interpretation |
|---|---|---|---|
| [Zhang et al.](https://chenzhangsjtu.github.io//files/2015-FPGA.pdf) | VC707 FPGA, FP32 CNN, 100 MHz, on-board implementation | 61.62 GFLOPS overall | Demonstrates balancing compute and memory; not directly comparable to your INT8 throughput. |
| [Eyeriss](https://www.rle.mit.edu/eems/wp-content/uploads/2016/04/eyeriss_isca_2016.pdf) | AlexNet dataflow energy analysis under matched area/parallelism constraints | 1.4–2.5× convolution energy efficiency versus compared dataflows | This ratio comes from dataflow analysis; fabricated-chip validation is separate evidence. |
| [I-BERT](https://proceedings.mlr.press/v139/kim21d.html) | RoBERTa, NVIDIA T4, INT8 versus FP32 | 2.4–4.0× inference speedup | GPU measurements support the numerical approach, not a predicted RTL speedup. |

For your wrapper, **routing requests and sharing hardware are separate architectural choices**. Instantiating every model and selecting one with a mux still retains all those model blocks. A shared backend requires model controllers to issue operations to common compute and memory resources.

I would keep your proposed router as the baseline, then compare it with a shared backend:

```text
request(model_id, input location, output location)
    → model controller / operation scheduler
    → shared matrix engine + activation memory
    → CNN pooling / transformer nonlinear units
    → response(request_id, status, output location)
```

That is a proposed adaptation inspired by Gemmini and DNNExplorer. Sharing can reduce area, but may increase latency or reduce concurrency. GPT requests also need explicit ownership and reset of KV-cache state.

**The experiments I’d actually prioritize are:**

1. **Add `K_PAR` reduction parallelism and CNN window reuse.**
   Your MAC array currently broadcasts one activation to `P` output lanes each cycle. For dense `M×K` by `K×N` multiplication, an idealized compute-cycle estimate is:

   \[
   C \approx M\left\lceil N/P\right\rceil\left\lceil K/K_{\text{PAR}}\right\rceil
   \]

   This excludes stalls and pipeline overhead. Supplying those MACs requires roughly `K_PAR` activations and `P × K_PAR` weights each cycle, so banking/widening memory is essential. Also measure lane utilization: LeNet Conv1 has only six output channels, so increasing `P` beyond six alone gives no additional useful output-channel parallelism.

2. **Trim cached attention to the valid context length.**
   In [attention_core.sv](./system_verilog/rtl/attention_core.sv:158), cached decoding reduces the query count to one, but score generation and attention-value multiplication still use full `SEQ_LEN` dimensions. Experiment with `cur_pos + 1` as the logical context length while preserving physical memory strides and masks. This is a concrete opportunity identified in your RTL.

3. **Compare softmax divider implementations.**
   [softmax.sv](./system_verilog/rtl/softmax.sv:217) expresses a variable division per lane. Compare the synthesized baseline with a shared multicycle divider, then with a shared reciprocal followed by multiplication. The latter is my proposed experiment, not a direct I-BERT implementation, and may change rounding.

4. **Compare separate versus shared compute under the same workloads.**
   Measure per-model latency, mixed-request throughput, waiting time, and resource usage. A useful project question is: **how much area can shared compute save before scheduling and memory contention erase the benefit?** Treat this as an experimental question, not an established novelty claim.

Change one mechanism at a time. Use RTL simulation for cycles and correctness; synthesis and place-and-route for DSP/LUT/FF/BRAM usage and achievable clock; board measurements for actual power. Preserve bit-exact results for scheduling changes, and evaluate task accuracy separately for numerical changes—your CNN documentation currently describes deterministic verification weights, which cannot establish classification accuracy.

*I inspected relevant architecture, algorithm, and evaluation sections of all seven full-text papers. I did not rerun your simulations or synthesize the RTL; the proposed benefits remain hypotheses to measure.*
