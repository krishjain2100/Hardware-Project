# Submitted GPT accuracy audit — 13 November 2026

The old **43.16% FP32 / 38.18% INT8** pair is not a verified accuracy comparison for the submitted model. This audit reproduces the old figures, decodes the actual submitted memories, and evaluates those weights on separate text. No submitted RTL, memory, vocabulary, or checkpoint was modified and no model was retrained.

## Results

Primary evaluation: 512 distinct unseen stories, one deterministically selected 32-token input window per story, **16,384 next-token prediction positions**. Window start positions are sampled uniformly within each story using seed 861. Context resets at each window; this is a 1–32-token-context evaluation, not unrestricted-context generation.

| Measurement | Submitted INT8 model |
|---|---:|
| Exact next-token accuracy, all positions | **28.15% (4,612 / 16,384)** |
| Top-5 next-token accuracy | **51.28%** |
| Top-10 next-token accuracy | **60.81%** |
| Targets mapped to `<unk>` | **13.96% (2,287 positions)** |
| Accuracy on in-vocabulary targets only | **32.72% (4,612 / 14,097)** |
| Top-5 on in-vocabulary targets only | **59.60%** |
| Empirical 95% story-bootstrap interval for all-position top-1 | **27.31–29.00%** |
| Unigram baseline, matching output-token suppression | **7.15%** |
| Bigram baseline, matching output-token suppression | **21.50%** |
| Unconstrained unigram / bigram (can output unknown) | **13.96% / 27.34%** |

The in-vocabulary score is supplementary: excluded unknown targets must not disappear from the main score. The model exceeds the matched-policy bigram baseline by **6.65 percentage points**. Unconstrained baselines can output `<unk>` while the submitted generator cannot, so their comparison has a policy mismatch. These measurements support learned context use and a working accelerator; they do not establish general-purpose language-model quality.

## What explains the absolute score?

1. **Exact next-token matching is strict.** For `the old`, predicting `man` instead of the recorded `lady` is counted wrong even though both can be reasonable. This is not a semantic or human-rated text-quality score. Some errors are also genuinely poor predictions; top-5/top-10 are supplemental ranking metrics, not proof of coherent output.
2. **A 512-token vocabulary loses information.** Words outside the vocabulary map to `<unk>` in both inputs and targets. The submitted LM-head bias for `<unk>` is -200,000, deliberately suppressing its generation; all 2,287 unknown targets were missed. Input unknowns also erase distinctions, but this audit does not isolate their causal contribution.
3. **Context and sample position matter.** On a separate deterministic sample of 512 unseen story openings, the same model scored **45.79%**. Random within-story windows scored **28.15%**; first-token predictions in those windows have no earlier story context. Evaluating only positions 17–32 yields **28.88%**, so short initial context does not explain the whole deficit. Opening-only evaluation is easier and should not be selected as the headline to improve the result.
4. **The remaining limit is mostly model behaviour, not fixed-point arithmetic.** A floating-point diagnostic built from the exact submitted quantised weights scored **28.17%**, versus **28.15%** for the integer model. It uses the same vocabulary and special-token suppression. This isolates the impact of integer activations/operators; it does **not** measure the loss from quantising original FP32 weights. The original unquantised checkpoint matching the submission was not located.

Model width/depth, training, vocabulary and context are plausible constraints. We did not retrain or perform depth/data ablations, so the audit does not establish which one caused how much error.

## Why the previous 38.18% was misleading

Using `system_verilog/mem/gpt/tinystories_fp32.pt`, its paired INT8 checkpoint, and the **first 128 overlapping windows of `TinyStories-subset.txt`** (stride 16) exactly reproduces all three saved values:

| Old reproduction | Result |
|---|---:|
| FP32 | 1,768 / 4,096 = **43.1640625%** |
| INT8 checkpoint | 1,564 / 4,096 = **38.18359375%** |
| Changed predictions | **1,211 / 4,096** |

This is the original training corpus, not an established held-out test. The training launcher downloads its data from a file named `TinyStories-valid.txt`, but a source file's name does not make text held out after it is used for training. The retained training procedure documents training on the entire 2 MB subset.

There is also an output-policy mismatch: the old FP32 model may predict `<unk>`, while the old INT8 export suppresses `<pad>`, `<unk>` and `<bos>`. With identical suppression applied to FP32, its score is **38.96484375%**, reducing the old gap from **4.98046875** to **0.78125 percentage points**. The difference in these gaps is an output-policy effect, not evidence of arithmetic degradation. This is still an old-checkpoint, training-corpus comparison and must not be presented as a submission result.

The submitted memories score **36.01%** on those exact old windows. They are a different model export: only **33,915 / 167,680** stored parameter entries match the old checkpoint's export. All 18 parameter arrays differ somewhere. The old FP32 checkpoint does reproduce its paired old INT8 checkpoint exactly using the current quantiser, confirming that the mismatch is with the submitted memories.

## Submitted-model floating-point diagnostic

We reconstructed floating weights from the actual submitted integer tables using their documented scales: embeddings /16, matrix weights /32, biases /512, LayerNorm gamma /16 and beta /4096. We then ran the existing floating-point architecture with those values and the same output-token suppression.

| Same quantised weights, different arithmetic | Top-1 | Top-5 |
|---|---:|---:|
| Floating-point operations | **28.1738%** | **51.4465%** |
| Submitted integer operations | **28.1494%** | **51.2817%** |

The top-1 difference is **0.0244 percentage points (four net correct predictions)**, not necessarily four changed predictions. There were 1,193 changed argmax predictions (7.28%) despite the similar aggregate accuracy. This is evidence of similar task accuracy, not identical floating-point and integer outputs. It is **not the original FP32-versus-INT8 quantisation comparison**, since the original unquantised weights are absent.

The historical evaluator also applied log-softmax directly to INT32 logits without dividing by their scale (512). Its reported infinite INT8 perplexity is therefore not a valid model-quality comparison. Even after correct scaling, all-target perplexity is dominated by deliberately suppressed `<unk>` targets. On in-vocabulary targets, the floating diagnostic's conditional score is 31.63 perplexity versus 31.94 for scaled integer logits; these are masked-target diagnostic scores, not whole-corpus perplexity.

## Data selection and provenance

- Integer inference loads all weights directly from `submission/05_GPT_TinyStories/HDL/mem/p16` through the submitted memory decoder.
- The vocabulary is the retained `demo_transformer/mem/gpt/vocab.json`, byte-identical to `system_verilog/data/tinystories/vocab.json`. Rebuilding the vocabulary from the original training subset gives the identical mapping.
- Evaluation source: `system_verilog/data/tinystories/TinyStories-valid-heldout.txt`.
- Exclusions check normalised whole-story hashes against **both** the original 2 MB training subset and the later `TinyStories-train-60MB.txt`. Selected 33-token raw-word windows are also checked for exact occurrence in either training corpus. 100 duplicate stories were excluded; selected windows had no exact training match. These checks do not rule out paraphrases.
- Story selection is deterministic: 1,024 evenly spaced eligible candidate indices, with the first 512 accepted; window offsets use seed 861. Thus it covers a specified portion of the held-out corpus, not a random sample of the entire dataset.
- Every selected story index, window offset, raw token, token ID and source-file SHA-256 is retained in `samples.json` and `provenance.json`.
- The NumPy integer evaluator matched the **submitted scalar Python reference on all 32 × 64 final hidden values** in each of four cases (three real windows and one random-ID stress case).

## RTL verification

**PASS: all 131,072 vocabulary logits and all 256 argmax token IDs matched exactly across eight held-out windows.** These are the first eight windows of the frozen primary sample, chosen before running RTL. The larger 16,384-position accuracy calculation uses the verified Python integer reference; the RTL subset is a correctness test, not a separate accuracy estimate. The testbench instantiates `gpt_decoder_top` from a hashed copy of the submitted sources and reads the submitted ROMs unchanged. It observes all 512 logits and the argmax for every checked position. After observing a prediction, the testbench replaces only the next feedback token with the ground-truth input, enabling teacher-forced evaluation through the cached decoder. This is explicit testbench stimulus, not a modification to the RTL's arithmetic or weights.

The RTL subset and the larger Python evaluation must be reported separately. Passing the subset does not mean all 16,384 positions were simulated in RTL.

## Training-script and checkpoint provenance follow-up

The training and export scripts are present: `system_verilog/train_tinystories.sh` launches `system_verilog/python/weight_gen/train_tinystories.py`. Its training loop uses FP32 parameters, then `quantize_weights` and `export_weights_to_mem` produce the hardware tables.

Git history establishes that checkpoint saving was **not present** in the 21 October (`ed840f0`) or 27 October (`3ee9a4b`) script. Commit `b966d7948b93fb292f6373ddb0fc8c944dca4697`, dated 28 October 2026, added both `torch.save` calls for the FP32 and INT8 checkpoints. Consequently, an earlier run could produce hardware memories without ever writing a floating-point checkpoint; no file deletion is necessary to explain that situation. This is a supported possible explanation, not proof of the exact training run behind the current memories.

The retained `system_verilog/mem/gpt/tinystories_fp32.pt` has a filesystem modification time of 29 October 2026. Five local GPT checkpoint candidates were previously compared with the hardware tables, without an exact match. Applying the historical quantisers from `ed840f0`, `3ee9a4b`, `b966d79`, `0f546bd`, and the current script to that retained checkpoint also yields no exact match for any of the 12 non-LayerNorm parameter arrays. Thus the mismatch cannot be explained solely by those exporter revisions or LayerNorm handling. Results are recorded in `historical_exporter_search.json` alongside the existing evaluation artifacts.

The current hardware token-embedding file has SHA-256 `311e7332a774117d53769946f84aa3a5d5bbd7dcc7af6b4616ffecf20595b8c7`, identical to the file committed in `626a06c` on 2 November. The exact originating training run and matching pre-quantisation checkpoint remain unverified. No training, checkpoint replacement, or hardware-memory changes were performed in this follow-up.

## Reproduce

From the repository root (use a new output directory; completed results are never overwritten):

```sh
python3 testing/evaluate_submitted_gpt.py --out benchmark_results/gpt_accuracy_new --stories 512
python3 testing/diagnose_submitted_gpt.py --out benchmark_results/gpt_accuracy_new
python3 testing/verify_submitted_gpt_rtl.py --evaluation benchmark_results/gpt_accuracy_new --samples 8 --jobs 4
```

Primary artifacts: `benchmark_results/gpt_submission_accuracy_20261113_uniform/`.
Opening-only diagnostic: `benchmark_results/gpt_submission_accuracy_20261113/`.
The primary directory contains metrics, complete logits, samples, errors, historical reproduction, diagnostic results, source/data hashes, and the full-top RTL testbench and compile command. Large outputs are kept in the ignored benchmark directory.

## Recovery attempts

A subsequent search and four isolated training reproductions did not recover an exact FP32 source for the hardware tables. The archived 4 November copy command explains the nearby checkpoint/table mismatch. Full provenance, commands, checkpoints, and comparison counts are recorded in `benchmark_results/gpt_fp32_recovery_20261113/README.md`. None of the newly trained candidates replaces the hardware weights or supplies its original FP32 baseline.
