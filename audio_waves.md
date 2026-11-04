# AudioCNN waveform demo

Launch behavioral simulation with `tb_audio_stream` as top, then source `audio_waves.tcl`. It restarts, logs the selected signals, saves `t1_audio_flow.wcfg` beside the script, and runs to completion. If pasted into the console, it saves in the current directory.

The simplified view has 29 ungrouped signals: clock/start, engine completion pulses, each engine's state/layer/slot, slot-to-clip IDs, an overlap counter, result-valid/ID/prediction, and the twelve signed logits. Input/output addresses, lane masks, and detailed scheduling counters are omitted.

| What to explain | Signals to point to |
| --- | --- |
| Independent engines | `engine_0_state`, `engine_1_state`, `engine_2_state`: each engine progresses through its own FSM. Zoom in to distinguish rapid state transitions. |
| Layer reuse | Engine 0 runs layer 0; engine 1 runs layers 1–4; engine 2 runs layers 5–10. Layers 1–8 alternate depthwise and pointwise convolution, 9 is average pooling, and 10 is the classifier. |
| Different clips overlap | Compare active engine states and `engine_*_slot`. `sample_ids[slot]` identifies the clip in each reusable slot. Ignore stale layer/slot values while an engine is IDLE. |
| Measured overlap | `overlap_cycles` increases when engines 0/1 or 1/2 are simultaneously in TERM. It counts qualifying cycles, not arithmetic operations. |
| Handoffs | `stage_done` pulses at an engine's final assigned layer, not at every layer boundary. |
| Numerical validation | At `result_valid=1`, use `result_id` to choose the corresponding Python output row, then compare all twelve signed `rtl_logit_*` values in class order. `pred_class` is their winning index. Values before valid may be partial or from the previous clip. |

FSM: **IDLE (0) → INIT (1) → TERM (2) → MAC_WAIT (3) → WRITE (4)**. WRITE loops back to INIT for the next group/pixel/layer. Pooling skips MAC_WAIT. After their last layer, engines 0/1 return to IDLE; engine 2 enters **HOLD (5)** until result acceptance.

Say: “The three engines process different clips concurrently and reuse their arithmetic across layers. We show that overlap through their states and slots. Once result-valid is high, we compare every class score against Python.”

The three saved AudioCNN cases use an isolated `capture_top/run` hierarchy. Open each WDB with its same-named WCFG from `submission/wave_captures/20261104_182023/` locally or `/home/cs5240045/hardware demo/` on the VM. Changing the WCFG selection does not require rerunning the saved simulation.
