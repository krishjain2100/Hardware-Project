---
name: estimate-fpga-synthesis
description: Estimate full-design FPGA resources from smaller Vivado module syntheses in this hardware project. Use when full synthesis is too slow and the task involves choosing physical submodules, collecting LUT/FF/BRAM/DSP reports, extrapolating totals, or documenting the estimate. Do not use module estimates as authoritative full-design timing.
---

# Estimate FPGA Synthesis Resources

Read [`system_verilog/SYNTHESIS_ESTIMATION.md`](../../../system_verilog/SYNTHESIS_ESTIMATION.md) before planning or reporting an estimate. Treat it as the project procedure.

## Required reasoning

Inspect the current RTL hierarchy and parameter overrides; do not rely on stale instance counts. Count physical instances, not logical neural-network layers or repeated FSM invocations. In particular, verify whether transformer layers are folded onto a reused block.

Choose one non-overlapping hierarchy cut. Never sum a parent module with descendants already included in that parent's synthesis result. Prefer the largest blocks that synthesize within the available time because standalone boundaries alter optimization and memory packing.

Keep part, Vivado version, clock, `P`, source revision, memory files, and architectural dimensions identical across runs. The existing module Tcl overrides only `P`; use an exact-parameter synthesis wrapper when other module defaults differ from the production instantiation.

Before using a result, check logs and reports for completion, numeric resource fields, missing initialization files, optimized-away logic, and changed RAM/ROM inference.

Compute LUT, CLB-register, BRAM-tile, and DSP estimates independently as the sum of each selected module's measured resources times its physical multiplicity, plus explicitly identified glue logic. Preserve fractional BRAM tiles. Show the inputs and arithmetic in a table.

Validate additivity with a synthesizable aggregate wrapper when feasible and use the measured discrepancy as the uncertainty basis. If no validation can be run, state that hierarchy error is unmeasured; do not invent a confidence margin.

Do not add or extrapolate WNS, delay, or Fmax. Standalone timing is only a module-level indicator because full-design routing and fanout are absent.

Label extrapolated totals as estimates and preserve raw report paths. Do not modify existing benchmark ledgers unless the user requests it, and do not launch a potentially long Vivado run unless the requested task includes running synthesis.
