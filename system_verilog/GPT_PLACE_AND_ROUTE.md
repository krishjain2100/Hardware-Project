# GPT Place and Route Results

Every number here comes from the placed and routed `gpt_decoder_top`. Synthesis estimates and simulation
cycle counts are in [`TRANSFORMER_BENCHMARK.md`](TRANSFORMER_BENCHMARK.md).

> [!IMPORTANT]
> **GPT meets 100 MHz after place and route.**
>
> | Setup WNS | Routed Fmax | Hold WHS | Routing errors | LUT | FF | BRAM | DSP | Power (estimate) |
> |---:|---:|---:|---:|---:|---:|---:|---:|---:|
> | **+1.726 ns** | **120.9 MHz** | +0.010 ns | **0** | 106,965 | 47,493 | 152.5 | 448 | 4.533 W |

## Run

| Item | Value |
|---|---|
| Design | `gpt_decoder_top`, `P = 16`, final RTL (`DIV_CYCLES = 4`), trained tables in `mem/gpt/` |
| FPGA | `xcu250-figd2104-2L-e` |
| Tool | Vivado 2022.1, batch mode, on `vivado.cse.iitd.ac.in` |
| Clock constraint | 10.000 ns (100 MHz) |
| Script | [`vivado/benchmark_module_impl.tcl`](vivado/benchmark_module_impl.tcl) |
| Steps | `opt_design`, `place_design`, `phys_opt_design`, `route_design` |
| Date | Night of 29 to 30 October 2026 |
| Local reports (gitignored) | `benchmark_results/tx_T12dc4_impl_xcu250_2L_100mhz/gpt_decoder_top/` |

The run is out of context, because the top has 757 ports and the package has 676 pins. The clock port is
declared as driven by a global clock buffer (`HD.CLK_SRC`), so clock routing and skew are modelled.

## Timing

| Metric | Value |
|---|---:|
| Setup WNS | **+1.726 ns** |
| Critical path (`10 - WNS`) | 8.274 ns |
| Routed Fmax (`1000 / critical path`) | **120.9 MHz** |
| Setup TNS | 0.000 ns |
| Setup failing endpoints | 0 of 115,433 |
| Hold WHS | +0.010 ns |
| Hold THS | 0.000 ns |
| Hold failing endpoints | 0 of 115,433 |
| Pulse width WPWS | +4.458 ns |
| Setup WNS after placement | +2.331 ns |
| Lost between placement and final routing | 0.605 ns |

### Worst setup path

| Item | Value |
|---|---|
| Slack | +1.726 ns |
| Source | `u_decoder/u_mhsa/gen_heads[1].u_head/u_softmax/exp_sum_reg[6]` |
| Destination | `u_decoder/u_mhsa/gen_heads[1].u_head/u_softmax/div_rem_reg[11][2]` |
| Data-path delay | 8.280 ns |
| Logic delay | 3.393 ns (41.0%) |
| Routing delay | 4.887 ns (59.0%) |
| Logic levels | 25 (CARRY8 = 14, LUT3 = 6, LUT4 = 4, LUT5 = 1) |
| Clock path skew | 0.016 ns |

This is one 6-step softmax divider stage. The 10 worst setup paths have slacks of 1.726, 1.747, 1.751,
1.760, 1.762, 1.768, 1.773, 1.774, 1.778 and 1.793 ns, so they sit within 0.07 ns of each other.

### Worst hold path

| Item | Value |
|---|---|
| Slack | +0.010 ns |
| Source | `u_decoder/u_mhsa/gen_heads[3].u_head/u_softmax/u_post_proc/out_group_q_reg[1][5]` |
| Destination | `u_decoder/u_mhsa/gen_heads[3].u_head/u_softmax/out_data_reg[1][5]` |

A small positive hold slack is normal after routing, because the router adds only enough delay to meet hold.

## Routing

| Metric | Value |
|---|---:|
| Routable nets | 183,247 |
| Fully routed nets | 183,247 |
| Nets with routing errors | 0 |
| Node overlaps | 0 |
| Global vertical routing utilization | 1.14% |
| Global horizontal routing utilization | 1.39% |
| Critical warnings in the log | 0 |

## Utilization

| Resource | Used | Device | % of device |
|---|---:|---:|---:|
| CLB LUTs | 106,965 | 1,728,000 | 6.19 |
| LUT as logic | 106,796 | 1,728,000 | 6.18 |
| LUT as shift register | 169 | 791,040 | 0.02 |
| CLB registers | 47,493 | 3,456,000 | 1.37 |
| CLBs | 22,902 | 216,000 | 10.60 |
| CARRY8 | 13,567 | 216,000 | 6.28 |
| F7 muxes | 307 | 864,000 | 0.04 |
| F8 muxes | 121 | 432,000 | 0.03 |
| BRAM tiles | 152.5 | 2,688 | 5.67 |
| RAMB36 | 144 | 2,688 | 5.36 |
| RAMB18 | 17 | 5,376 | 0.32 |
| DSPs | 448 | 12,288 | 3.65 |

The whole design was placed in one of the device's four super logic regions (SLR0), where it uses 42.41% of
the CLBs and 24.76% of the LUTs. It has 859 unique control sets.

## Power

These are Vivado's routed estimates (confidence level Medium), with default switching activity and no
simulation activity file. They are not board measurements.

| Total on-chip | Dynamic | Device static | Junction temperature |
|---:|---:|---:|---:|
| **4.533 W** | 1.559 W | 2.975 W | 27.4 °C |

| Component | Power (W) |
|---|---:|
| CLB logic | 0.593 |
| Signals | 0.453 |
| Block RAM | 0.300 |
| DSPs | 0.116 |
| Clocks | 0.097 |

| Instance | Dynamic power (W) |
|---|---:|
| `u_decoder` (whole block) | 1.171 |
| `u_decoder/u_mhsa` | 0.738 |
| each attention head in `u_mhsa` | 0.174 to 0.177 |
| `u_decoder/u_ln2` | 0.156 |
| `u_decoder/u_ln1` | 0.149 |
| `u_decoder/u_ffn` | 0.087 |
| `u_embed` | 0.183 |
| `u_lm_head` | 0.040 |
| `u_buf_a`, `u_buf_b` | 0.005 each |

## Tool runtime

| Step | Elapsed |
|---|---:|
| `opt_design` | 2 min 14 s |
| `place_design` | 15 min 19 s |
| `phys_opt_design` | 38 s |
| `route_design` | 12 min 8 s |

## Limits

- The ports are unconstrained, so only register-to-register paths are timed. I/O timing is not checked.
- This is one copy of `gpt_decoder_top` alone, not `unified_accelerator_top`.
- Nothing has been run on a board.
- Per-instance LUT, FF, BRAM and DSP counts are not listed, because the local hierarchical report is post-synthesis. A routed version needs a new report from `post_route.dcp`, which is on the server.

## Reproduce

From the repository root, with Vivado 2022.1:

```bash
out=benchmark_results/tx_T12dc4_impl_xcu250_2L_100mhz/gpt_decoder_top
mkdir -p $out
vivado -mode batch -log $out/vivado.log -journal $out/vivado.jou \
  -source system_verilog/vivado/benchmark_module_impl.tcl \
  -tclargs xcu250-figd2104-2L-e gpt_decoder_top 16 10.0 $out
```
