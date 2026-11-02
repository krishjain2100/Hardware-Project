# Fixing `[Synth 8-4767]` in `flatten_hwc`

> Historical note: `flatten_hwc.sv` belonged to the retired AudioCNN design and has been removed

## Warning being fixed

Vivado reported that `flatten_hwc.flat_mem_reg` could not be implemented as
BRAM or distributed RAM and was therefore dissolved into registers:

```text
WARNING: [Synth 8-4767] Trying to implement RAM 'flat_mem_reg' in registers.
RAM "flat_mem_reg" dissolved into registers
```

The source was `flat_mem` in `system_verilog/rtl/flatten_hwc.sv`. For AudioCNN
it contained `8 * 23 * 16 = 2,944` signed bytes, or 23,552 data bits.

## Why inference failed

The old implementation first copied every valid HWC input lane into
`flat_mem`. It later produced a `P`-element output group with a combinational
loop that read `flat_mem[out_count+p]` for every lane `p`.

At `P=16`, this describes sixteen independent asynchronous reads from one
memory. Xilinx block RAM has synchronous reads and only a small fixed number
of ports, so this access pattern cannot map to BRAM. Vivado implemented the
array with registers and read multiplexers instead, causing the warning and
wasting FF/LUT resources.

## Change made

`flat_mem` and the separate full-buffer OUTPUT pass were removed. The module
is now a streaming repacker:

1. Read one packed HWC row from the synchronous source RAM.
2. Scan its lanes and ignore lanes whose input mask is zero.
3. Append each valid byte to a single `P`-byte staging register.
4. Pulse `out_group_we` for one cycle as soon as the staging row is full.
5. Continue until all `HEIGHT * WIDTH * CHANNELS` elements are emitted.

Only the current source row and current output row are stored. These are
ordinary `P`-lane registers, not a large multiported memory.

The EMIT state also remembers the current source lane. This matters when an
output boundary occurs inside a source row, such as `CHANNELS=16, P=32`: the
module emits the completed row and then resumes scanning the remaining lanes
instead of skipping or duplicating data.

## Why this removes the warning

There is no longer a `flat_mem` array for Vivado to infer. Consequently there
is no 2,944-byte memory with sixteen asynchronous read ports to dissolve into
registers. Storage associated with flattening drops from the complete feature
map to two `P`-byte row registers plus counters and control.

The downstream `mlp_core` interface is unchanged: it still receives the same
group address, lane mask, packed data and one-cycle write enable.

## Verification performed

The complete AudioCNN Python/RTL regression passed at every parallelism value
supported by `run_audio_cnn.sh`. All five runs produced the expected logits
`[320, -402, 6, -235, -12, -248, -6, 122, -255, 212]`.

| `P` | Result | Total AudioCNN cycles |
|---:|:---:|---:|
| 2 | PASS | 731,928 |
| 4 | PASS | 369,756 |
| 8 | PASS | 188,670 |
| 16 | PASS | 117,646 |
| 32 | PASS | 114,594 |

Commands used:

Run the AudioCNN regression for every supported parallelism value:

```bash
./system_verilog/run_audio_cnn.sh --p 2
./system_verilog/run_audio_cnn.sh --p 4
./system_verilog/run_audio_cnn.sh --p 8
./system_verilog/run_audio_cnn.sh --p 16
./system_verilog/run_audio_cnn.sh --p 32
```

## Synthesis verification still required

Rerun Vivado synthesis and confirm that neither `flat_mem_reg` nor its
`[Synth 8-4767]` warning appears. Compare AudioCNN LUT/FF/BRAM usage with the
frozen baseline; functional simulation alone cannot prove the synthesis
resource change.
