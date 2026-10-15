`ifndef CNN_PARAMS_SVH
`define CNN_PARAMS_SVH

// Fixed LeNet-5 topology.  DATA_WIDTH and P remain module parameters.

// Input image (28x28 MNIST image, zero-padded to 32x32).
`define CNN_IN_H          32
`define CNN_IN_W          32
`define CNN_IN_C          1
`define CNN_IN_DEPTH      (`CNN_IN_H * `CNN_IN_W * `CNN_IN_C)

// Conv1: 32x32x1 -> 28x28x6, followed by ReLU.
`define CNN_C1_OUT_C      6
`define CNN_C1_KERNEL     5
`define CNN_C1_STRIDE     1
`define CNN_C1_PADDING    0
`define CNN_C1_OUT_H      (((`CNN_IN_H + 2*`CNN_C1_PADDING - `CNN_C1_KERNEL) / `CNN_C1_STRIDE) + 1)
`define CNN_C1_OUT_W      (((`CNN_IN_W + 2*`CNN_C1_PADDING - `CNN_C1_KERNEL) / `CNN_C1_STRIDE) + 1)
`define CNN_C1_OUT_DEPTH  (`CNN_C1_OUT_H * `CNN_C1_OUT_W * `CNN_C1_OUT_C)

// Pool1: 28x28x6 -> 14x14x6.
`define CNN_P1_KERNEL     2
`define CNN_P1_STRIDE     2
`define CNN_P1_OUT_H      (((`CNN_C1_OUT_H - `CNN_P1_KERNEL) / `CNN_P1_STRIDE) + 1)
`define CNN_P1_OUT_W      (((`CNN_C1_OUT_W - `CNN_P1_KERNEL) / `CNN_P1_STRIDE) + 1)
`define CNN_P1_OUT_C      `CNN_C1_OUT_C
`define CNN_P1_OUT_DEPTH  (`CNN_P1_OUT_H * `CNN_P1_OUT_W * `CNN_P1_OUT_C)

// Conv2: 14x14x6 -> 10x10x16, followed by ReLU.
`define CNN_C2_IN_C       `CNN_P1_OUT_C
`define CNN_C2_OUT_C      16
`define CNN_C2_KERNEL     5
`define CNN_C2_STRIDE     1
`define CNN_C2_PADDING    0
`define CNN_C2_OUT_H      (((`CNN_P1_OUT_H + 2*`CNN_C2_PADDING - `CNN_C2_KERNEL) / `CNN_C2_STRIDE) + 1)
`define CNN_C2_OUT_W      (((`CNN_P1_OUT_W + 2*`CNN_C2_PADDING - `CNN_C2_KERNEL) / `CNN_C2_STRIDE) + 1)
`define CNN_C2_OUT_DEPTH  (`CNN_C2_OUT_H * `CNN_C2_OUT_W * `CNN_C2_OUT_C)

// Pool2: 10x10x16 -> 5x5x16.
`define CNN_P2_KERNEL     2
`define CNN_P2_STRIDE     2
`define CNN_P2_OUT_H      (((`CNN_C2_OUT_H - `CNN_P2_KERNEL) / `CNN_P2_STRIDE) + 1)
`define CNN_P2_OUT_W      (((`CNN_C2_OUT_W - `CNN_P2_KERNEL) / `CNN_P2_STRIDE) + 1)
`define CNN_P2_OUT_C      `CNN_C2_OUT_C
`define CNN_P2_OUT_DEPTH  (`CNN_P2_OUT_H * `CNN_P2_OUT_W * `CNN_P2_OUT_C)

// Conv3: 5x5x16 -> 1x1x120, followed by ReLU.
`define CNN_C3_IN_C       `CNN_P2_OUT_C
`define CNN_C3_OUT_C      120
`define CNN_C3_KERNEL     5
`define CNN_C3_STRIDE     1
`define CNN_C3_PADDING    0
`define CNN_C3_OUT_H      (((`CNN_P2_OUT_H + 2*`CNN_C3_PADDING - `CNN_C3_KERNEL) / `CNN_C3_STRIDE) + 1)
`define CNN_C3_OUT_W      (((`CNN_P2_OUT_W + 2*`CNN_C3_PADDING - `CNN_C3_KERNEL) / `CNN_C3_STRIDE) + 1)
`define CNN_C3_OUT_DEPTH  (`CNN_C3_OUT_H * `CNN_C3_OUT_W * `CNN_C3_OUT_C)

// Fully-connected classifier: 120 -> 84 -> 10.
`define CNN_FC1_IN        `CNN_C3_OUT_DEPTH
`define CNN_FC1_OUT       84
`define CNN_FC2_IN        `CNN_FC1_OUT
`define CNN_FC2_OUT       10
`define CNN_CLASSES       `CNN_FC2_OUT

`endif
