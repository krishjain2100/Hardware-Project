`ifndef CNN_PARAMS_SVH
`define CNN_PARAMS_SVH

// Input image (28x28 MNIST images must be zero-padded to 32x32).
`define CNN_IN_H          32
`define CNN_IN_W          32
`define CNN_IN_C          1

// Convolution 1: 32x32x1 -> 28x28x6, followed by ReLU.
`define CNN_C1_OUT_C      6
`define CNN_C1_KERNEL     5
`define CNN_C1_STRIDE     1
`define CNN_C1_PADDING    0
`define CNN_C1_RELU       1

// Max-pool 1: 28x28x6 -> 14x14x6.
`define CNN_P1_KERNEL     2
`define CNN_P1_STRIDE     2

// Convolution 2: 14x14x6 -> 10x10x16, followed by ReLU.
`define CNN_C2_OUT_C      16
`define CNN_C2_KERNEL     5
`define CNN_C2_STRIDE     1
`define CNN_C2_PADDING    0
`define CNN_C2_RELU       1

// Max-pool 2: 10x10x16 -> 5x5x16.
`define CNN_P2_KERNEL     2
`define CNN_P2_STRIDE     2

// Convolution 3: 5x5x16 -> 1x1x120, followed by ReLU.
`define CNN_C3_OUT_C      120
`define CNN_C3_KERNEL     5
`define CNN_C3_STRIDE     1
`define CNN_C3_PADDING    0
`define CNN_C3_RELU       1

// Fully connected classifier: 120 -> 84 -> 10.
`define CNN_FC1_IN        120
`define CNN_FC1_OUT       84
`define CNN_FC1_RELU      1

`define CNN_FC2_IN        84
`define CNN_FC2_OUT       10
`define CNN_FC2_RELU      0

`define CNN_CLASSES       10

`endif
