module packedMaxPool #(
    parameter int DATA_WIDTH = 8,
    parameter int P = 16
)(
    input logic signed [P-1:0][DATA_WIDTH-1:0] inRow00,
    input logic signed [P-1:0][DATA_WIDTH-1:0] inRow01,
    input logic signed [P-1:0][DATA_WIDTH-1:0] inRow10,
    input logic signed [P-1:0][DATA_WIDTH-1:0] inRow11,
    output logic signed [P-1:0][DATA_WIDTH-1:0] outRow
);

    generate
        for (genvar i = 0; i < P; i++) begin : maxPool_gen
            maxPoolElement #(
                .DATA_WIDTH (DATA_WIDTH)
            ) u_maxPool (
                .in00 (inRow00[i]),
                .in01 (inRow01[i]),
                .in10 (inRow10[i]),
                .in11 (inRow11[i]),
                .out_data (outRow[i])
            );
        end
    endgenerate

endmodule