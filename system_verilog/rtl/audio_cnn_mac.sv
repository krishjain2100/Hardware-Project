// One shared audio CNN reduction engine: P output channels, K_PAR terms each.
module audio_cnn_mac #(
    parameter int P=8,
    parameter int K_PAR=16
) (
    input logic [P*K_PAR-1:0][7:0] operands,
    input logic [P*K_PAR-1:0][7:0] weights,
    output logic signed [P-1:0][31:0] term_sum
);
    always_comb begin
        term_sum='0;
        for (int lane=0; lane<P; lane++)
            for (int k=0; k<K_PAR; k++)
                term_sum[lane]=term_sum[lane] +
                    $signed(operands[k*P+lane])*$signed(weights[k*P+lane]);
    end
endmodule
