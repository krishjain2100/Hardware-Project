// Streaming global average for one group of nonnegative feature channels.
// The caller supplies up to K_PAR positions per valid cycle, then reads the
// averaged group after the last valid cycle. start resets the group sum.
module audio_global_avg_pool #(
    parameter int P=8,
    parameter int K_PAR=16,
    parameter int POSITIONS=125
) (
    input logic clk,
    input logic reset,
    input logic start,
    input logic term_valid,
    input logic [P*K_PAR-1:0][7:0] operands,
    input logic [K_PAR-1:0] term_mask,
    output logic [P-1:0][7:0] averaged
);
    // ReLU bounds each input to 0..127, so 125*127+62 fits in 14 bits.
    localparam int SUM_W=$clog2(POSITIONS*127+((POSITIONS-1)/2)+1);
    logic [SUM_W-1:0] sums [P];
    logic [SUM_W-1:0] partial [P];
    logic [SUM_W-1:0] rounded;
    always_comb begin
        for (int lane=0; lane<P; lane++) begin
            partial[lane]='0;
            for (int k=0; k<K_PAR; k++)
                if (term_mask[k])
                    partial[lane]=partial[lane]+SUM_W'(operands[k*P+lane]);
        end
    end
    always_ff @(posedge clk) begin
        if (reset || start)
            for (int lane=0; lane<P; lane++) sums[lane]<='0;
        else if (term_valid)
            for (int lane=0; lane<P; lane++) sums[lane]<=sums[lane]+partial[lane];
    end
    always_comb begin
        averaged='0;
        for (int lane=0; lane<P; lane++) begin
            rounded=sums[lane]+SUM_W'(POSITIONS/2);
            averaged[lane]=8'(rounded/POSITIONS);
        end
    end
endmodule
