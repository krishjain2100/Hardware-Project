// Address one convolution term with zero (SAME) padding at the boundaries.
// An invalid term contributes zero and must not read feature memory.
module audio_conv_address #(
    parameter int K_PAR=16,
    parameter int IN_H=25,
    parameter int IN_W=5,
    parameter int OUT_W=5,
    parameter int K_H=3,
    parameter int K_W=3,
    parameter int STRIDE_Y=1,
    parameter int STRIDE_X=1,
    parameter int PAD_TOP=1,
    parameter int PAD_LEFT=1
) (
    input logic [6:0] output_pixel,
    input logic [6:0] base_term,
    output logic [K_PAR-1:0] valid,
    output logic [K_PAR-1:0][31:0] input_index
);
    always_comb begin
        for (int k=0; k<K_PAR; k++) begin
            int term_index, out_y, out_x, in_y, in_x;
            term_index=int'(base_term)+k;
            out_y=output_pixel/OUT_W;
            out_x=output_pixel%OUT_W;
            in_y=out_y*STRIDE_Y+term_index/K_W-PAD_TOP;
            in_x=out_x*STRIDE_X+term_index%K_W-PAD_LEFT;
            valid[k]=(term_index>=0 && term_index<K_H*K_W &&
                      in_y>=0 && in_y<IN_H && in_x>=0 && in_x<IN_W);
            input_index[k]=valid[k] ? in_y*IN_W+in_x : 0;
        end
    end
endmodule
