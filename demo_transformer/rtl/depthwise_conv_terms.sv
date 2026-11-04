// A depthwise term reads the same spatial position from each lane's channel
module depthwise_conv_terms #(
    parameter int P=8, K_PAR=16, CHANNELS=64,
    parameter int PIX_AW=7, TERM_AW=7, GROUP_AW=7,
    parameter int IN_H=25, IN_W=5, OUT_W=5,
    parameter int K_H=3, K_W=3,
    parameter int STRIDE_Y=1, STRIDE_X=1,
    parameter int PAD_TOP=1, PAD_LEFT=1
) (
    input logic enable,
    input logic [PIX_AW-1:0] output_pixel,
    input logic [TERM_AW-1:0] base_term,
    input logic [GROUP_AW-1:0] group_index,
    input logic [K_PAR*P*8-1:0] input_words,
    output logic [K_PAR-1:0] valid,
    output logic [K_PAR-1:0][31:0] input_index,
    output logic [P*K_PAR-1:0][7:0] operands
);
    always_comb begin
        operands='0;
        for (int k=0; k<K_PAR; k++) begin
            int term_id, in_y, in_x;
            term_id=int'(base_term)+k;
            in_y=(int'(output_pixel)/OUT_W)*STRIDE_Y+term_id/K_W-PAD_TOP;
            in_x=(int'(output_pixel)%OUT_W)*STRIDE_X+term_id%K_W-PAD_LEFT;
            valid[k]=(term_id<K_H*K_W && in_y>=0 && in_y<IN_H &&
                      in_x>=0 && in_x<IN_W);
            input_index[k]=valid[k] ? in_y*IN_W+in_x : 0;
            for (int lane=0; lane<P; lane++)
                if (enable && valid[k] && group_index*P+lane<CHANNELS)
                    operands[k*P+lane]=input_words[k*P*8+lane*8+:8];
        end
    end
endmodule
