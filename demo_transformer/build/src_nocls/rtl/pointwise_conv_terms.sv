// Select pointwise input channels from packed feature words
module pointwise_conv_terms #(
    parameter int P=8, K_PAR=16, IN_C=64, OUT_C=64,
    parameter int TERM_AW=7, GROUP_AW=7,
    parameter int WORDS=(K_PAR+P-2)/P+1
) (
    input logic enable,
    input logic [TERM_AW-1:0] base_term,
    input logic [GROUP_AW-1:0] group_index,
    input logic [WORDS*P*8-1:0] input_words,
    output logic [WORDS-1:0][31:0] word_index,
    output logic [P*K_PAR-1:0][7:0] operands
);
    always_comb begin
        operands='0;
        for (int g=0; g<WORDS; g++)
            word_index[g]=int'(base_term)/P+g;
        for (int k=0; k<K_PAR; k++)
            for (int lane=0; lane<P; lane++)
                if (enable && int'(base_term)+k<IN_C && group_index*P+lane<OUT_C)
                    operands[k*P+lane]=input_words[
                        (((int'(base_term)+k)/P-int'(base_term)/P)*P+
                         (int'(base_term)+k)%P)*8+:8];
    end
endmodule
