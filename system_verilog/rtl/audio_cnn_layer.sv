// Parameters for one audio CNN convolution or classifier layer.
// Arithmetic engines are shared by pipeline stage; this module owns only the
// layer's weights and biases so adding a layer does not duplicate MAC hardware.
module audio_cnn_layer #(
    parameter int P=8,
    parameter int K_PAR=16,
    parameter int OUT_CHANNELS=64,
    parameter int TERMS=9,
    parameter W_FILE="",
    parameter B_FILE=""
) (
    input logic [6:0] group_index,
    input logic [6:0] term_index,
    output logic [P*K_PAR-1:0][7:0] weight_terms,
    output logic signed [P-1:0][31:0] bias_group
);
    // Output channel major, then reduction term, matching the exporter.
    (* rom_style="block" *) logic signed [7:0] weights [0:OUT_CHANNELS*TERMS-1];
    logic signed [31:0] biases [0:OUT_CHANNELS-1];
    initial begin
        if (W_FILE!="") $readmemh(W_FILE, weights);
        if (B_FILE!="") $readmemh(B_FILE, biases);
    end
    always_comb begin
        weight_terms='0;
        bias_group='0;
        for (int lane=0; lane<P; lane++) begin
            if (group_index*P+lane<OUT_CHANNELS) begin
                bias_group[lane]=biases[group_index*P+lane];
                for (int k=0; k<K_PAR; k++)
                    if (term_index+k<TERMS)
                        weight_terms[k*P+lane]=weights[(group_index*P+lane)*TERMS+term_index+k];
            end
        end
    end
endmodule
