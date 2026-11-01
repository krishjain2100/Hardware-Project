`timescale 1ns / 1ps
// waveform dumps for the transformer optimisation runs, compiled as a second
// simulation root next to an existing testbench, which then needs no edits.
// enabled with +optwave=path/to/trace.fst.
// -DCURRENT adds signals that only exist after the optimisations.

module opt_probe_bert;
    reg [1023:0] wave_file;
    initial if ($value$plusargs("optwave=%s", wave_file)) begin
        $dumpfile(wave_file);
        $dumpvars(0, tb_bert_encoder_top.ap_start, tb_bert_encoder_top.fsm_state,
                  tb_bert_encoder_top.total_cycles, tb_bert_encoder_top.ap_done,
                  tb_bert_encoder_top.prediction,
                  tb_bert_encoder_top.logit_neg, tb_bert_encoder_top.logit_pos,
                  tb_bert_encoder_top.dut.enc_layer_id, tb_bert_encoder_top.dut.enc_busy,
                  tb_bert_encoder_top.dut.enc_is_last_layer, tb_bert_encoder_top.dut.cls_busy,
                  tb_bert_encoder_top.dut.u_encoder.state,
                  tb_bert_encoder_top.dut.u_encoder.u_ffn.state,
                  tb_bert_encoder_top.dut.u_encoder.u_mhsa.gen_heads[0].u_head.state,
                  tb_bert_encoder_top.dut.u_encoder.u_mhsa.gen_heads[0].u_head.mm_c_row);
`ifdef CURRENT
        $dumpvars(0, tb_bert_encoder_top.dut.u_encoder.u_ln.en,
                  tb_bert_encoder_top.dut.u_encoder.u_ln.sel_embed,
                  tb_bert_encoder_top.dut.u_encoder.u_ln.sel_ln2);
`endif
    end
endmodule

module opt_probe_gpt;
    reg [1023:0] wave_file;
    initial if ($value$plusargs("optwave=%s", wave_file)) begin
        $dumpfile(wave_file);
        $dumpvars(0, tb_gpt_decoder_top.start, tb_gpt_decoder_top.kv_cache_en,
                  tb_gpt_decoder_top.fsm_state, tb_gpt_decoder_top.cur_pos_out,
                  tb_gpt_decoder_top.gen_tokens_count, tb_gpt_decoder_top.last_gen_token,
                  tb_gpt_decoder_top.total_cycles, tb_gpt_decoder_top.ap_done,
                  tb_gpt_decoder_top.dut.dec_layer_id, tb_gpt_decoder_top.dut.dec_busy,
                  tb_gpt_decoder_top.dut.lm_busy,
                  tb_gpt_decoder_top.dut.u_decoder.state,
                  tb_gpt_decoder_top.dut.u_decoder.u_ffn.state,
                  tb_gpt_decoder_top.dut.u_decoder.u_mhsa.gen_heads[0].u_head.state,
                  tb_gpt_decoder_top.dut.u_decoder.u_mhsa.gen_heads[0].u_head.mm_c_row);
`ifdef CURRENT
        $dumpvars(0, tb_gpt_decoder_top.dut.u_decoder.u_ln.en,
                  tb_gpt_decoder_top.dut.u_decoder.u_ln.sel_embed,
                  tb_gpt_decoder_top.dut.u_decoder.u_ln.sel_ln2);
`endif
    end
endmodule

// around the existing self-checking tb_attention
module opt_probe_attention;
    reg [1023:0] wave_file;
    initial if ($value$plusargs("optwave=%s", wave_file)) begin
        $dumpfile(wave_file);
        $dumpvars(0, tb_attention.clk, tb_attention.start, tb_attention.done,
                  tb_attention.dut.state, tb_attention.dut.mm_c_valid, tb_attention.dut.mm_c_row,
                  tb_attention.dut.kt_busy, tb_attention.dut.kt_row, tb_attention.dut.kt_k,
                  tb_attention.dut.sm_start, tb_attention.dut.sm_done,
                  tb_attention.dut.sm_active, tb_attention.dut.a_we);
    end
endmodule

// around the existing self-checking tb_classifier_head
module opt_probe_classifier;
    reg [1023:0] wave_file;
    initial if ($value$plusargs("optwave=%s", wave_file)) begin
        $dumpfile(wave_file);
        $dumpvars(0, tb_classifier_head.clk, tb_classifier_head.start, tb_classifier_head.done,
                  tb_classifier_head.dut.state, tb_classifier_head.logit_neg,
                  tb_classifier_head.logit_pos, tb_classifier_head.prediction,
                  tb_classifier_head.dut.part_neg, tb_classifier_head.dut.acc_neg);
    end
endmodule
