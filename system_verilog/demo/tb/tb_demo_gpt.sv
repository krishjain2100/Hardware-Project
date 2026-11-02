// ============================================================================
// tb_demo_gpt.sv
//
// Demo testbench for gpt_decoder_top: runs the stored TinyStories prompt,
// dumps the waveform for the demo views and prints the hardware outputs as
// RESULT lines. It holds no expected values; demo/transformer_reference.py
// prints the same outputs for the same input, computed in Python.
//
// +wave=path/to/trace.fst   enable the waveform
// +kv=0                     run without the KV cache (default 1)
// ============================================================================
`timescale 1ns / 1ps
`include "gpt_params.svh"

module tb_demo_gpt;

    localparam int VOCAB_SIZE = `GPT_VOCAB_SIZE;
    localparam int SEQ_LEN    = `GPT_SEQ_LEN;
    localparam int D_MODEL    = `GPT_D_MODEL;
    localparam int VOCAB_AW   = `GPT_VOCAB_AW;
    localparam int PROMPT_LEN = `GPT_PROMPT_LEN;
    localparam int MAX_GEN    = `GPT_MAX_GEN;   // prompt + generated tokens
    parameter MEM_DIR         = `GPT_MEM_DIR;
    int kv = 1;

    logic clk = 0;
    always #5 clk = ~clk;

    logic reset, start, kv_cache_en;
    logic [VOCAB_AW-1:0] prompt_token_ids [0:SEQ_LEN-1];
    logic [VOCAB_AW-1:0] gen_token_ids    [0:SEQ_LEN-1];
    logic [15:0]         prompt_file      [0:SEQ_LEN-1];
    logic [15:0]         gen_tokens_count, last_gen_token, cur_pos_out;
    logic [63:0]         total_cycles;
    logic [3:0]          fsm_state;
    logic                ap_idle, ap_ready, ap_done;

    gpt_decoder_top #(
        .VOCAB_SIZE(VOCAB_SIZE), .SEQ_LEN(SEQ_LEN), .D_MODEL(D_MODEL),
        .NUM_HEADS(`GPT_NUM_HEADS), .D_K(`GPT_D_K), .D_V(`GPT_D_V),
        .D_FF(`GPT_D_FF), .NUM_LAYERS(`GPT_NUM_LAYERS), .P(`GPT_P),
        .VOCAB_AW(VOCAB_AW), .PROMPT_LEN(PROMPT_LEN),
        .TOKEN_EMBED_FILE   ({MEM_DIR, "/token_embed.mem"}),
        .POS_EMBED_FILE     ({MEM_DIR, "/pos_embed.mem"}),
        .EMBED_LN_GAMMA_FILE({MEM_DIR, "/top_embed_ln_gamma.mem"}),
        .EMBED_LN_BETA_FILE ({MEM_DIR, "/top_embed_ln_beta.mem"}),
        .WQ_FILE            ({MEM_DIR, "/top_wq.mem"}),
        .WK_FILE            ({MEM_DIR, "/top_wk.mem"}),
        .WV_FILE            ({MEM_DIR, "/top_wv.mem"}),
        .WO_FILE            ({MEM_DIR, "/top_wo.mem"}),
        .LN1_GAMMA_FILE     ({MEM_DIR, "/top_ln1_gamma.mem"}),
        .LN1_BETA_FILE      ({MEM_DIR, "/top_ln1_beta.mem"}),
        .W1_FILE            ({MEM_DIR, "/top_w1.mem"}),
        .B1_FILE            ({MEM_DIR, "/top_b1.mem"}),
        .W2_FILE            ({MEM_DIR, "/top_w2.mem"}),
        .B2_FILE            ({MEM_DIR, "/top_b2.mem"}),
        .LN2_GAMMA_FILE     ({MEM_DIR, "/top_ln2_gamma.mem"}),
        .LN2_BETA_FILE      ({MEM_DIR, "/top_ln2_beta.mem"}),
        .W_LM_FILE          ({MEM_DIR, "/w_lm.mem"}),
        .B_LM_FILE          ({MEM_DIR, "/b_lm.mem"})
    ) dut (
        .clk, .reset, .start, .kv_cache_en,
        .prompt_len_in(16'(PROMPT_LEN)), .max_gen_len_in(16'(MAX_GEN)),
        .prompt_token_ids, .gen_token_ids, .gen_tokens_count, .last_gen_token,
        .total_cycles, .cur_pos_out, .fsm_state, .ap_idle, .ap_ready, .ap_done
    );

    // ─── Waveform ───────────────────────────────────────────────────────────
    initial begin : wave
        reg [1023:0] wave_file;
        if ($value$plusargs("wave=%s", wave_file)) begin
            $dumpfile(wave_file);
            // flow: top FSM, block stage, head 0 and FFN, tokens
            $dumpvars(0, clk, start, kv_cache_en, fsm_state, cur_pos_out,
                      gen_tokens_count, last_gen_token, total_cycles, ap_done,
                      dut.dec_layer_id, dut.dec_busy, dut.lm_busy,
                      dut.u_decoder.state, dut.u_decoder.u_ffn.state,
                      dut.u_decoder.u_mhsa.gen_heads[0].u_head.state,
                      dut.u_decoder.u_mhsa.gen_heads[0].u_head.mm_c_row);
            $dumpvars(0, dut.embed_start, dut.dec_start, dut.dec_done,
                      dut.lm_start, dut.lm_done, dut.u_lm_head.state,
                      dut.u_decoder.num_rows, dut.u_decoder.u_mhsa.state,
                      dut.u_decoder.u_ln.en, dut.u_decoder.u_ln.sel_embed,
                      dut.u_decoder.u_ln.sel_ln2);
            // KV cache: the new token's K lands in KT row cur_pos
            $dumpvars(0, dut.u_decoder.u_mhsa.gen_heads[0].u_head.kt_busy,
                      dut.u_decoder.u_mhsa.gen_heads[0].u_head.kt_row);
        end
    end

    // One line per generated token, as the LM head finishes
    logic [15:0] prev_count;
    always @(posedge clk) begin
        prev_count <= gen_tokens_count;
        if (!reset && gen_tokens_count != prev_count) begin
            $display("TOKEN %0d id %0d cycle %0d", gen_tokens_count, last_gen_token, total_cycles);
            $fflush;
        end
    end

    // ─── Stimulus and outputs ───────────────────────────────────────────────
    initial begin
        $readmemh({MEM_DIR, "/prompt_tokens.mem"}, prompt_file);
        for (int i = 0; i < SEQ_LEN; i++) prompt_token_ids[i] = prompt_file[i][VOCAB_AW-1:0];
        if (!$value$plusargs("kv=%d", kv)) kv = 1;

        reset       = 1'b1;
        start       = 1'b0;
        kv_cache_en = (kv != 0);
        repeat (5) @(posedge clk);
        reset = 1'b0;
        repeat (5) @(posedge clk);

        $display("RESULT kv_cache_en %0d", kv_cache_en);
        $write("RESULT prompt");
        for (int i = 0; i < PROMPT_LEN; i++) $write(" %0d", prompt_token_ids[i]);
        $display("");

        @(posedge clk) start <= 1'b1;
        @(posedge clk) start <= 1'b0;
        while (!ap_done) @(posedge clk);

        // Icarus reports X on the unpacked output-array port, so read the
        // DUT's own token storage
        $write("RESULT generated");
        for (int i = PROMPT_LEN; i < PROMPT_LEN + gen_tokens_count; i++)
            $write(" %0d", dut.gen_token_ids[i]);
        $display("");
        $display("RESULT cycles %0d", total_cycles);
        $finish;
    end

endmodule
