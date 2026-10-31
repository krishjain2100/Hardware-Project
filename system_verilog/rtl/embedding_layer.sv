// ============================================================================
// embedding_layer.sv
//
// Token and positional embedding ROMs for the INT8 transformers.
//
// Read like a packed row RAM: rd_addr = position * DM_GROUPS + group returns
// the saturating sum token_vec + pos_vec one cycle later. transformer_block
// reads it row by row through its LayerNorm to produce the normalized X.
// With single_token_en (KV-cache decode) every read uses position cur_pos.
// ============================================================================
`timescale 1ns / 1ps

module embedding_layer #(
    parameter int VOCAB_SIZE       = 2048,
    parameter int SEQ_LEN          = 32,
    parameter int D_MODEL          = 64,
    parameter int P                = 16,
    parameter int VOCAB_AW         = (VOCAB_SIZE > 1) ? $clog2(VOCAB_SIZE) : 1, // 11 bits
    parameter TOKEN_EMBED_FILE     = "token_embed.mem",
    parameter POS_EMBED_FILE       = "pos_embed.mem"
)(
    input  logic                      clk,
    input  logic                      single_token_en = 1'b0,
    input  logic [15:0]               cur_pos = 16'd0,

    // Token IDs (array of SEQ_LEN IDs); must stay stable during reads
    input  logic [VOCAB_AW-1:0]       token_ids [0:SEQ_LEN-1],

    input  logic [15:0]               rd_addr,
    output logic signed [P-1:0][7:0]  rd_data
);

    localparam int AW        = 16;
    localparam int DM_GROUPS = (D_MODEL + P - 1) / P;

    logic [15:0] position, group;
    assign position = single_token_en ? cur_pos : 16'(rd_addr / DM_GROUPS);
    assign group    = 16'(rd_addr % DM_GROUPS);

    // ─── Token Embedding ROM & Positional Embedding ROM ─────────────────────
    logic [AW-1:0]     token_rom_addr, pos_rom_addr;
    logic [P-1:0][7:0] token_vec, pos_vec;

    assign token_rom_addr = AW'(token_ids[position] * DM_GROUPS + group);
    assign pos_rom_addr   = AW'(position * DM_GROUPS + group);

    packed_row_rom #(
        .ELEMENT_WIDTH(8), .ELEMENTS_PER_ROW(P),
        .NUM_ROWS(VOCAB_SIZE * DM_GROUPS), .ADDR_WIDTH(AW),
        .INIT_FILE(TOKEN_EMBED_FILE)
    ) u_token_rom (
        .clk, .row_addr(token_rom_addr), .row_data(token_vec)
    );

    packed_row_rom #(
        .ELEMENT_WIDTH(8), .ELEMENTS_PER_ROW(P),
        .NUM_ROWS(SEQ_LEN * DM_GROUPS), .ADDR_WIDTH(AW),
        .INIT_FILE(POS_EMBED_FILE)
    ) u_pos_rom (
        .clk, .row_addr(pos_rom_addr), .row_data(pos_vec)
    );

    sat_add_i8 #(.P(P)) u_tok_pos_add (.a(token_vec), .b(pos_vec), .y(rd_data));

endmodule
