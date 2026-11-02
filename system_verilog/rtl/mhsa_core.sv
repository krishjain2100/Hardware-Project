// multi-head attention: runs all heads, joins their outputs, then applies w_o
`timescale 1ns / 1ps

module mhsa_core #(
    parameter int SEQ_LEN = 32,
    parameter int D_MODEL = 64,
    parameter int NUM_HEADS = 4,
    parameter int D_K = D_MODEL / NUM_HEADS,
    parameter int D_V = D_MODEL / NUM_HEADS,
    parameter int P = 16, // power of 2
    parameter int NUM_LAYERS = 2,
    parameter logic signed [16:0] PROJ_MULT = 17'sd1,
    parameter logic [5:0] PROJ_SHIFT = 6'd0,
    parameter int SCALE_SHIFT = (D_K >= 64) ? 3 : ((D_K >= 16) ? 2 : 1),
    parameter logic signed [16:0] WO_MULT = 17'sd1,
    parameter logic [5:0] WO_SHIFT = 6'd0,
    parameter WQ_FILE = "",
    parameter WK_FILE = "",
    parameter WV_FILE = "",
    parameter WO_FILE = ""
) (
    input logic clk,
    input logic reset,
    input logic start,
    input logic layer_id = 1'b0,
    input logic is_last_layer = 1'b0,
    input logic kv_cache_en = 1'b0,
    input logic is_causal = 1'b0,
    input logic [15:0] cur_pos = 16'd0,
    // the heads read x while they run, afterwards x_raddr follows out_addr
    output logic [15:0] x_raddr,
    input logic [P-1:0][7:0] x_rdata,
    output logic out_valid,
    output logic [15:0] out_addr, // row * DM_GROUPS + group
    output logic [P-1:0] out_mask,
    output logic signed [P-1:0][7:0] out_data_q,
    output logic busy,
    output logic done
);

localparam int LP = (P > 1) ? $clog2(P) : 1;
localparam int DM_GROUPS = (D_MODEL + P - 1) / P;
localparam int DV_GROUPS = (D_V + P - 1) / P;
localparam int SEQ_GROUPS = (SEQ_LEN + P - 1) / P;
localparam int X_DEPTH = SEQ_LEN * D_MODEL;
localparam int WO_SLICE = DM_GROUPS * D_MODEL;
localparam int WO_DEPTH = NUM_LAYERS * WO_SLICE;
localparam int CONCAT_DEPTH = SEQ_LEN * DM_GROUPS;
localparam int AW = 16;

typedef enum logic [1:0] {
    IDLE,
    ATTN_HEADS,
    PROJ_WO,
    FINISH
} state_t;

state_t state;

logic [NUM_HEADS-1:0] head_start;
logic [NUM_HEADS-1:0] head_out_valid;
logic [15:0] head_out_row [NUM_HEADS-1:0];
logic [15:0] head_out_base_col [NUM_HEADS-1:0];
logic signed [P-1:0][7:0] head_out_data_q [NUM_HEADS-1:0];
logic [NUM_HEADS-1:0] head_done;
logic [NUM_HEADS-1:0] head_done_latched;
logic [15:0] head_x_raddr [NUM_HEADS-1:0];

generate
    for (genvar h = 0; h < NUM_HEADS; h++) begin : gen_heads
        attention_core #(.SEQ_LEN(SEQ_LEN), .D_MODEL(D_MODEL), .D_K(D_K), .D_V(D_V), .P(P), .NUM_LAYERS(NUM_LAYERS), .NUM_HEADS(NUM_HEADS), .HEAD_IDX(h), .PROJ_MULT(PROJ_MULT), .PROJ_SHIFT(PROJ_SHIFT), .SCALE_SHIFT(SCALE_SHIFT), .ATTN_MULT(17'sd1), .ATTN_SHIFT(6'd7), .WQ_FILE(WQ_FILE), .WK_FILE(WK_FILE), .WV_FILE(WV_FILE))
        u_head (.clk(clk), .reset(reset), .start(head_start[h]), .layer_id(layer_id), .is_last_layer(is_last_layer), .kv_cache_en(kv_cache_en), .is_causal(is_causal), .cur_pos(cur_pos), .x_raddr(head_x_raddr[h]), .x_rdata(x_rdata), .out_valid(head_out_valid[h]), .out_row(head_out_row[h]), .out_base_col(head_out_base_col[h]), .out_mask(), .out_data_q(head_out_data_q[h]), .busy(), .done(head_done[h]));
    end
endgenerate

// heads run in lockstep, so head 0's address serves them all
assign x_raddr = (state == ATTN_HEADS) ? head_x_raddr[0] : 16'(out_addr);

// synthesis translate_off
always @(posedge clk)
    if (state == ATTN_HEADS)
        for (int h = 1; h < NUM_HEADS; h++)
            if (head_x_raddr[h] !== head_x_raddr[0])
                $error("mhsa_core: head %0d reads X row %0d, head 0 reads %0d", h, head_x_raddr[h], head_x_raddr[0]);
// synthesis translate_on

// concat buffer
logic [AW-1:0] concat_raddr;
logic signed [P-1:0][7:0] concat_rdata;
logic [15:0] concat_col_idx;
logic [15:0] mm_wo_a_row, mm_wo_a_col;

assign concat_col_idx = mm_wo_a_col;
assign concat_raddr = (state == PROJ_WO) ? AW'(mm_wo_a_row * DM_GROUPS + (concat_col_idx >> LP)) : '0;

logic [LP-1:0] concat_lane_r;
always_ff @(posedge clk) concat_lane_r <= concat_col_idx[LP-1:0];

logic [AW-1:0] concat_waddr;
logic concat_we;
logic signed [P-1:0][7:0] concat_wdata;

packed_row_ram #(.ELEMENT_WIDTH(8), .P(P), .NUM_ROWS(CONCAT_DEPTH), .ADDR_WIDTH(AW))
u_concat_ram (.clk(clk), .we(concat_we), .row_addr(concat_we ? concat_waddr : concat_raddr), .row_in(concat_wdata), .row_out(concat_rdata));

// a head emits DV_GROUPS groups per row, so the row is complete on the last one
logic signed [D_MODEL-1:0][7:0] full_concat_comb;
logic signed [D_MODEL-1:0][7:0] full_concat_reg;
logic [15:0] concat_row_reg;
logic [15:0] concat_grp_cnt;
logic concat_draining;
logic head0_valid;
logic [15:0] head0_row;
logic [15:0] head0_base;
logic head0_row_done;

assign head0_valid = head_out_valid[0];
assign head0_row = head_out_row[0];
assign head0_base = head_out_base_col[0];
assign head0_row_done = head0_valid && (int'(head0_base) + P >= D_V);

always_comb begin
    full_concat_comb = full_concat_reg;
    if (head0_valid) begin
        for (int h = 0; h < NUM_HEADS; h++) begin
            for (int l = 0; l < P; l++) begin
                if (int'(head0_base) + l < D_V && h * D_V + int'(head0_base) + l < D_MODEL)
                    full_concat_comb[h * D_V + int'(head0_base) + l] = head_out_data_q[h][l];
            end
        end
    end
end

always_comb begin
    concat_we = 1'b0;
    concat_waddr = '0;
    concat_wdata = '0;
    if (head0_row_done) begin
        concat_we = 1'b1;
        concat_waddr = AW'(head0_row * DM_GROUPS);
        for (int l = 0; l < P; l++) begin
            if (l < D_MODEL) concat_wdata[l] = full_concat_comb[l];
        end
    end else if (concat_draining) begin
        concat_we = 1'b1;
        concat_waddr = AW'(concat_row_reg * DM_GROUPS + concat_grp_cnt);
        for (int l = 0; l < P; l++) begin
            if (concat_grp_cnt * P + l < D_MODEL)
                concat_wdata[l] = full_concat_reg[concat_grp_cnt * P + l];
        end
    end
end

always_ff @(posedge clk) begin
    if (reset) begin
        full_concat_reg <= '0;
        concat_row_reg <= '0;
        concat_grp_cnt <= '0;
        concat_draining <= 1'b0;
    end else if (head0_valid) begin
        full_concat_reg <= full_concat_comb;
        if (!head0_row_done) begin
            concat_draining <= 1'b0;
        end else if (DM_GROUPS > 1) begin
            concat_row_reg <= head0_row;
            concat_grp_cnt <= 16'd1;
            concat_draining <= 1'b1;
        end else begin
            concat_draining <= 1'b0;
        end
    end else if (concat_draining) begin
        if (concat_grp_cnt + 1 < DM_GROUPS) begin
            concat_grp_cnt <= concat_grp_cnt + 1'b1;
        end else begin
            concat_grp_cnt <= '0;
            concat_draining <= 1'b0;
        end
    end
end

// w_o projection
logic wo_start, wo_busy, wo_done;
logic [AW-1:0] wo_b_base, wo_b_addr;
logic [P-1:0][7:0] wo_rdata;
logic wo_c_valid;
logic [15:0] wo_c_row, wo_c_base;
logic [P-1:0] wo_c_mask;
logic signed [P-1:0][31:0] wo_c_data;

assign wo_b_base = ((layer_id == 1'b1) && (NUM_LAYERS > 1)) ? AW'(WO_SLICE) : '0;

packed_row_rom #(.ELEMENT_WIDTH(8), .ELEMENTS_PER_ROW(P), .NUM_ROWS(WO_DEPTH), .ADDR_WIDTH(AW), .INIT_FILE(WO_FILE))
u_wo_rom (.clk(clk), .row_addr(wo_b_addr), .row_data(wo_rdata));

matmul_v2 #(.P(P), .AW(AW), .BW(AW))
u_matmul_wo (.clk(clk), .reset(reset), .start(wo_start), .m_dim((is_last_layer || kv_cache_en) ? 16'd1 : 16'(SEQ_LEN)), .k_dim(16'(D_MODEL)), .n_dim(16'(D_MODEL)), .a_addr(), .a_data(concat_rdata[concat_lane_r]), .a_row(mm_wo_a_row), .a_col(mm_wo_a_col), .a_ready(1'b1), .b_base(wo_b_base), .b_addr(wo_b_addr), .b_data(wo_rdata), .c_group_valid(wo_c_valid), .c_group_row(wo_c_row), .c_group_base_col(wo_c_base), .c_group_mask(wo_c_mask), .c_group_data(wo_c_data), .busy(wo_busy), .done(wo_done));

logic pp_wo_in_valid;
logic [AW-1:0] pp_wo_in_base;
logic [P-1:0] pp_wo_in_mask;
logic signed [P-1:0][31:0] pp_wo_in_data;
logic pp_wo_out_valid, pp_wo_busy;
logic [AW-1:0] pp_wo_out_base;
logic [P-1:0] pp_wo_out_mask;
logic signed [P-1:0][7:0] pp_wo_out_q;

assign pp_wo_in_valid = wo_c_valid && (state == PROJ_WO);
assign pp_wo_in_base = AW'(wo_c_row * DM_GROUPS + (wo_c_base >> LP));
assign pp_wo_in_mask = wo_c_mask;
assign pp_wo_in_data = wo_c_data;

post_proc #(.P(P), .NW(AW), .MULT_IS_ONE(WO_MULT == 17'sd1))
u_post_wo (.clk(clk), .reset(reset), .in_group_valid(pp_wo_in_valid), .in_group_base(pp_wo_in_base), .in_group_mask(pp_wo_in_mask), .in_group_data(pp_wo_in_data), .mult(WO_MULT), .shift(WO_SHIFT), .out_group_valid(pp_wo_out_valid), .out_group_base(pp_wo_out_base), .out_group_mask(pp_wo_out_mask), .out_group_raw(), .out_group_q(pp_wo_out_q), .busy(pp_wo_busy));

assign out_valid = pp_wo_out_valid;
assign out_addr = pp_wo_out_base;
assign out_mask = pp_wo_out_mask;
assign out_data_q = pp_wo_out_q;
assign busy = (state != IDLE);

logic wo_started, wo_finished;

always_ff @(posedge clk) begin
    if (reset) begin
        state <= IDLE;
        head_start <= '0;
        head_done_latched <= '0;
        wo_start <= 1'b0;
        wo_started <= 1'b0;
        wo_finished <= 1'b0;
        done <= 1'b0;
    end else begin
        head_start <= '0;
        wo_start <= 1'b0;
        done <= 1'b0;
        case (state)
            IDLE: if (start) begin
                state <= ATTN_HEADS;
                head_start <= '1;
                head_done_latched <= '0;
                wo_started <= 1'b0;
                wo_finished <= 1'b0;
            end
            ATTN_HEADS: begin
                for (int h = 0; h < NUM_HEADS; h++) begin
                    if (head_done[h]) head_done_latched[h] <= 1'b1;
                end
                // all heads done and the concat buffer drained
                if ((&head_done_latched) && !concat_draining && !head0_valid) begin
                    state <= PROJ_WO;
                    wo_started <= 1'b0;
                    wo_finished <= 1'b0;
                end
            end
            PROJ_WO: begin
                if (!wo_started) begin
                    wo_start <= 1'b1;
                    wo_started <= 1'b1;
                end
                if (wo_done) wo_finished <= 1'b1;
                if (wo_finished && !pp_wo_busy) begin
                    state <= FINISH;
                end
            end
            FINISH: begin
                done <= 1'b1;
                state <= IDLE;
            end
            default: state <= IDLE;
        endcase
    end
end

endmodule
