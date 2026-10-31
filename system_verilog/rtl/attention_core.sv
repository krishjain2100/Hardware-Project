// ============================================================================
// attention_core.sv
//
// Scaled Dot-Product Attention Core for INT8 Transformer.
//
// Computes the complete attention pipeline:
//   1. Q = X · W_Q                    (PROJ_Q: int32 projection -> int8)
//   2. K = X · W_K                    (PROJ_K: int32 projection -> int8, written
//                                      straight into its col-packed transpose Kᵀ)
//   3. V = X · W_V                    (PROJ_V: int32 projection -> int8)
//   4. S = Q · Kᵀ                     (SCORES: raw attention logits)
//   5. A = softmax(S >> SCALE_SHIFT)  (each row as SCORES produces it: max-sub,
//                                      exp ROM, division)
//   6. O = A · V                      (ATTN_V: attention-value multiplication)
//
// Supports distinct per-head and per-layer weight slices via matmul_v2 b_base:
//   slot_idx = layer_id * NUM_HEADS + HEAD_IDX
//   b_base   = slot_idx * (DK_GROUPS * D_MODEL)
// ============================================================================
`timescale 1ns / 1ps

module attention_core #(
    parameter int SEQ_LEN         = 32,  // sequence length T
    parameter int D_MODEL         = 64,  // input embedding dim
    parameter int D_K             = 16,  // query/key projection dim
    parameter int D_V             = 16,  // value projection dim
    parameter int P               = 16,  // parallelism (power of 2)
    parameter int NUM_LAYERS      = 2,   // number of logical layers sharing ROM
    parameter int NUM_HEADS       = 4,   // total attention heads per layer
    parameter int HEAD_IDX        = 0,   // index of this head [0 .. NUM_HEADS-1]
    // Requantisation for Q, K, V projections (int32 -> int8)
    parameter logic signed [16:0] PROJ_MULT  = 17'sd1,
    parameter logic        [5:0]  PROJ_SHIFT = 6'd0,
    // Score scaling: shift down by sqrt(D_K) (e.g. sqrt(16)=4 -> shift by 2)
    parameter int SCALE_SHIFT     = (D_K >= 64) ? 3 : ((D_K >= 16) ? 2 : 1),
    // Requantisation for context vector O = A · V (scales 1.0=127 back to INT8)
    parameter logic signed [16:0] ATTN_MULT  = 17'sd1,
    parameter logic        [5:0]  ATTN_SHIFT = 6'd7,
    // Weight ROM files
    parameter WQ_FILE             = "",
    parameter WK_FILE             = "",
    parameter WV_FILE             = ""
) (
    input  logic clk,
    input  logic reset,
    input  logic start,
    input  logic layer_id      = 1'b0,
    input  logic is_last_layer = 1'b0,
    input  logic kv_cache_en   = 1'b0,
    input  logic is_causal     = 1'b0,
    input  logic [15:0] cur_pos = 16'd0,

    // ── Input: X (SEQ_LEN × D_MODEL, int8) in packed rows, one-cycle read ──
    output logic [15:0]       x_raddr,
    input  logic [P-1:0][7:0] x_rdata,

    // ── Output: context matrix O = A · V ─────────────────────────────────
    output logic                      out_valid,
    output logic [15:0]               out_row,
    output logic [15:0]               out_base_col,
    output logic [P-1:0]              out_mask,
    output logic signed [P-1:0][7:0]  out_data_q,

    output logic busy,
    output logic done
);

// ─── Derived constants ────────────────────────────────────────────────────────
localparam int LP          = (P > 1) ? $clog2(P) : 1;
localparam int DM_GROUPS   = (D_MODEL + P - 1) / P;
localparam int DK_GROUPS   = (D_K + P - 1) / P;
localparam int DV_GROUPS   = (D_V + P - 1) / P;
localparam int SEQ_GROUPS  = (SEQ_LEN + P - 1) / P;
localparam int SM_LANES    = SEQ_GROUPS * P;
// Exact score width for INT8 Q and K: |q . k| <= D_K * 128 * 128, and
// after >>> SCALE_SHIFT the scores fit SCORE_W.
localparam int SCORE_W     = $clog2(((D_K * 16384) >> SCALE_SHIFT) + 1) + 1;
localparam int TOTAL_SLOTS = NUM_LAYERS * NUM_HEADS;

localparam int WQ_SLICE    = DK_GROUPS * D_MODEL;
localparam int WK_SLICE    = DK_GROUPS * D_MODEL;
localparam int WV_SLICE    = DV_GROUPS * D_MODEL;
localparam int WQ_DEPTH    = TOTAL_SLOTS * WQ_SLICE;
localparam int WK_DEPTH    = TOTAL_SLOTS * WK_SLICE;
localparam int WV_DEPTH    = TOTAL_SLOTS * WV_SLICE;
localparam int Q_DEPTH     = SEQ_LEN * DK_GROUPS;
localparam int KT_DEPTH    = NUM_LAYERS * SEQ_GROUPS * D_K;
localparam int V_DEPTH     = NUM_LAYERS * DV_GROUPS * SEQ_LEN;
localparam int A_DEPTH     = SEQ_LEN * SEQ_GROUPS;
localparam int AW          = 16;

logic [AW-1:0] layer_offset_kt;
logic [AW-1:0] layer_offset_v;

assign layer_offset_kt = (NUM_LAYERS > 1 && layer_id) ? AW'(SEQ_GROUPS * D_K) : '0;
assign layer_offset_v  = (NUM_LAYERS > 1 && layer_id) ? AW'(DV_GROUPS * SEQ_LEN) : '0;

// ─── FSM ──────────────────────────────────────────────────────────────────────
typedef enum logic [3:0] {
    IDLE,
    PROJ_Q,
    PROJ_K,
    PROJ_V,
    SCORES,
    ATTN_V,
    FINISH
} state_t;

state_t state;
logic mm_started, mm_finished;

// ─── Per-Head / Per-Layer b_base Offset ───────────────────────────────────────
logic [15:0]   slot_idx;
logic [AW-1:0] mm_b_base;

assign slot_idx = ((layer_id == 1'b1) && (NUM_LAYERS > 1))
                ? 16'(NUM_HEADS + HEAD_IDX)
                : 16'(HEAD_IDX);

always_comb begin
    case (state)
        PROJ_Q:  mm_b_base = AW'(slot_idx * WQ_SLICE);
        PROJ_K:  mm_b_base = AW'(slot_idx * WK_SLICE);
        PROJ_V:  mm_b_base = AW'(slot_idx * WV_SLICE);
        default: mm_b_base = '0;
    endcase
end

// ─── Shared matmul_v2 ─────────────────────────────────────────────────────────
logic         mm_start, mm_busy, mm_done;
logic [15:0]  mm_m, mm_k_dim, mm_n;
logic signed [7:0] mm_a_data;
logic [AW-1:0] mm_b_addr;
logic [P-1:0][7:0] mm_b_data;
logic         mm_c_valid;
logic [15:0]  mm_c_row, mm_c_base;
logic [P-1:0] mm_c_mask;
logic signed [P-1:0][31:0] mm_c_data;
logic [15:0]  mm_a_row, mm_a_col;
logic         mm_a_last_group;
logic         sm_active;   // a score row is in the softmax or being written to A

matmul_v2 #(.P(P), .AW(AW), .BW(AW)) u_matmul (
    .clk, .reset, .start(mm_start),
    .m_dim(mm_m), .k_dim(mm_k_dim), .n_dim(mm_n),
    .a_addr(), .a_data(mm_a_data),
    .a_row(mm_a_row), .a_col(mm_a_col), .a_last_group(mm_a_last_group),
    // A row may start while the previous one is in the softmax, but its last
    // group, which restarts the softmax, must wait
    .a_ready(!(sm_active && mm_a_last_group && (state == SCORES))),
    .b_base(mm_b_base), .b_addr(mm_b_addr), .b_data(mm_b_data),
    .c_group_valid(mm_c_valid), .c_group_row(mm_c_row),
    .c_group_base_col(mm_c_base), .c_group_mask(mm_c_mask),
    .c_group_data(mm_c_data),
    .busy(mm_busy), .done(mm_done)
);

// BERT's last layer and GPT's KV cache only compute one row
logic single_row;
assign single_row = is_last_layer || kv_cache_en;

// Dimension mux
always_comb begin
    case (state)
        SCORES: begin
            mm_m     = single_row ? 16'd1 : 16'(SEQ_LEN);
            mm_k_dim = 16'(D_K);
            mm_n     = 16'(SEQ_LEN);
        end
        ATTN_V: begin
            mm_m     = single_row ? 16'd1 : 16'(SEQ_LEN);
            mm_k_dim = 16'(SEQ_LEN);
            mm_n     = 16'(D_V);
        end
        default: begin // PROJ_Q, PROJ_K, PROJ_V
            mm_m     = ((state == PROJ_Q && is_last_layer) || kv_cache_en) ? 16'd1 : 16'(SEQ_LEN);
            mm_k_dim = 16'(D_MODEL);
            mm_n     = (state == PROJ_V) ? 16'(D_V) : 16'(D_K);
        end
    endcase
end

// ─── X read and the lane of A selected this cycle ─────────────────────────────
// Every A memory returns a packed row one cycle after its address
logic [LP-1:0] a_lane_r;
always_ff @(posedge clk) a_lane_r <= mm_a_col[LP-1:0];
assign x_raddr = 16'(mm_a_row * DM_GROUPS + (mm_a_col >> LP));

// ─── W_Q / W_K / W_V packed ROMs ─────────────────────────────────────────────
logic [P-1:0][7:0] wq_rdata, wk_rdata, wv_rdata;

packed_row_rom #(
    .ELEMENT_WIDTH(8), .ELEMENTS_PER_ROW(P),
    .NUM_ROWS(WQ_DEPTH), .ADDR_WIDTH(AW), .INIT_FILE(WQ_FILE)
) u_wq (.clk, .row_addr(mm_b_addr), .row_data(wq_rdata));

packed_row_rom #(
    .ELEMENT_WIDTH(8), .ELEMENTS_PER_ROW(P),
    .NUM_ROWS(WK_DEPTH), .ADDR_WIDTH(AW), .INIT_FILE(WK_FILE)
) u_wk (.clk, .row_addr(mm_b_addr), .row_data(wk_rdata));

packed_row_rom #(
    .ELEMENT_WIDTH(8), .ELEMENTS_PER_ROW(P),
    .NUM_ROWS(WV_DEPTH), .ADDR_WIDTH(AW), .INIT_FILE(WV_FILE)
) u_wv (.clk, .row_addr(mm_b_addr), .row_data(wv_rdata));

// ─── post_proc: projection & context requantization ──────────────────────────
logic pp_in_valid;
logic [AW-1:0] pp_in_base;
logic [P-1:0] pp_in_mask;
logic signed [P-1:0][31:0] pp_in_data;
logic pp_out_valid, pp_busy;
logic [AW-1:0] pp_out_base;
logic [P-1:0] pp_out_mask;
logic signed [P-1:0][7:0]  pp_out_q;

logic signed [16:0] pp_mult;
logic [5:0]         pp_shift;

assign pp_mult  = (state == ATTN_V) ? ATTN_MULT  : PROJ_MULT;
assign pp_shift = (state == ATTN_V) ? ATTN_SHIFT : PROJ_SHIFT;

assign pp_in_valid = mm_c_valid && (state == PROJ_Q || state == PROJ_K || state == PROJ_V || state == ATTN_V);

always_comb begin
    if (state == PROJ_V)
        // Col-packed write address: g * SEQ_LEN + row
        pp_in_base = AW'(layer_offset_v + (mm_c_base >> LP) * SEQ_LEN + (kv_cache_en ? cur_pos : mm_c_row));
    else if (state == ATTN_V)
        pp_in_base = AW'(mm_c_row * DV_GROUPS + (mm_c_base >> LP));
    else if (state == PROJ_K)
        pp_in_base = AW'((kv_cache_en ? cur_pos : mm_c_row) * DK_GROUPS + (mm_c_base >> LP));
    else // PROJ_Q
        pp_in_base = AW'(mm_c_row * DK_GROUPS + (mm_c_base >> LP));
end

assign pp_in_mask  = mm_c_mask;
assign pp_in_data  = mm_c_data;

post_proc #(.P(P), .NW(AW),
           .MULT_IS_ONE(PROJ_MULT == 17'sd1 && ATTN_MULT == 17'sd1)) u_post (
    .clk, .reset,
    .in_group_valid(pp_in_valid), .in_group_base(pp_in_base),
    .in_group_mask(pp_in_mask),   .in_group_data(pp_in_data),
    .mult(pp_mult), .shift(pp_shift),
    .out_group_valid(pp_out_valid), .out_group_base(pp_out_base),
    .out_group_mask(pp_out_mask),   .out_group_raw(),
    .out_group_q(pp_out_q),         .busy(pp_busy)
);

// ─── Q packed RAM (row-packed int8) ───────────────────────────────────────────
logic [P-1:0][7:0] q_pack_rdata;
logic [AW-1:0] q_pack_raddr;
assign q_pack_raddr = (state == SCORES) ? AW'(mm_a_row * DK_GROUPS + (mm_a_col >> LP)) : '0;

packed_row_ram #(
    .ELEMENT_WIDTH(8), .P(P), .NUM_ROWS(Q_DEPTH), .ADDR_WIDTH(AW)
) u_q (
    .clk,
    .we      (pp_out_valid && (state == PROJ_Q)),
    .row_addr(pp_out_valid && (state == PROJ_Q) ? pp_out_base : q_pack_raddr),
    .row_in  (pp_out_q),
    .row_out (q_pack_rdata)
);

// ─── KT packed RAM (col-packed int8 – Kᵀ format for SCORES B matrix) ──────────
// Word g * D_K + k holds K[r][k] for positions r = g*P .. g*P+P-1, one per lane.
// Each K output group is written here one byte per cycle as PROJ_K produces it.
// That takes at most D_K cycles, and groups are at least D_MODEL cycles apart.
// The last group finishes during PROJ_V, so SCORES always reads a complete KT.
logic              kt_load, kt_busy, kt_last;
logic [P-1:0][7:0] kt_hold, kt_rdata;
logic [15:0]       kt_row, kt_k;
logic [AW-1:0]     kt_waddr;

assign kt_load  = pp_out_valid && (state == PROJ_K);
assign kt_last  = (kt_k == 16'(D_K - 1)) || (&kt_k[LP-1:0]);
assign kt_waddr = AW'(layer_offset_kt + (kt_row >> LP) * D_K + kt_k);

always_ff @(posedge clk) begin
    if (reset)        kt_busy <= 1'b0;
    else if (kt_load) kt_busy <= 1'b1;
    else if (kt_last) kt_busy <= 1'b0;

    if (kt_load) begin
        kt_hold <= pp_out_q;
        kt_row  <= 16'(pp_out_base / DK_GROUPS);
        kt_k    <= 16'((pp_out_base % DK_GROUPS) * P);
    end else begin
        kt_hold <= kt_hold >> 8;
        kt_k    <= kt_k + 1'b1;
    end
end

packed_row_ram_bwe #(
    .ELEMENT_WIDTH(8), .P(P), .NUM_ROWS(KT_DEPTH), .ADDR_WIDTH(AW)
) u_kt (
    .clk,
    .we      (kt_busy ? P'(1) << kt_row[LP-1:0] : P'(0)),
    .row_addr(kt_busy ? kt_waddr : AW'(layer_offset_kt + mm_b_addr)),
    .row_in  ({P{kt_hold[0]}}),
    .row_out (kt_rdata)
);

// ─── V packed RAM (col-packed int8 – V format for ATTN_V B matrix) ────────────
logic [P-1:0][7:0] v_pack_rdata;

packed_row_ram #(
    .ELEMENT_WIDTH(8), .P(P), .NUM_ROWS(V_DEPTH), .ADDR_WIDTH(AW)
) u_v (
    .clk,
    .we      (pp_out_valid && (state == PROJ_V)),
    .row_addr(pp_out_valid && (state == PROJ_V) ? pp_out_base : AW'(layer_offset_v + mm_b_addr)),
    .row_in  (pp_out_q),
    .row_out (v_pack_rdata)
);

// ─── A packed RAM (stores post-softmax probabilities A for ATTN_V) ────────────
logic [P-1:0][7:0] a_pack_rdata;
logic [AW-1:0]     a_pack_raddr;
logic              a_we;
logic [AW-1:0]     a_waddr;
logic signed [P-1:0][7:0] a_wdata;

assign a_pack_raddr = (state == ATTN_V) ? AW'(mm_a_row * SEQ_GROUPS + (mm_a_col >> LP)) : '0;

packed_row_ram #(
    .ELEMENT_WIDTH(8), .P(P), .NUM_ROWS(A_DEPTH), .ADDR_WIDTH(AW)
) u_a (
    .clk,
    .we      (a_we),
    .row_addr(a_we ? a_waddr : a_pack_raddr),
    .row_in  (a_wdata),
    .row_out (a_pack_rdata)
);

// ─── Softmax Module Integration ───────────────────────────────────────────────
// The softmax reads in_data for two cycles after start, so the next row's first
// group must arrive later than that.
initial if (D_K < 4) $fatal(1, "attention_core: D_K must be at least 4");

logic                      sm_start, sm_done;
logic signed [SM_LANES-1:0][SCORE_W-1:0] sm_in_scores;
logic [SM_LANES-1:0]              sm_in_mask;
logic signed [SM_LANES-1:0][7:0]  sm_out_data;

softmax #(
    .P(SM_LANES),
    .SCORE_WIDTH(SCORE_W),
    .EXP_ROM_DEPTH(256),
    .DIV_SCALE_BITS(15),
    .MULT(17'sd127),
    .SHIFT(6'd15)
) u_softmax (
    .clk,
    .reset,
    .start   (sm_start),
    .in_data (sm_in_scores),
    .in_mask (sm_in_mask),
    .out_valid(),
    .out_mask (),
    .out_data (sm_out_data),
    .busy    (),
    .done    (sm_done)
);

// ─── A / B data muxes ─────────────────────────────────────────────────────────
always_comb begin
    case (state)
        SCORES:  mm_a_data = q_pack_rdata[a_lane_r];
        ATTN_V:  mm_a_data = a_pack_rdata[a_lane_r];
        default: mm_a_data = x_rdata[a_lane_r];
    endcase

    case (state)
        PROJ_Q:  mm_b_data = wq_rdata;
        PROJ_K:  mm_b_data = wk_rdata;
        PROJ_V:  mm_b_data = wv_rdata;
        SCORES:  mm_b_data = kt_rdata;
        ATTN_V:  mm_b_data = v_pack_rdata;
        default: mm_b_data = '0;
    endcase
end

// ─── Softmax sequencing registers ─────────────────────────────────────────────
logic [15:0] sm_row;
logic [15:0] sm_grp;
logic        sm_writing;   // writing the remaining groups of a row to the A RAM

// ─── Output assignment ────────────────────────────────────────────────────────
// Directly emits the context vector O = A · V
assign out_valid    = pp_out_valid && (state == ATTN_V);
assign out_row      = (DV_GROUPS > 1) ? 16'(pp_out_base / DV_GROUPS) : pp_out_base;
assign out_base_col = (DV_GROUPS > 1) ? 16'((pp_out_base % DV_GROUPS) * P) : 16'd0;
assign out_mask     = pp_out_mask;
assign out_data_q   = pp_out_q;
assign busy         = (state != IDLE);

// ─── Main Sequencing FSM ──────────────────────────────────────────────────────
// Matmul states (PROJ_Q/K/V, SCORES, ATTN_V) start the shared matmul once on
// entry and latch its done; each state then only decides when to move on.
logic mm_phase, mm_phase_done;
assign mm_phase      = (state == PROJ_Q) || (state == PROJ_K) || (state == PROJ_V)
                    || (state == SCORES) || (state == ATTN_V);
assign mm_phase_done = mm_finished && !pp_busy;   // engine done and post_proc drained

always_ff @(posedge clk) begin
    if (reset) begin
        state          <= IDLE;
        mm_start       <= 1'b0;
        mm_started     <= 1'b0;
        mm_finished    <= 1'b0;
        done           <= 1'b0;
        sm_start       <= 1'b0;
        sm_row         <= '0;
        sm_grp         <= '0;
        sm_active      <= 1'b0;
        sm_writing     <= 1'b0;
        sm_in_scores   <= '0;
        sm_in_mask     <= '0;
        a_we           <= 1'b0;
        a_waddr        <= '0;
        a_wdata        <= '0;
    end else begin
        mm_start      <= 1'b0;
        sm_start      <= 1'b0;
        done          <= 1'b0;
        a_we          <= 1'b0;

        if (mm_phase && !mm_started) begin
            mm_start   <= 1'b1;
            mm_started <= 1'b1;
        end
        if (mm_phase && mm_done) mm_finished <= 1'b1;

        case (state)

            // ── IDLE ──────────────────────────────────────────────────────
            IDLE: if (start) begin
                state       <= PROJ_Q;
                mm_started  <= 1'b0;
                mm_finished <= 1'b0;
            end

            // ── PROJ_Q : Q = X · W_Q ──────────────────────────────────────
            PROJ_Q: if (mm_phase_done) begin
                state       <= PROJ_K;
                mm_started  <= 1'b0;
                mm_finished <= 1'b0;
            end

            // ── PROJ_K : K = X · W_K ──────────────────────────────────────
            PROJ_K: if (mm_phase_done) begin
                state       <= PROJ_V;
                mm_started  <= 1'b0;
                mm_finished <= 1'b0;
            end

            // ── PROJ_V : V = X · W_V ──────────────────────────────────────
            PROJ_V: if (mm_phase_done) begin
                state       <= SCORES;
                mm_started  <= 1'b0;
                mm_finished <= 1'b0;
            end

            // ── SCORES : S = Q · Kᵀ, then A = softmax(S >> SCALE_SHIFT) ────
            SCORES: begin
                if (mm_c_valid) begin
                    // Keep this group with the sqrt(d_k) arithmetic right shift
                    for (int lane = 0; lane < P; lane++) begin
                        sm_in_scores[(mm_c_base >> LP) * P + lane] <= SCORE_W'($signed(mm_c_data[lane]) >>> SCALE_SHIFT);
                    end
                    if (int'(mm_c_base) + P >= SEQ_LEN) begin
                        for (int i = 0; i < SM_LANES; i++) begin
                            sm_in_mask[i] <= (i < SEQ_LEN) && (!is_causal || (i <= (single_row ? cur_pos : mm_c_row)));
                        end
                        sm_row    <= mm_c_row;
                        sm_start  <= 1'b1;
                        sm_active <= 1'b1;
                    end
                end
                if (sm_writing || sm_done) begin
                    // softmax holds out_data until its next run
                    logic [15:0] wr_grp;
                    wr_grp  = sm_writing ? sm_grp : 16'd0;
                    a_we    <= 1'b1;
                    a_waddr <= AW'(sm_row * SEQ_GROUPS + wr_grp);
                    for (int lane = 0; lane < P; lane++) begin
                        a_wdata[lane] <= sm_out_data[wr_grp * P + lane];
                    end
                    if (wr_grp + 1 < SEQ_GROUPS) begin
                        sm_grp     <= wr_grp + 1'b1;
                        sm_writing <= 1'b1;
                    end else begin
                        sm_writing <= 1'b0;
                        sm_active  <= 1'b0;
                    end
                end
                if (mm_phase_done && !sm_active) begin
                    state       <= ATTN_V;
                    mm_started  <= 1'b0;
                    mm_finished <= 1'b0;
                end
            end

            // ── ATTN_V : O = A · V ────────────────────────────────────────
            ATTN_V: if (mm_phase_done) begin
                state       <= FINISH;
                mm_started  <= 1'b0;
                mm_finished <= 1'b0;
            end

            // ── FINISH ────────────────────────────────────────────────────
            FINISH: begin
                done  <= 1'b1;
                state <= IDLE;
            end

            default: state <= IDLE;
        endcase
    end
end

endmodule
