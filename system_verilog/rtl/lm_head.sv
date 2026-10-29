// ============================================================================
// lm_head.sv
//
// Language Model Head for TinyStories GPT Decoder.
//
// Computes vocabulary logits and extracts the predicted next_token_id:
//   1. Logits = X_final · W_lm + B_lm  (shape 1 × VOCAB_SIZE)
//      Uses matmul_v2.sv (1 × D_MODEL · D_MODEL × VOCAB_SIZE).
//   2. Streaming Argmax:
//      Continuously compares incoming logit groups across P parallel lanes
//      to find argmax_{v} Logits[v].
//   3. Emits predicted next_token_id and best_logit.
// ============================================================================
`timescale 1ns / 1ps

module lm_head #(
    parameter int D_MODEL     = 64,
    parameter int VOCAB_SIZE  = 512,
    parameter int P           = 16,
    parameter W_LM_FILE       = "",
    parameter B_LM_FILE       = ""
)(
    input  logic                      clk,
    input  logic                      reset,
    input  logic                      start,

    // Token representation input vector (D_MODEL signed INT8 elements)
    input  logic                      in_valid,
    input  logic signed [D_MODEL-1:0][7:0] in_data,

    // Byte-write interface for loading X
    input  logic                      x_we,
    input  logic [15:0]               x_waddr,
    input  logic signed [7:0]         x_wdata,

    // Output prediction
    output logic [15:0]               next_token_id,
    output logic signed [31:0]        best_logit,
    output logic                      out_valid,
    output logic                      busy,
    output logic                      done
);

    localparam int VOCAB_GROUPS = (VOCAB_SIZE + P - 1) / P;
    localparam int W_LM_DEPTH   = VOCAB_GROUPS * D_MODEL;
    localparam int AW           = 16;

    // ─── Input Token Vector Storage ─────────────────────────────────────────
    logic signed [7:0] x_reg [0:D_MODEL-1];

    always_ff @(posedge clk) begin
        if (x_we && (x_waddr < D_MODEL)) begin
            x_reg[x_waddr] <= x_wdata;
        end else if (in_valid) begin
            for (int i = 0; i < D_MODEL; i++) begin
                x_reg[i] <= in_data[i];
            end
        end
    end

    // ─── Weights and Biases Storage ─────────────────────────────────────────
    logic [15:0]       w_b_addr;
    logic [P-1:0][7:0] w_b_data;

    packed_row_rom #(
        .ELEMENT_WIDTH(8), .ELEMENTS_PER_ROW(P),
        .NUM_ROWS(W_LM_DEPTH), .ADDR_WIDTH(AW), .INIT_FILE(W_LM_FILE)
    ) u_w_lm_rom (
        .clk(clk),
        .row_addr(w_b_addr),
        .row_data(w_b_data)
    );

    logic signed [31:0] b_mem [0:VOCAB_SIZE-1];
    initial begin
        for (int i = 0; i < VOCAB_SIZE; i++) b_mem[i] = 32'sd0;
        if (B_LM_FILE != "") $readmemh(B_LM_FILE, b_mem);
    end

    // ─── matmul_v2 Engine ───────────────────────────────────────────────────
    logic         mm_start, mm_busy, mm_done;
    logic [AW-1:0] mm_a_addr;
    logic signed [7:0] mm_a_data;
    logic         mm_c_valid;
    logic [15:0]  mm_c_row, mm_c_base;
    logic [P-1:0] mm_c_mask;
    logic signed [P-1:0][31:0] mm_c_data;

    always_ff @(posedge clk) begin
        if (mm_a_addr < D_MODEL)
            mm_a_data <= x_reg[mm_a_addr];
        else
            mm_a_data <= 8'sd0;
    end

    matmul_v2 #(.P(P), .ZERO_SKIP(1'b0), .AW(AW), .BW(AW), .KW(1)) u_matmul_lm (
        .clk(clk),
        .reset(reset),
        .start(mm_start),
        .m_dim(16'd1),
        .k_dim(16'(D_MODEL)),
        .n_dim(16'(VOCAB_SIZE)),
        .a_addr(mm_a_addr),
        .a_data(mm_a_data),
        .a_idx('0),
        .a_row(),
        .a_nnz('0), .a_ready(1'b1),
        .b_base(16'd0),
        .b_addr(w_b_addr),
        .b_data(w_b_data),
        .c_group_valid(mm_c_valid),
        .c_group_row(mm_c_row),
        .c_group_base_col(mm_c_base),
        .c_group_mask(mm_c_mask),
        .c_group_data(mm_c_data),
        .busy(mm_busy),
        .done(mm_done)
    );

    // ─── Bias Add (registered) ───────────────────────────────────────────────
    // Groups always start at a multiple of P, so lane l reads entry
    // grp*P + l: each lane's bias is a small function of the group index
    // instead of a full VOCAB_SIZE-way mux on mm_c_base + l.
    localparam int LP = (P > 1) ? $clog2(P) : 1;

    logic                      s1_valid;
    logic [15:0]               s1_base;
    logic [P-1:0]              s1_ok;
    logic signed [P-1:0][31:0] s1_logit;

    always_ff @(posedge clk) begin
        if (reset) s1_valid <= 1'b0;
        else       s1_valid <= mm_c_valid;
        s1_base <= mm_c_base;
        for (int l = 0; l < P; l++) begin
            s1_ok[l]    <= (int'(mm_c_base) + l < VOCAB_SIZE);
            s1_logit[l] <= mm_c_data[l] + b_mem[(int'(mm_c_base >> LP) * P + l) % VOCAB_SIZE];
        end
    end

    // ─── Intra-group Argmax Tree (registered) ───────────────────────────────
    // Pairwise tree; the higher-index side wins only when strictly greater,
    // so ties resolve to the lowest index exactly as the serial scan did.
    logic signed [31:0] grp_best_logit;
    logic [15:0]        grp_best_idx;

    always_comb begin
        logic signed [31:0] val [P];
        logic [15:0]        idx [P];
        logic               ok  [P];
        for (int l = 0; l < P; l++) begin
            val[l] = s1_logit[l];
            idx[l] = s1_base + 16'(l);
            ok[l]  = s1_ok[l];
        end
        for (int st = 1; st < P; st = st * 2) begin
            for (int i = 0; i + st < P; i = i + 2 * st) begin
                if (ok[i + st] && (!ok[i] || (val[i + st] > val[i]))) begin
                    val[i] = val[i + st];
                    idx[i] = idx[i + st];
                    ok[i]  = 1'b1;
                end
            end
        end
        grp_best_logit = val[0];
        grp_best_idx   = idx[0];
    end

    logic               s2_valid;
    logic signed [31:0] s2_best_logit;
    logic [15:0]        s2_best_idx;

    always_ff @(posedge clk) begin
        if (reset) s2_valid <= 1'b0;
        else       s2_valid <= s1_valid;
        s2_best_logit <= grp_best_logit;
        s2_best_idx   <= grp_best_idx;
    end

    // ─── Streaming Argmax Registers & Control FSM ───────────────────────────
    typedef enum logic [1:0] {
        IDLE,
        COMPUTE,
        DONE_STATE
    } state_t;

    state_t state;
    logic first_group;
    logic mm_finished;

    always_ff @(posedge clk) begin
        if (reset) begin
            state         <= IDLE;
            mm_start      <= 1'b0;
            busy          <= 1'b0;
            done          <= 1'b0;
            out_valid     <= 1'b0;
            next_token_id <= '0;
            best_logit    <= -32'sd2147483647;
            first_group   <= 1'b1;
            mm_finished   <= 1'b0;
        end else begin
            mm_start  <= 1'b0;
            done      <= 1'b0;
            out_valid <= 1'b0;

            case (state)
                IDLE: begin
                    if (start || in_valid) begin
                        state       <= COMPUTE;
                        mm_start    <= 1'b1;
                        busy        <= 1'b1;
                        first_group <= 1'b1;
                        mm_finished <= 1'b0;
                        best_logit  <= -32'sd2147483647;
                    end else begin
                        busy <= 1'b0;
                    end
                end

                COMPUTE: begin
                    if (s2_valid) begin
                        if (first_group || (s2_best_logit > best_logit)) begin
                            best_logit    <= s2_best_logit;
                            next_token_id <= s2_best_idx;
                            first_group   <= 1'b0;
                        end
                    end
                    // finish once the last group has left the bias/tree stages
                    if (mm_done) mm_finished <= 1'b1;
                    if ((mm_done || mm_finished) && !mm_c_valid && !s1_valid && !s2_valid) begin
                        state <= DONE_STATE;
                    end
                end

                DONE_STATE: begin
                    done      <= 1'b1;
                    out_valid <= 1'b1;
                    busy      <= 1'b0;
                    state     <= IDLE;
                end

                default: state <= IDLE;
            endcase
        end
    end

endmodule
