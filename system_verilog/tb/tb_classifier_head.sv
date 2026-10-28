// ============================================================================
// tb_classifier_head.sv
//
// Self-checking testbench for classifier_head.sv.
// Tests [CLS] token vector projection to binary sentiment logits (neg & pos)
// and verifies the comparator prediction bit.
// ============================================================================
`timescale 1ns / 1ps

module tb_classifier_head;

    localparam int D_MODEL = 16;
    localparam int P       = 16;

    logic clk = 0;
    always #5 clk = ~clk;

    logic reset;
    logic start;
    logic in_valid;
    logic signed [P-1:0][7:0] in_data;
    logic x_we;
    logic [15:0] x_waddr;
    logic signed [7:0] x_wdata;

    logic signed [31:0] logit_neg;
    logic signed [31:0] logit_pos;
    logic               prediction;
    logic               out_valid;
    logic               busy;
    logic               done;

    classifier_head #(
        .D_MODEL(D_MODEL),
        .P(P),
        .W_FILE("mem/blocks/classifier/cls_w.hex"),
        .B_FILE("mem/blocks/classifier/cls_b.hex")
    ) dut (
        .clk(clk),
        .reset(reset),
        .start(start),
        .in_valid(in_valid),
        .in_data(in_data),
        .x_we(x_we),
        .x_waddr(x_waddr),
        .x_wdata(x_wdata),
        .logit_neg(logit_neg),
        .logit_pos(logit_pos),
        .prediction(prediction),
        .out_valid(out_valid),
        .busy(busy),
        .done(done)
    );

    int errors = 0;

    // Task to run one test case
    task run_test(
        input string test_name,
        input logic signed [P-1:0][7:0] test_cls,
        input logic signed [31:0] exp_neg,
        input logic signed [31:0] exp_pos,
        input logic exp_pred
    );
        @(negedge clk);
        in_data  = test_cls;
        in_valid = 1'b1;
        start    = 1'b1;
        @(negedge clk);
        in_valid = 1'b0;
        start    = 1'b0;

        @(posedge done);
        @(posedge clk);

        $display("-------------------------------------------------");
        $display("TEST: %s", test_name);
        $display("  Logit Neg: got %0d, expected %0d", logit_neg, exp_neg);
        $display("  Logit Pos: got %0d, expected %0d", logit_pos, exp_pos);
        $display("  Prediction: got %0d (%s), expected %0d (%s)",
                 prediction, (prediction ? "POSITIVE" : "NEGATIVE"),
                 exp_pred,   (exp_pred   ? "POSITIVE" : "NEGATIVE"));

        if (logit_neg !== exp_neg) begin
            $display("[FAIL] logit_neg mismatch!");
            errors++;
        end
        if (logit_pos !== exp_pos) begin
            $display("[FAIL] logit_pos mismatch!");
            errors++;
        end
        if (prediction !== exp_pred) begin
            $display("[FAIL] prediction mismatch!");
            errors++;
        end
    endtask

    initial begin
        // 1. Prepare weight and bias files
        // W_neg = all +1, W_pos = all -1
        // B_neg = 10,     B_pos = 20
        int fd_w, fd_b;
        fd_w = $fopen("mem/blocks/classifier/cls_w.hex", "w");
        for (int i = 0; i < D_MODEL; i++) $fdisplay(fd_w, "01"); // W_neg = +1
        for (int i = 0; i < D_MODEL; i++) $fdisplay(fd_w, "ff"); // W_pos = -1 (-1 = 0xff)
        $fclose(fd_w);

        fd_b = $fopen("mem/blocks/classifier/cls_b.hex", "w");
        $fdisplay(fd_b, "0000000a"); // B_neg = 10
        $fdisplay(fd_b, "00000014"); // B_pos = 20
        $fclose(fd_b);

        reset    = 1'b1;
        start    = 1'b0;
        in_valid = 1'b0;
        in_data  = '0;
        x_we     = 1'b0;
        x_waddr  = '0;
        x_wdata  = '0;

        repeat (4) @(posedge clk);
        reset = 1'b0;
        repeat (2) @(posedge clk);

        $display("=================================================");
        $display("   TESTBENCH: Sentiment Classifier Head");
        $display("=================================================");

        // Test 1: X_CLS = all +2
        // Logit_neg = 16 * (2 * 1) + 10 = 32 + 10 = 42
        // Logit_pos = 16 * (2 * -1) + 20 = -32 + 20 = -12
        // Prediction = (-12 > 42) ? 1 : 0 = 0 (NEGATIVE)
        begin
            logic signed [P-1:0][7:0] x1;
            for (int i = 0; i < P; i++) x1[i] = 8'sd2;
            run_test("All +2 Tokens -> Expect NEGATIVE", x1, 32'sd42, -32'sd12, 1'b0);
        end

        // Test 2: X_CLS = all -3
        // Logit_neg = 16 * (-3 * 1) + 10 = -48 + 10 = -38
        // Logit_pos = 16 * (-3 * -1) + 20 = 48 + 20 = 68
        // Prediction = (68 > -38) ? 1 : 0 = 1 (POSITIVE)
        begin
            logic signed [P-1:0][7:0] x2;
            for (int i = 0; i < P; i++) x2[i] = -8'sd3;
            run_test("All -3 Tokens -> Expect POSITIVE", x2, -32'sd38, 32'sd68, 1'b1);
        end

        // Test 3: Standalone Byte-load mode
        // Write x_cls[0] = 5, all others 0
        // Logit_neg = 5 * 1 + 10 = 15
        // Logit_pos = 5 * -1 + 20 = 15
        // Equal logits: logit_pos > logit_neg is FALSE -> 0 (NEGATIVE)
        begin
            @(negedge clk);
            for (int i = 0; i < P; i++) begin
                @(negedge clk);
                x_we    = 1'b1;
                x_waddr = 16'(i);
                x_wdata = (i == 0) ? 8'sd5 : 8'sd0;
            end
            @(negedge clk);
            x_we  = 1'b0;
            start = 1'b1;
            @(negedge clk);
            start = 1'b0;

            @(posedge done);
            @(posedge clk);
            $display("-------------------------------------------------");
            $display("TEST: Byte-load X_CLS with Equal Logits (Tie-break)");
            $display("  Logit Neg: %0d, Logit Pos: %0d, Pred: %0d", logit_neg, logit_pos, prediction);
            if (logit_neg !== 32'sd15 || logit_pos !== 32'sd15 || prediction !== 1'b0) begin
                $display("[FAIL] Equal logits tie-break mismatch!");
                errors++;
            end
        end

        $display("=================================================");
        if (errors == 0) begin
            $display(">>> PASS classifier_head: ALL TESTS PASSED SUCCESSFULLY! <<<");
        end else begin
            $fatal(1, "[FAIL] %0d errors detected in classifier_head!", errors);
        end
        $display("=================================================");

        $finish;
    end

endmodule
