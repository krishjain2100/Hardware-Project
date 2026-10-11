`timescale 1ns / 1ps
`include "mlp_params.vh"

// Runs NUM_IMG images through mlp_top and checks layer-1, layer-2 and logit outputs
// bit-exactly against the PyTorch integer model (files from ../MLP/python/make_vectors.py).
// With ZERO_SKIP = 1 the hidden-layer buffers hold (index, value) lists of the nonzero
// activations; they are expanded back to dense vectors for the comparison.
// Run from the MLP_v2/ directory. With NUM_IMG == 1 the outputs are also dumped to
// out/hw_{l1,l2,logits}.txt (same format as ../MLP/out/torch_*.txt).
module tb_mlp;
    parameter P = 16;
    parameter ZERO_SKIP = 1;
    parameter NUM_IMG = 1;
    parameter W_FILE = "../MLP/mem/weights_p16.hex";
    parameter B_FILE = "../MLP/mem/bias.hex";
    parameter VERBOSE = 1;

    localparam D0 = `MLP_D0;
    localparam D1 = `MLP_D1;
    localparam D2 = `MLP_D2;
    localparam D3 = `MLP_D3;
    localparam MAX_CYCLES = 1000000;

    reg clk = 0;
    reg reset = 1;
    reg in_we = 0;
    reg [$clog2(D0)-1:0] in_addr = 0;
    reg signed [7:0] in_data = 0;
    reg start = 0;
    reg [$clog2(D3)-1:0] out_addr = 0;
    wire busy, done;
    wire signed [31:0] out_data;
    wire [$clog2(D3)-1:0] pred_class;

    reg signed [7:0] img_mem [0:NUM_IMG*D0-1];
    reg signed [7:0] exp_l1 [0:NUM_IMG*D1-1];
    reg signed [7:0] exp_l2 [0:NUM_IMG*D2-1];
    reg signed [31:0] exp_logit [0:NUM_IMG*D3-1];
    reg [7:0] exp_pred [0:NUM_IMG-1];
    reg [7:0] labels [0:NUM_IMG-1];
    reg signed [31:0] hw_logit [0:D3-1];
    reg signed [7:0] hw_l1 [0:D1-1];
    reg signed [7:0] hw_l2 [0:D2-1];

    mlp_top #(.P(P), .ZERO_SKIP(ZERO_SKIP), .W_FILE(W_FILE), .B_FILE(B_FILE)) dut (
        .clk(clk), .reset(reset),
        .in_we(in_we), .in_addr(in_addr), .in_data(in_data),
        .start(start), .busy(busy), .done(done),
        .out_addr(out_addr), .out_data(out_data), .pred_class(pred_class)
    );

    // buffer entry width, same formula as mlp_top
    localparam K_MAX = (D0 > D1) ? ((D0 > D2) ? D0 : D2) : ((D1 > D2) ? D1 : D2);
    localparam IW = (K_MAX > 1) ? $clog2(K_MAX) : 1;
    localparam EW = ZERO_SKIP ? IW + 8 : 8;

    always #5 clk = ~clk;

    integer i, j, cyc, total_cyc, err, err_l1, err_l2, err_lg, bad_imgs, correct, f, nz1, nz2;
    reg [EW-1:0] entry;

    // expand a buffer into a dense vector: list of (index, value) or plain values
    task expand_l1;
        begin
            for (j = 0; j < D1; j = j + 1) hw_l1[j] = 0;
            if (ZERO_SKIP) begin
                for (j = 0; j < dut.nnz_b; j = j + 1) begin
                    entry = dut.u_buf_b.memory[j];
                    if ((entry >> 8) >= D1 || entry[7:0] == 0) err_l1 = err_l1 + 1;
                    else hw_l1[(entry >> 8)] = entry[7:0];
                end
            end else begin
                for (j = 0; j < D1; j = j + 1) begin
                    entry = dut.u_buf_b.memory[j];
                    hw_l1[j] = entry[7:0];
                end
            end
        end
    endtask

    task expand_l2;
        begin
            for (j = 0; j < D2; j = j + 1) hw_l2[j] = 0;
            if (ZERO_SKIP) begin
                for (j = 0; j < dut.nnz_a; j = j + 1) begin
                    entry = dut.u_buf_a.memory[j];
                    if ((entry >> 8) >= D2 || entry[7:0] == 0) err_l2 = err_l2 + 1;
                    else hw_l2[(entry >> 8)] = entry[7:0];
                end
            end else begin
                for (j = 0; j < D2; j = j + 1) begin
                    entry = dut.u_buf_a.memory[j];
                    hw_l2[j] = entry[7:0];
                end
            end
        end
    endtask

    initial begin
        $readmemh("../MLP/mem/inputs.hex", img_mem);
        $readmemh("../MLP/mem/exp_l1.hex", exp_l1);
        $readmemh("../MLP/mem/exp_l2.hex", exp_l2);
        $readmemh("../MLP/mem/exp_logits.hex", exp_logit);
        $readmemh("../MLP/mem/exp_pred.hex", exp_pred);
        $readmemh("../MLP/mem/labels.hex", labels);

        total_cyc = 0;
        bad_imgs = 0;
        correct = 0;
        repeat (3) @(posedge clk);
        @(negedge clk) reset = 0;

        for (i = 0; i < NUM_IMG; i = i + 1) begin
            // load image through the input port
            for (j = 0; j < D0; j = j + 1) begin
                @(negedge clk);
                in_we = 1;
                in_addr = j;
                in_data = img_mem[i*D0 + j];
            end
            @(negedge clk);
            in_we = 0;

            // run inference, count clock edges from start to done
            start = 1;
            @(negedge clk);
            start = 0;
            cyc = 1;
            while (!done) begin
                @(negedge clk);
                cyc = cyc + 1;
                if (cyc > MAX_CYCLES) begin
                    $display("ERROR: timeout on image %0d", i);
                    $finish;
                end
            end
            total_cyc = total_cyc + cyc;

            // read logits through the output port (1-cycle read latency)
            for (j = 0; j < D3; j = j + 1) begin
                out_addr = j;
                @(negedge clk);
                hw_logit[j] = out_data;
            end

            // compare all layers
            err_l1 = 0;
            err_l2 = 0;
            err_lg = 0;
            expand_l1;
            expand_l2;
            nz1 = 0;
            nz2 = 0;
            for (j = 0; j < D1; j = j + 1) begin
                if (hw_l1[j] !== exp_l1[i*D1 + j]) err_l1 = err_l1 + 1;
                if (exp_l1[i*D1 + j] != 0) nz1 = nz1 + 1;
            end
            for (j = 0; j < D2; j = j + 1) begin
                if (hw_l2[j] !== exp_l2[i*D2 + j]) err_l2 = err_l2 + 1;
                if (exp_l2[i*D2 + j] != 0) nz2 = nz2 + 1;
            end
            if (ZERO_SKIP && (dut.nnz_b != nz1 || dut.nnz_a != nz2)) err_l1 = err_l1 + 1;
            for (j = 0; j < D3; j = j + 1)
                if (hw_logit[j] !== exp_logit[i*D3 + j]) err_lg = err_lg + 1;
            err = err_l1 + err_l2 + err_lg + (pred_class !== exp_pred[i]);
            if (err != 0) bad_imgs = bad_imgs + 1;
            if (pred_class == labels[i]) correct = correct + 1;

            if (VERBOSE || err != 0) begin
                $display("img %0d: pred %0d (golden %0d, label %0d)  cycles %0d  nonzero l1=%0d l2=%0d  mismatches l1=%0d l2=%0d logits=%0d  %s",
                         i, pred_class, exp_pred[i], labels[i], cyc, nz1, nz2, err_l1, err_l2, err_lg,
                         (err == 0) ? "PASS" : "FAIL");
            end
            if (NUM_IMG == 1) begin
                $display("class   hw_logit   torch_logit");
                for (j = 0; j < D3; j = j + 1)
                    $display("%5d %10d %13d", j, hw_logit[j], exp_logit[j]);
                f = $fopen("out/hw_logits.txt", "w");
                for (j = 0; j < D3; j = j + 1) $fdisplay(f, "%0d", hw_logit[j]);
                $fclose(f);
                f = $fopen("out/hw_l2.txt", "w");
                for (j = 0; j < D2; j = j + 1) $fdisplay(f, "%0d", hw_l2[j]);
                $fclose(f);
                f = $fopen("out/hw_l1.txt", "w");
                for (j = 0; j < D1; j = j + 1) $fdisplay(f, "%0d", hw_l1[j]);
                $fclose(f);
            end
        end

        $display("--------------------------------------------------");
        $display("P = %0d lanes, ZERO_SKIP = %0d, %0d image(s)", P, ZERO_SKIP, NUM_IMG);
        $display("bit-exact vs PyTorch : %0d / %0d images match %s", NUM_IMG - bad_imgs, NUM_IMG,
                 (bad_imgs == 0) ? "(ALL PASS)" : "(FAIL)");
        $display("accuracy vs labels   : %0d / %0d", correct, NUM_IMG);
        $display("cycles per inference : %0d", total_cyc / NUM_IMG);
        $display("--------------------------------------------------");
        $finish;
    end
endmodule
