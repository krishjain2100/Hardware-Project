`timescale 1ns/1ps

module tb_packed_activations;
    parameter int DATA_WIDTH = 8;
    parameter int P = 6;

    logic signed [P-1:0][DATA_WIDTH-1:0] relu_in;
    logic signed [P-1:0][DATA_WIDTH-1:0] relu_out;
    logic signed [P-1:0][DATA_WIDTH-1:0] pool_in00;
    logic signed [P-1:0][DATA_WIDTH-1:0] pool_in01;
    logic signed [P-1:0][DATA_WIDTH-1:0] pool_in10;
    logic signed [P-1:0][DATA_WIDTH-1:0] pool_in11;
    logic signed [P-1:0][DATA_WIDTH-1:0] pool_out;

    int errors = 0;
    int signed expected;

    packedRelu #(
        .ELEMENT_WIDTH(DATA_WIDTH),
        .P(P)
    ) u_relu (
        .in_data(relu_in),
        .out_data(relu_out)
    );

    packedMaxPool #(
        .DATA_WIDTH(DATA_WIDTH),
        .P(P)
    ) u_pool (
        .inRow00(pool_in00),
        .inRow01(pool_in01),
        .inRow10(pool_in10),
        .inRow11(pool_in11),
        .outRow(pool_out)
    );

    task automatic check_relu;
        for (int i = 0; i < P; i++) begin
            expected = $signed(relu_in[i]);
            if (expected < 0)
                expected = 0;
            if ($signed(relu_out[i]) !== expected) begin
                $error("ReLU lane %0d: got %0d, expected %0d",
                       i, $signed(relu_out[i]), expected);
                errors++;
            end
        end
    endtask

    task automatic check_pool;
        int signed candidate;
        for (int i = 0; i < P; i++) begin
            expected = $signed(pool_in00[i]);
            candidate = $signed(pool_in01[i]);
            if (candidate > expected) expected = candidate;
            candidate = $signed(pool_in10[i]);
            if (candidate > expected) expected = candidate;
            candidate = $signed(pool_in11[i]);
            if (candidate > expected) expected = candidate;
            if ($signed(pool_out[i]) !== expected) begin
                $error("MaxPool lane %0d: got %0d, expected %0d",
                       i, $signed(pool_out[i]), expected);
                errors++;
            end
        end
    endtask

    initial begin
        // Boundary values plus mixed signs in independent lanes.
        for (int i = 0; i < P; i++)
            relu_in[i] = (i == 0) ? -128 :
                         (i == 1) ? -1 :
                         (i == 2) ? 0 :
                         (i == 3) ? 1 :
                         (i == 4) ? 127 : -37;
        #1;
        check_relu();

        // Each lane puts its maximum in a different position. Lane zero is
        // deliberately all-negative to verify signed comparison.
        for (int i = 0; i < P; i++) begin
            pool_in00[i] = -20 + i;
            pool_in01[i] = -30 + (4*i);
            pool_in10[i] =  10 - (3*i);
            pool_in11[i] =  -5 + (2*i);
        end
        pool_in00[0] = -8;
        pool_in01[0] = -2;
        pool_in10[0] = -11;
        pool_in11[0] = -5;
        #1;
        check_pool();

        // Repeatable exhaustive-style sweep across many changing values.
        for (int test_index = 0; test_index < 100; test_index++) begin
            for (int i = 0; i < P; i++) begin
                relu_in[i]   = (test_index*17 + i*29);
                pool_in00[i] = (test_index*11 + i*3);
                pool_in01[i] = (test_index*7  - i*13);
                pool_in10[i] = (test_index*5  + i*19);
                pool_in11[i] = (test_index*23 - i*2);
            end
            #1;
            check_relu();
            check_pool();
        end

        if (errors == 0)
            $display("PASS packed ReLU and max-pool: DATA_WIDTH=%0d P=%0d",
                     DATA_WIDTH, P);
        else
            $fatal(1, "FAIL: %0d packed activation errors", errors);
        $finish;
    end
endmodule
