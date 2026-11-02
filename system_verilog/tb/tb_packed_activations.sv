`timescale 1ns/1ps

module tb_packed_activations;
    parameter int DATA_WIDTH = 8;
    parameter int P = 6;

    logic signed [P-1:0][DATA_WIDTH-1:0] relu_in;
    logic signed [P-1:0][DATA_WIDTH-1:0] relu_out;

    int errors = 0;
    int signed expected;

    packedRelu #(
        .ELEMENT_WIDTH(DATA_WIDTH),
        .P(P)
    ) u_relu (
        .in_data(relu_in),
        .out_data(relu_out)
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

        // Repeatable exhaustive-style sweep across many changing values.
        for (int test_index = 0; test_index < 100; test_index++) begin
            for (int i = 0; i < P; i++) begin
                relu_in[i]   = (test_index*17 + i*29);
            end
            #1;
            check_relu();
        end

        if (errors == 0)
            $display("PASS packed ReLU: DATA_WIDTH=%0d P=%0d",
                     DATA_WIDTH, P);
        else
            $fatal(1, "FAIL: %0d packed activation errors", errors);
        $finish;
    end
endmodule
