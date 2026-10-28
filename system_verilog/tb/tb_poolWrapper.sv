`timescale 1ns/1ps

module tb_poolWrapper;
    localparam int P=16, DW=8, H=4, W=4, C=6;
    localparam int G=(C+P-1)/P, IN_ROWS=H*W*G, OH=2, OW=2, OUT_ROWS=OH*OW*G;
    logic clk=0, reset=1, start=0; always #5 clk=~clk;
    logic [$clog2(IN_ROWS)-1:0] in_addr;
    logic signed [P-1:0][DW-1:0] in_data;
    logic out_we, busy, done;
    logic [$clog2(OUT_ROWS)-1:0] out_addr;
    logic signed [P-1:0][DW-1:0] out_data;
    logic signed [P-1:0][DW-1:0] mem [0:IN_ROWS-1];
    logic signed [P-1:0][DW-1:0] got [0:OUT_ROWS-1];

    poolWrapper #(.DATA_WIDTH(DW),.P(P),.IN_H(H),.IN_W(W),.CHANNELS(C),
      .OUT_ADDR_WIDTH($clog2(OUT_ROWS)),.IN_ADDR_WIDTH($clog2(IN_ROWS))) dut(.*);
    always_ff @(posedge clk) begin
        in_data <= mem[in_addr];
        if (out_we) got[out_addr] <= out_data;
    end

    integer errors;
    initial begin
        errors=0;
        for (int r=0;r<IN_ROWS;r++) begin
            mem[r]='0;
            for (int l=0;l<C;l++) mem[r][l]=r*3+l;
        end
        repeat(3) @(negedge clk); reset=0;
        @(negedge clk); start=1; @(negedge clk); start=0;
        while (!done) begin @(negedge clk); if ($time>2_000_000) $fatal(1,"Pool timeout"); end
        @(negedge clk); // done comes with the last out_we; let that write land in got
        // Verify every valid channel against the corresponding 2x2 window.
        for (int oy=0;oy<OH;oy++) for (int ox=0;ox<OW;ox++) for (int l=0;l<C;l++) begin
            int e, a0, a1, a2, a3;
            a0=((oy*2)*W+ox*2)*G; a1=a0+G; a2=a0+W*G; a3=a2+G;
            e=mem[a0][l]; if (mem[a1][l]>e)e=mem[a1][l]; if (mem[a2][l]>e)e=mem[a2][l]; if (mem[a3][l]>e)e=mem[a3][l];
            if (got[(oy*OW+ox)*G][l] !== e[DW-1:0]) begin $error("pool output mismatch row=%0d lane=%0d",(oy*OW+ox),l); errors++; end
        end
        if (errors) $fatal(1,"Pool test failed: %0d errors",errors);
        $display("PASS poolWrapper"); $finish;
    end
endmodule
