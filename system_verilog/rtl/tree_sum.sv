// pairwise adder tree over N inputs, OUT_W must hold the full sum
module tree_sum #(
    parameter int N = 2,
    parameter int IN_W = 8,
    parameter int OUT_W = 16,
    parameter bit SIGNED = 1'b1
) (
    input logic [N-1:0][IN_W-1:0] in,
    output logic [OUT_W-1:0] sum
);
    localparam int LEVELS = (N > 1) ? $clog2(N) : 0;

    always_comb begin
        logic [OUT_W-1:0] t [N];
        for (int i = 0; i < N; i++)
            if (SIGNED) t[i] = OUT_W'($signed(in[i]));
            else t[i] = OUT_W'(in[i]);
        // level lvl adds t[i + 2^lvl] into t[i]
        for (int lvl = 0; lvl < LEVELS; lvl++)
            for (int i = 0; i < N; i++)
                if ((i % (2 << lvl)) == 0 && (i + (1 << lvl)) < N)
                    t[i] = t[i] + t[i + (1 << lvl)];
        sum = t[0];
    end
endmodule
