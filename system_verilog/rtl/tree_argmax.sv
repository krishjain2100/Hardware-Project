// pairwise max tree, invalid inputs never win, ties go to the lowest index
module tree_argmax #(
    parameter int N = 2,
    parameter int W = 32,
    parameter int IW = (N > 1) ? $clog2(N) : 1
) (
    input logic [N-1:0][W-1:0] val,
    input logic [N-1:0] ok,
    output logic signed [W-1:0] max_val,
    output logic [IW-1:0] max_idx,
    output logic max_ok
);
    localparam int LEVELS = (N > 1) ? $clog2(N) : 0;

    always_comb begin
        logic signed [W-1:0] v [N];
        logic [IW-1:0] id [N];
        logic k [N];
        for (int i = 0; i < N; i++) begin
            v[i] = val[i];
            id[i] = IW'(i);
            k[i] = ok[i];
        end
        // level lvl compares slot i with slot i + 2^lvl
        for (int lvl = 0; lvl < LEVELS; lvl++)
            for (int i = 0; i < N; i++)
                if ((i % (2 << lvl)) == 0 && (i + (1 << lvl)) < N)
                    if (k[i + (1 << lvl)] && (!k[i] || (v[i + (1 << lvl)] > v[i]))) begin
                        v[i] = v[i + (1 << lvl)];
                        id[i] = id[i + (1 << lvl)];
                        k[i] = 1'b1;
                    end
        max_val = v[0];
        max_idx = id[0];
        max_ok = k[0];
    end
endmodule
