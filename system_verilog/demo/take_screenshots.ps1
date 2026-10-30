# takes all demo screenshots (run demo/run_demo.sh all first). run from system_verilog/:
#   powershell -ExecutionPolicy Bypass -File demo/take_screenshots.ps1 [matmul|mlp_layer|mlp_net]
param([string] $Only = "")

# name, waveform, view, from ns, to ns (overviews use the full sim time)
$shots = @(
    @("matmul/01_overview_dense",        "matmul_p4_dense", "matmul_overview", 0, 15530),
    @("matmul/02_overview_zero_skip",    "matmul_p4_zero_skip", "matmul_overview", 0, 8360),
    @("matmul/03_datapath_dense",        "matmul_p4_dense", "matmul_datapath", 20, 230),
    @("matmul/04_datapath_zero_skip",    "matmul_p4_zero_skip", "matmul_datapath", 20, 230),
    @("matmul/05_group_output",          "matmul_p4_zero_skip", "matmul_output", 640, 800),
    @("matmul/06_row_result",            "matmul_p4_zero_skip", "matmul_output", 1950, 2110),

    @("mlp_layer/01_overview",           "mlp_layer_p16", "mlp_layer_overview", 0, 83270),
    @("mlp_layer/02_load_and_mac",       "mlp_layer_p16", "mlp_layer_compute", 20, 330),
    @("mlp_layer/03_bias_requant_relu",  "mlp_layer_p16", "mlp_layer_postproc", 2740, 2900),

    @("mlp_net/01_overview_4_images",    "mlp_net_p16", "mlp_net_overview", 0, 592590),
    @("mlp_net/02_one_image_layers",     "mlp_net_p16", "mlp_net_layers", 0, 149000),
    @("mlp_net/03_fc1_to_fc2_handoff",   "mlp_net_p16", "mlp_net_handoff", 125950, 126350),
    @("mlp_net/04_logits_and_argmax",    "mlp_net_p16", "mlp_net_result", 147950, 148200)
)

foreach ($s in $shots) {
    if ($Only -and -not $s[0].StartsWith("$Only/")) { continue }
    & "$PSScriptRoot/capture.ps1" -Vcd "demo/waves/$($s[1]).fst" -Save "demo/gtkw/$($s[2]).gtkw" `
        -From $s[3] -To $s[4] -Out "demo/screenshots/$($s[0]).png"
}
