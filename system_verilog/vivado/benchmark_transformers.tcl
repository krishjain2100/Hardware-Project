# Canonical standalone transformer synthesis plus detailed critical-path reports.
if {$argc != 5 || [lindex $argv 1] ni {bert_encoder_top gpt_decoder_top} || [lindex $argv 2] != 16} {
    error "Usage: benchmark_transformers.tcl <part> <bert_encoder_top|gpt_decoder_top> 16 <clock_ns> <output_dir>"
}
set_param general.maxThreads 4
source [file join [file dirname [info script]] benchmark_module_synth.tcl]
report_timing -delay_type max -max_paths 50 -nworst 1 -path_type full -input_pins -file [file join $output_dir critical_paths.rpt]
check_timing -verbose -file [file join $output_dir check_timing.rpt]
foreach {label pattern} {softmax *u_softmax* ffn *u_ffn* layernorm *u_ln* attention *u_mhsa*} {
    set targets [get_cells -hierarchical -quiet -filter "NAME =~ $pattern && IS_SEQUENTIAL == 1"]
    if {[llength $targets]} {
        report_timing -to $targets -delay_type max -max_paths 5 -nworst 1 -path_type full -file [file join $output_dir timing_${label}.rpt]
    }
}
