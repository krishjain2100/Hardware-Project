# Batch-mode out-of-context place and route for a parameterized RTL module.
#
# Usage from the repository root (same arguments as benchmark_module_synth.tcl):
#   vivado -mode batch -source system_verilog/vivado/benchmark_module_impl.tcl \
#     -tclargs <fpga_part> <top> <P> <clock_period_ns> <output_directory> [...]
#
# The top is synthesized out of context (no I/O buffers), so a top with more
# ports than the package has pins (gpt_decoder_top: 757 > 676) can still be
# implemented. The clock port is declared as driven by a global clock buffer
# (HD.CLK_SRC) so clock routing and skew are modelled. Ports are unconstrained,
# so only register-to-register paths are timed.
#
# Writes the post-synthesis reports of benchmark_module_synth.tcl, then routed
# timing (setup and hold), utilization, route status and power, plus
# summary_routed.csv.

set ::OOC 1
source [file join [file dirname [info script]] benchmark_module_synth.tcl]

set bufg [lindex [get_sites -filter {SITE_TYPE == BUFGCE}] 0]
if {[catch {set_property HD.CLK_SRC $bufg [get_ports clk]} msg]} {
    puts "WARNING: could not set HD.CLK_SRC on clk: $msg"
}

opt_design
place_design
phys_opt_design
route_design

write_checkpoint -force [file join $output_dir post_route.dcp]
report_timing_summary -delay_type min_max -max_paths 10 -file [file join $output_dir timing_summary_routed.rpt]
report_utilization -file [file join $output_dir utilization_routed.rpt]
report_route_status -file [file join $output_dir route_status.rpt]
report_power -file [file join $output_dir power_routed.rpt]

set wns_r "NA"
set whs_r "NA"
set setup_path [get_timing_paths -delay_type max -max_paths 1]
set hold_path  [get_timing_paths -delay_type min -max_paths 1]
if {[llength $setup_path] > 0} { set wns_r [get_property SLACK $setup_path] }
if {[llength $hold_path]  > 0} { set whs_r [get_property SLACK $hold_path] }

set routed_text [report_utilization -return_string]
set lut_r "NA"; set ff_r "NA"; set bram_r "NA"; set dsp_r "NA"
regexp -line {\|[[:space:]]*CLB LUTs\*?[[:space:]]*\|[[:space:]]*([0-9.]+)} $routed_text -> lut_r
regexp -line {\|[[:space:]]*CLB Registers[[:space:]]*\|[[:space:]]*([0-9.]+)} $routed_text -> ff_r
regexp -line {\|[[:space:]]*Block RAM Tile[[:space:]]*\|[[:space:]]*([0-9.]+)} $routed_text -> bram_r
regexp -line {\|[[:space:]]*DSPs[[:space:]]*\|[[:space:]]*([0-9.]+)} $routed_text -> dsp_r

set csv [open [file join $output_dir summary_routed.csv] w]
puts $csv "part,top,p,clock_period_ns,routed_wns_ns,routed_whs_ns,clb_luts,clb_registers,bram_tiles,dsps"
puts $csv "$part,$top,$p,$clock_ns,$wns_r,$whs_r,$lut_r,$ff_r,$bram_r,$dsp_r"
close $csv

puts "IMPL_COMPLETE part=$part top=$top P=$p clock_ns=$clock_ns WNS=$wns_r WHS=$whs_r LUT=$lut_r FF=$ff_r BRAM=$bram_r DSP=$dsp_r out=$output_dir"
