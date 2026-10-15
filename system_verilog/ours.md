# bram.sv
- block ram -- dedicated memory -- block style - gud for large buffers and stuff
- takes 1 clock cycle for read or write
- single port ram
- if no INIT_FILE given -- ram storage--
- FPGA reset/power loss may discard it, and it is overwritten by later layers. In simulation, it lives in the simulator’s memory.

# reluElement.sv
- full combi

# packedRelu.sv
- combi+paralele
- spwans P reluElement blocks


# max pool
- hardcoded to 2x2 pooling 

# post proc
- hardocded for 32 bits to 8 bits

