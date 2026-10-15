module flatten_hwc #(
    parameter int HEIGHT=10, WIDTH=8, CHANNELS=16, P=16,
    parameter int SRC_GROUPS=(CHANNELS+P-1)/P,
    parameter int SRC_AW=(HEIGHT*WIDTH*SRC_GROUPS>1)?$clog2(HEIGHT*WIDTH*SRC_GROUPS):1,
    parameter int ELEMENTS=HEIGHT*WIDTH*CHANNELS,
    parameter int OUT_GROUPS=(ELEMENTS+P-1)/P,
    parameter int OUT_AW=(OUT_GROUPS>1)?$clog2(OUT_GROUPS):1
    )(
    input logic clk,reset,start,
    output logic [SRC_AW-1:0] in_addr,
    input logic signed [P-1:0][7:0] in_data,
    input logic [P-1:0] in_group_mask,
    output logic out_group_we,
    output logic [OUT_AW-1:0] out_group_addr,
    output logic [P-1:0] out_group_mask,
    output logic signed [P-1:0][7:0] out_group_data,
    output logic busy,done
    );

    localparam int SRC_TOTAL=HEIGHT*WIDTH*SRC_GROUPS;
    localparam int CW=(ELEMENTS>1)?$clog2(ELEMENTS+1):1;
    localparam int LW=(P>1)?$clog2(P):1;

    typedef enum logic [2:0] {IDLE,READ,WAIT_DATA,SCAN,OUTPUT} state_t;
    state_t state;
    logic [SRC_AW-1:0] src_index;
    logic [LW-1:0] lane;
    logic [CW-1:0] write_count,out_count;
    logic signed [P-1:0][7:0] row_data;
    logic [P-1:0] row_mask;
    logic signed [7:0] flat_mem [0:ELEMENTS-1];
    
    assign in_addr=src_index;
    assign busy=(state!=IDLE);
    always_comb begin
        out_group_we=1'b0; out_group_addr=out_count/P;
        out_group_mask='0; out_group_data='0;
        if(state==OUTPUT) begin
            out_group_we=1'b1;
            for(int p=0;p<P;p++) if(out_count+p<ELEMENTS) begin
                out_group_data[p]=flat_mem[out_count+p]; out_group_mask[p]=1'b1;
            end
        end
    end
    always_ff @(posedge clk) begin
        if(reset) begin state<=IDLE; src_index<='0; lane<='0; write_count<='0; out_count<='0; done<=0; end
        else begin
            done<=0;
            case(state)
                IDLE: if(start) begin src_index<='0; write_count<='0; lane<='0; state<=READ; end
                // READ presents in_addr to the synchronous source RAM;
                // WAIT_DATA captures its output one clock later.
                READ: state<=WAIT_DATA;
                WAIT_DATA: begin row_data<=in_data; row_mask<=in_group_mask; lane<='0; state<=SCAN; end
                SCAN: begin
                    if(row_mask[lane]) begin flat_mem[write_count]<=row_data[lane]; write_count<=write_count+1'b1; end
                    if(lane==P-1) begin
                        if(src_index==SRC_TOTAL-1) begin out_count<='0; state<=OUTPUT; end
                        else begin src_index<=src_index+1'b1; state<=READ; end
                    end else lane<=lane+1'b1;
                end
                OUTPUT: if(out_count+P>=ELEMENTS) begin state<=IDLE; done<=1'b1; end
                         else out_count<=out_count+P;
                default: state<=IDLE;
            endcase
        end
    end
endmodule
