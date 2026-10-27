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

    localparam int CW=(ELEMENTS>1)?$clog2(ELEMENTS+1):1;
    localparam int LW=(P>1)?$clog2(P):1;

    // Valid source lanes are compacted directly into one output row. Keeping
    // only this P-element staging register avoids the asynchronous P-port
    // reads that caused Vivado to dissolve the old flat_mem RAM into FFs.
    typedef enum logic [2:0] {IDLE,READ,WAIT_DATA,SCAN,EMIT} state_t;
    state_t state;
    logic [SRC_AW-1:0] src_index;
    logic [OUT_AW-1:0] group_index;
    logic [LW-1:0] src_lane,fill_lane;
    logic [CW-1:0] element_count;
    logic signed [P-1:0][7:0] source_row,output_row;
    logic [P-1:0] source_mask,output_mask;

    assign in_addr=src_index;
    assign busy=(state!=IDLE);
    assign out_group_we=(state==EMIT);
    assign out_group_addr=group_index;
    assign out_group_mask=output_mask;
    assign out_group_data=output_row;

    always_ff @(posedge clk) begin
        if(reset) begin
            state<=IDLE;
            src_index<='0;
            group_index<='0;
            src_lane<='0;
            fill_lane<='0;
            element_count<='0;
            source_row<='0;
            source_mask<='0;
            output_row<='0;
            output_mask<='0;
            done<=1'b0;
        end else begin
            done<=1'b0;
            case(state)
                IDLE: if(start) begin
                    src_index<='0;
                    group_index<='0;
                    src_lane<='0;
                    fill_lane<='0;
                    element_count<='0;
                    output_row<='0;
                    output_mask<='0;
                    state<=READ;
                end
                // READ presents in_addr to the synchronous source RAM;
                // WAIT_DATA captures its output one clock later.
                READ: state<=WAIT_DATA;
                WAIT_DATA: begin
                    source_row<=in_data;
                    source_mask<=in_group_mask;
                    src_lane<='0;
                    state<=SCAN;
                end
                SCAN: begin
                    if(source_mask[src_lane]) begin
                        output_row[fill_lane]<=source_row[src_lane];
                        output_mask[fill_lane]<=1'b1;
                        element_count<=element_count+1'b1;
                        if(fill_lane==P-1 || element_count+1'b1==ELEMENTS) begin
                            // EMIT lasts for one cycle. If this boundary falls
                            // inside a source row, resume at its following lane.
                            state<=EMIT;
                        end else begin
                            fill_lane<=fill_lane+1'b1;
                            if(src_lane==P-1) begin
                                src_index<=src_index+1'b1;
                                state<=READ;
                            end else src_lane<=src_lane+1'b1;
                        end
                    end else if(src_lane==P-1) begin
                        src_index<=src_index+1'b1;
                        state<=READ;
                    end else src_lane<=src_lane+1'b1;
                end
                EMIT: begin
                    if(element_count==ELEMENTS) begin
                        state<=IDLE;
                        done<=1'b1;
                    end else begin
                        group_index<=group_index+1'b1;
                        fill_lane<='0;
                        output_row<='0;
                        output_mask<='0;
                        if(src_lane==P-1) begin
                            src_index<=src_index+1'b1;
                            state<=READ;
                        end else begin
                            src_lane<=src_lane+1'b1;
                            state<=SCAN;
                        end
                    end
                end
                default: state<=IDLE;
            endcase
        end
    end
endmodule
