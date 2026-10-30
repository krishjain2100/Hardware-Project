// DS-CNN-S keyword spotter (Zhang et al., Hello Edge, Table 7).
// 49x10 MFCC -> Conv(64,10x4,s2,SAME) -> 4 x [DW(3x3,SAME),PW(1x1)]
// -> global average pool -> 12 logits. Batch-normalization is folded into
// exported integer weights/biases. One shared vector MAC processes each stage.
module audioCNN #(
    parameter int P=16, K_PAR=1, IMAGE_SLOTS=2,
    parameter bit OUTPUT_BACKPRESSURE=1'b0,
    parameter int S0=0,S1=0,S2=0,S3=0,S4=0,S5=0,S6=0,S7=0,S8=0,
    parameter W0_FILE="", B0_FILE="",
    parameter W1_FILE="", B1_FILE="", W2_FILE="", B2_FILE="",
    parameter W3_FILE="", B3_FILE="", W4_FILE="", B4_FILE="",
    parameter W5_FILE="", B5_FILE="", W6_FILE="", B6_FILE="",
    parameter W7_FILE="", B7_FILE="", W8_FILE="", B8_FILE="",
    parameter WF_FILE="", BF_FILE="",
    parameter int IN_GROUP_AW=(((490+P-1)/P)>1)?$clog2((490+P-1)/P):1,
    parameter int OUT_GROUP_AW=(((12+P-1)/P)>1)?$clog2((12+P-1)/P):1
)(
    input logic clk,reset,start,in_group_we,
    input logic [IN_GROUP_AW-1:0] in_group_addr,
    input logic [P-1:0] in_group_mask,
    input logic signed [P-1:0][7:0] in_group_data,
    input logic [OUT_GROUP_AW-1:0] out_group_addr,
    output logic signed [P-1:0][31:0] out_group_data,
    output logic [P-1:0] out_group_mask,
    output logic [3:0] pred_class,
    output logic busy,done,input_ready,result_valid,
    input logic result_ready,
    output logic [31:0] result_id
);
    localparam int G64=(64+P-1)/P, GF=(12+P-1)/P;
    localparam int BW=(IMAGE_SLOTS>1)?$clog2(IMAGE_SLOTS):1;
    localparam int INPUT_SIZE=490, FEATURE_SIZE=8000;
    initial begin
        if (P<1 || P>64 || K_PAR<1 || K_PAR>16 || IMAGE_SLOTS<2)
            $fatal(1,"audioCNN: invalid P, K_PAR or IMAGE_SLOTS");
    end
    // Input is banked so the host can fill the next clip during inference.
    (* ram_style="distributed" *) logic signed [7:0] input_mem [0:IMAGE_SLOTS*INPUT_SIZE-1];
    (* ram_style="distributed" *) logic signed [7:0] fmap_a [0:FEATURE_SIZE-1];
    (* ram_style="distributed" *) logic signed [7:0] fmap_b [0:FEATURE_SIZE-1];
    logic signed [7:0] gap [0:63];
    logic signed [31:0] logits [0:11];
    logic [IMAGE_SLOTS-1:0] allocated,pending;
    logic [31:0] sample_ids [0:IMAGE_SLOTS-1];
    logic [31:0] next_id;
    logic [BW-1:0] write_bank,read_bank;
    function automatic [BW-1:0] next_bank(input [BW-1:0] b);
        next_bank=(b==IMAGE_SLOTS-1)?'0:b+1'b1;
    endfunction
    assign input_ready=!reset && !allocated[write_bank];
    assign busy=|allocated;
    always_ff @(posedge clk) begin
        if (reset) begin
            allocated<='0;pending<='0;write_bank<='0;read_bank<='0;next_id<='0;result_id<='0;
        end else begin
            if (in_group_we && input_ready) begin
                for (int lane=0;lane<P;lane++)
                    if (in_group_mask[lane] && in_group_addr*P+lane<INPUT_SIZE)
                        input_mem[write_bank*INPUT_SIZE+in_group_addr*P+lane]<=in_group_data[lane];
            end
            if (start && input_ready) begin
                allocated[write_bank]<=1'b1;pending[write_bank]<=1'b1;
                sample_ids[write_bank]<=next_id;next_id<=next_id+1'b1;
                write_bank<=next_bank(write_bank);
            end
            if (state==IDLE && pending[read_bank]) begin
                pending[read_bank]<=1'b0;result_id<=sample_ids[read_bank];
            end
            if (state==HOLD && (!OUTPUT_BACKPRESSURE || result_ready)) begin
                allocated[read_bank]<=1'b0;read_bank<=next_bank(read_bank);
            end
        end
    end
    // ROM order: output channel major, then kernel/reduction term.
    (* rom_style="block" *) logic signed [7:0] w0 [0:64*40-1];
    (* rom_style="block" *) logic signed [7:0] w1 [0:64*9-1],w3 [0:64*9-1],w5 [0:64*9-1],w7 [0:64*9-1];
    (* rom_style="block" *) logic signed [7:0] w2 [0:64*64-1],w4 [0:64*64-1],w6 [0:64*64-1],w8 [0:64*64-1];
    (* rom_style="block" *) logic signed [7:0] wf [0:12*64-1];
    logic signed [31:0] b0 [0:63],b1 [0:63],b2 [0:63],b3 [0:63],b4 [0:63];
    logic signed [31:0] b5 [0:63],b6 [0:63],b7 [0:63],b8 [0:63],bf [0:11];
    initial begin
        if(W0_FILE!="")$readmemh(W0_FILE,w0); if(B0_FILE!="")$readmemh(B0_FILE,b0);
        if(W1_FILE!="")$readmemh(W1_FILE,w1); if(B1_FILE!="")$readmemh(B1_FILE,b1);
        if(W2_FILE!="")$readmemh(W2_FILE,w2); if(B2_FILE!="")$readmemh(B2_FILE,b2);
        if(W3_FILE!="")$readmemh(W3_FILE,w3); if(B3_FILE!="")$readmemh(B3_FILE,b3);
        if(W4_FILE!="")$readmemh(W4_FILE,w4); if(B4_FILE!="")$readmemh(B4_FILE,b4);
        if(W5_FILE!="")$readmemh(W5_FILE,w5); if(B5_FILE!="")$readmemh(B5_FILE,b5);
        if(W6_FILE!="")$readmemh(W6_FILE,w6); if(B6_FILE!="")$readmemh(B6_FILE,b6);
        if(W7_FILE!="")$readmemh(W7_FILE,w7); if(B7_FILE!="")$readmemh(B7_FILE,b7);
        if(W8_FILE!="")$readmemh(W8_FILE,w8); if(B8_FILE!="")$readmemh(B8_FILE,b8);
        if(WF_FILE!="")$readmemh(WF_FILE,wf); if(BF_FILE!="")$readmemh(BF_FILE,bf);
    end
    typedef enum logic [2:0] {IDLE,INIT,TERM,WRITE,HOLD} state_t;
    state_t state;
    logic [3:0] stage;
    logic [6:0] pixel;
    logic [6:0] term;
    logic [6:0] group;
    logic signed [31:0] accum [0:P-1];
    logic done_q;
    assign done=done_q;
    assign result_valid=(state==HOLD);
    logic signed [11:0][31:0] tree_values;
    logic tree_valid;
    logic signed [31:0] tree_value;
    logic [3:0] tree_index;
    for(genvar c=0;c<12;c++)assign tree_values[c]=logits[c];
    argmax_tree #(.LANES(12)) u_argmax (
        .values(tree_values),.mask(12'hfff),.valid(tree_valid),
        .value(tree_value),.index(tree_index));
    assign pred_class=tree_index;
    function automatic integer terms(input integer s);
        if(s==0)terms=40;
        else if(s==9)terms=125;
        else if(s==10 || s%2==0)terms=64;
        else terms=9;
    endfunction
    function automatic integer groups(input integer s);
        groups=(s==10)?GF:G64;
    endfunction
    function automatic integer pixels(input integer s);
        pixels=(s>=9)?1:125;
    endfunction
    function automatic integer shift_for(input integer s);
        case(s)
          0:shift_for=S0; 1:shift_for=S1; 2:shift_for=S2;
          3:shift_for=S3; 4:shift_for=S4; 5:shift_for=S5;
          6:shift_for=S6; 7:shift_for=S7; 8:shift_for=S8;
          default:shift_for=0;
        endcase
    endfunction
    function automatic signed [7:0] requant(input signed [31:0] value,input integer shift);
        logic signed [31:0] q;
        begin
            q=(shift>0)?((value+(32'sd1 << (shift-1))) >>> shift):value;
            if(q>127)requant=8'sd127;
            else if(q<0)requant=8'sd0;
            else requant=q[7:0];
        end
    endfunction
    function automatic signed [31:0] bias_at(input integer s,input integer c);
        case(s)
          0:bias_at=b0[c];1:bias_at=b1[c];2:bias_at=b2[c];
          3:bias_at=b3[c];4:bias_at=b4[c];5:bias_at=b5[c];
          6:bias_at=b6[c];7:bias_at=b7[c];8:bias_at=b8[c];
          10:bias_at=bf[c];default:bias_at=0;
        endcase
    endfunction
    function automatic signed [7:0] weight_at(input integer s,input integer c,input integer t);
        case(s)
          0:weight_at=w0[c*40+t];1:weight_at=w1[c*9+t];2:weight_at=w2[c*64+t];
          3:weight_at=w3[c*9+t];4:weight_at=w4[c*64+t];5:weight_at=w5[c*9+t];
          6:weight_at=w6[c*64+t];7:weight_at=w7[c*9+t];8:weight_at=w8[c*64+t];
          10:weight_at=wf[c*64+t];default:weight_at=0;
        endcase
    endfunction
    function automatic signed [7:0] operand_at(
        input integer s,input integer pix,input integer chan,input integer t);
        integer y,x,iy,ix;
        begin
            y=pix/5;x=pix%5;operand_at=0;
            if(s==0) begin
                iy=y*2+t/4-4;ix=x*2+t%4-1;
                if(iy>=0 && iy<49 && ix>=0 && ix<10)
                    operand_at=input_mem[read_bank*INPUT_SIZE+iy*10+ix];
            end else if(s==9)operand_at=fmap_a[t*64+chan];
            else if(s==10)operand_at=gap[t];
            else if(s%2==1)begin
                iy=y+t/3-1;ix=x+t%3-1;
                if(iy>=0 && iy<25 && ix>=0 && ix<5)
                    operand_at=fmap_a[(iy*5+ix)*64+chan];
            end else operand_at=fmap_b[pix*64+t];
        end
    endfunction
    logic signed [31:0] term_sum [0:P-1];
    always_comb begin
        for(int lane=0;lane<P;lane++)begin
            term_sum[lane]=0;
            if(group*P+lane<((stage==10)?12:64))
                for(int k=0;k<K_PAR;k++)
                    if(term+k<terms(stage))begin
                        if(stage==9)
                            term_sum[lane]=term_sum[lane]+$signed(operand_at(stage,pixel,group*P+lane,term+k));
                        else
                            term_sum[lane]=term_sum[lane]+$signed(operand_at(stage,pixel,group*P+lane,term+k)) *
                                $signed(weight_at(stage,group*P+lane,term+k));
                    end
        end
    end
    always_comb begin
        out_group_data='0;out_group_mask='0;
        for(int lane=0;lane<P;lane++)
            if(out_group_addr*P+lane<12) begin
                out_group_data[lane]=logits[out_group_addr*P+lane];
                out_group_mask[lane]=1'b1;
            end
    end
    always_ff @(posedge clk) begin
        if(reset) begin
            state<=IDLE;stage<=0;pixel<=0;term<=0;group<=0;
            done_q<=0;
            for(int lane=0;lane<P;lane++)accum[lane]<=0;
            for(int c=0;c<12;c++)logits[c]<=0;
        end else begin
            done_q<=0;
            case(state)
              IDLE:if(pending[read_bank]) begin
                  state<=INIT;stage<=0;pixel<=0;group<=0;
              end
              INIT:begin
                  term<=0;
                  for(int lane=0;lane<P;lane++)
                      accum[lane]<=((group*P+lane<((stage==10)?12:64))?bias_at(stage,group*P+lane):0);
                  state<=TERM;
              end
              TERM:begin
                  for(int lane=0;lane<P;lane++)
                      if(group*P+lane<((stage==10)?12:64))
                          accum[lane]<=accum[lane]+term_sum[lane];
                  if(term+K_PAR>=terms(stage))state<=WRITE;
                  else term<=term+K_PAR;
              end
              WRITE:begin
                  for(int lane=0;lane<P;lane++)if(group*P+lane<((stage==10)?12:64))begin
                      if(stage<9) begin
                          if(stage%2==0)fmap_a[pixel*64+group*P+lane]<=requant(accum[lane],shift_for(stage));
                          else fmap_b[pixel*64+group*P+lane]<=requant(accum[lane],shift_for(stage));
                      end else if(stage==9)begin
                          gap[group*P+lane]<=8'((accum[lane]+62)/125);
                      end else begin
                          logits[group*P+lane]<=accum[lane];
                      end
                  end
                  if(group+1<groups(stage))begin group<=group+1'b1;state<=INIT;end
                  else if(pixel+1<pixels(stage))begin group<=0;pixel<=pixel+1'b1;state<=INIT;end
                  else if(stage<10)begin stage<=stage+1'b1;pixel<=0;group<=0;state<=INIT;end
                  else begin state<=HOLD;done_q<=1;end
              end
              HOLD:if(!OUTPUT_BACKPRESSURE || result_ready)state<=IDLE;
              default:state<=IDLE;
            endcase
        end
    end
endmodule
