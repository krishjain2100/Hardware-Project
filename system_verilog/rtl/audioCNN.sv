// DS-CNN-S keyword spotter (Zhang et al., Hello Edge, Table 7).
// 49x10 MFCC -> Conv(64,10x4,s2,SAME) -> 4 x [DW(3x3,SAME),PW(1x1)]
// -> global average pool -> 12 logits. Batch-normalization is folded into
// exported integer weights/biases. Three independently scheduled compute
// stages overlap clips through bounded, reusable intermediate feature buffers.
module audioCNN #(
    parameter int P=8, K_PAR=16, IMAGE_SLOTS=3,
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
    localparam int POINT_WORDS=(K_PAR+P-2)/P+1;
    // Keep the pooled feature-map read count within one RAM's port budget.
    localparam int POOL_PAR=(K_PAR<8)?K_PAR:8;
    localparam int BW=(IMAGE_SLOTS>1)?$clog2(IMAGE_SLOTS):1;
    localparam int INPUT_SIZE=490, FEATURE_SIZE=8000;
    initial begin
        if (P<1 || P>64 || K_PAR<1 || K_PAR>16 || IMAGE_SLOTS<2)
            $fatal(1,"audioCNN: invalid P, K_PAR or IMAGE_SLOTS");
    end
    // Input is banked so the host can fill the next clip during inference.
    (* ram_style="distributed" *) logic signed [7:0] input_mem [0:IMAGE_SLOTS*INPUT_SIZE-1];
    // Stage 0 and stage 4 boundary maps retain one map for each live clip.
    (* ram_style="distributed" *) logic [P*8-1:0] stage0_mem [0:IMAGE_SLOTS*125*G64-1];
    (* ram_style="distributed" *) logic [P*8-1:0] stage4_mem [0:IMAGE_SLOTS*125*G64-1];
    (* ram_style="distributed" *) logic [P*8-1:0] mid_a [0:125*G64-1];
    (* ram_style="distributed" *) logic [P*8-1:0] mid_b [0:125*G64-1];
    (* ram_style="distributed" *) logic [P*8-1:0] fmap_a [0:125*G64-1];
    (* ram_style="distributed" *) logic [P*8-1:0] fmap_b [0:125*G64-1];
    logic signed [7:0] gap [0:63];
    logic signed [31:0] logits [0:11];
    logic [IMAGE_SLOTS-1:0] allocated,pending0,pending1,pending2;
    logic [31:0] sample_ids [0:IMAGE_SLOTS-1];
    logic [31:0] next_id;
    logic [BW-1:0] write_bank,retire_bank;
    logic [BW-1:0] cursor [0:2], active_bank [0:2];
    typedef enum logic [2:0] {IDLE,INIT,TERM,WRITE,HOLD} state_t;
    state_t state [0:2];
    logic [2:0] stage_done;
    function automatic [BW-1:0] next_bank(input [BW-1:0] b);
        next_bank=(b==IMAGE_SLOTS-1)?'0:b+1'b1;
    endfunction
    assign input_ready=!reset && !allocated[write_bank];
    assign busy=|allocated;
    always_ff @(posedge clk) begin
        if (reset) begin
            allocated<='0;pending0<='0;pending1<='0;pending2<='0;
            write_bank<='0;retire_bank<='0;next_id<='0;result_id<='0;
            for(int e=0;e<3;e++)begin cursor[e]<='0;active_bank[e]<='0;end
        end else begin
            if (in_group_we && input_ready) begin
                for (int lane=0;lane<P;lane++)
                    if (in_group_mask[lane] && in_group_addr*P+lane<INPUT_SIZE)
                        input_mem[write_bank*INPUT_SIZE+in_group_addr*P+lane]<=in_group_data[lane];
            end
            if (start && input_ready) begin
                allocated[write_bank]<=1'b1;pending0[write_bank]<=1'b1;
                sample_ids[write_bank]<=next_id;next_id<=next_id+1'b1;
                write_bank<=next_bank(write_bank);
            end
            for(int e=0;e<3;e++)begin
                if(state[e]==IDLE && pending_for(e,cursor[e]))begin
                    active_bank[e]<=cursor[e];cursor[e]<=next_bank(cursor[e]);
                    case(e)
                      0:pending0[cursor[e]]<=0;
                      1:pending1[cursor[e]]<=0;
                      2:begin pending2[cursor[e]]<=0;result_id<=sample_ids[cursor[e]];end
                    endcase
                end
            end
            if(stage_done[0])pending1[active_bank[0]]<=1;
            if(stage_done[1])pending2[active_bank[1]]<=1;
            if(state[2]==HOLD && (!OUTPUT_BACKPRESSURE || result_ready))begin
                allocated[retire_bank]<=0;retire_bank<=next_bank(retire_bank);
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
    logic [3:0] stage [0:2];
    logic [6:0] pixel [0:2],term [0:2],group [0:2];
    // Flat lane storage avoids unsupported multidimensional RAM inference.
    logic signed [31:0] accum [0:3*P-1];
    logic [P*8-1:0] write_group [0:2];
    function automatic logic pending_for(input integer e,input integer b);
        case(e)
          0:pending_for=pending0[b];
          1:pending_for=pending1[b];
          default:pending_for=pending2[b];
        endcase
    endfunction
    function automatic integer first_stage(input integer e);
        case(e)
          0:first_stage=0;
          1:first_stage=1;
          default:first_stage=5;
        endcase
    endfunction
    function automatic integer last_stage(input integer e);
        case(e)
          0:last_stage=0;
          1:last_stage=4;
          default:last_stage=10;
        endcase
    endfunction
    logic done_q;
    assign done=done_q;
    assign result_valid=(state[2]==HOLD);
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
    // ReLU bounds each of the 125 pooling inputs to 0..127, so the rounded
    // numerator is at most 125*127+62=15937 and fits in 14 bits. Keeping the
    // division unsigned and narrow avoids a 32-bit signed divider in hardware.
    function automatic [7:0] pool_average(input signed [31:0] value);
        logic [13:0] rounded_sum;
        begin
            rounded_sum=value[13:0]+14'd62;
            pool_average=8'(rounded_sum/14'd125);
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
    function automatic signed [7:0] engine_weight(input integer e,input integer s,input integer c,input integer t);
        engine_weight=0;
        case(e)
          0:engine_weight=w0[c*40+t];
          1:case(s)
              1:engine_weight=w1[c*9+t];2:engine_weight=w2[c*64+t];
              3:engine_weight=w3[c*9+t];4:engine_weight=w4[c*64+t];
              default:;
            endcase
          2:case(s)
              5:engine_weight=w5[c*9+t];6:engine_weight=w6[c*64+t];
              7:engine_weight=w7[c*9+t];8:engine_weight=w8[c*64+t];
              10:engine_weight=wf[c*64+t];default:;
            endcase
          default:;
        endcase
    endfunction
    function automatic integer neighbor_index(input integer pix,input integer t);
        integer y,x,iy,ix;
        begin
            y=pix/5;x=pix%5;iy=y+t/3-1;ix=x+t%3-1;
            neighbor_index=(iy>=0 && iy<25 && ix>=0 && ix<5)?iy*5+ix:-1;
        end
    endfunction
    // Read packed words once per reduction term, then select bytes for lanes.
    // Engine 1 and engine 2 own distinct maps, so each map has at most nine
    // depthwise reads or eight pooling reads in any cycle.
    logic signed [7:0] input_term [0:K_PAR-1];
    logic [P*8-1:0] mid_word [0:K_PAR-1],tail_word [0:K_PAR-1];
    logic [P*8-1:0] mid_point_word [0:POINT_WORDS-1];
    logic [P*8-1:0] tail_point_word [0:POINT_WORDS-1];
    always @(*) begin
        integer t0,iy,ix;
        for(int k=0;k<K_PAR;k++)begin
            input_term[k]=0;
            t0=term[0]+k;
            iy=(pixel[0]/5)*2+t0/4-4;
            ix=(pixel[0]%5)*2+t0%4-1;
            if(state[0]==TERM && t0<40 && iy>=0 && iy<49 && ix>=0 && ix<10)
                input_term[k]=input_mem[active_bank[0]*INPUT_SIZE+iy*10+ix];
        end
    end
    always @(*) begin
        integer n;
        for(int g=0;g<POINT_WORDS;g++)begin
            mid_point_word[g]=0;
            if(state[1]==TERM && (stage[1]==2 || stage[1]==4) && term[1]/P+g<G64)
                mid_point_word[g]=mid_b[pixel[1]*G64+term[1]/P+g];
        end
        for(int k=0;k<K_PAR;k++)begin
            mid_word[k]=0;
            n=neighbor_index(pixel[1],term[1]+k);
            if(state[1]==TERM && k<9 && term[1]+k<9 && n>=0)begin
                case(stage[1])
                  1:mid_word[k]=stage0_mem[(active_bank[1]*125+n)*G64+group[1]];
                  3:mid_word[k]=mid_a[n*G64+group[1]];
                  default:;
                endcase
            end
        end
    end
    always @(*) begin
        integer n;
        for(int g=0;g<POINT_WORDS;g++)begin
            tail_point_word[g]=0;
            if(state[2]==TERM && (stage[2]==6 || stage[2]==8) && term[2]/P+g<G64)
                tail_point_word[g]=fmap_b[pixel[2]*G64+term[2]/P+g];
        end
        for(int k=0;k<K_PAR;k++)begin
            tail_word[k]=0;
            if(stage[2]==5)begin
                n=neighbor_index(pixel[2],term[2]+k);
                if(state[2]==TERM && k<9 && term[2]+k<9 && n>=0)
                    tail_word[k]=stage4_mem[(active_bank[2]*125+n)*G64+group[2]];
            end else if(stage[2]==7 || stage[2]==9)begin
                n=(stage[2]==9)?term[2]+k:neighbor_index(pixel[2],term[2]+k);
                if(state[2]==TERM && k<9 && n>=0 && n<125 &&
                   ((stage[2]==7 && term[2]+k<9) ||
                    (stage[2]==9 && k<POOL_PAR && term[2]+k<125)))
                    tail_word[k]=fmap_a[n*G64+group[2]];
            end
        end
    end
    logic signed [31:0] term_sum [0:3*P-1];
    always @(*) begin
        for(int e=0;e<3;e++)begin
            write_group[e]='0;
            for(int lane=0;lane<P;lane++)
                if(group[e]*P+lane<64)
                    write_group[e][lane*8+:8]=
                        requant(accum[e*P+lane],shift_for(stage[e]));
        end
    end
    // One explicit write port per feature memory. Each engine owns its maps.
    always_ff @(posedge clk) begin
        if(!reset)begin
            if(state[0]==WRITE && stage[0]==0)
                stage0_mem[(active_bank[0]*125+pixel[0])*G64+group[0]]<=write_group[0];
            if(state[1]==WRITE)begin
                case(stage[1])
                  1,3:mid_b[pixel[1]*G64+group[1]]<=write_group[1];
                  2:mid_a[pixel[1]*G64+group[1]]<=write_group[1];
                  4:stage4_mem[(active_bank[1]*125+pixel[1])*G64+group[1]]<=write_group[1];
                  default:;
                endcase
            end
            if(state[2]==WRITE)begin
                case(stage[2])
                  5,7:fmap_b[pixel[2]*G64+group[2]]<=write_group[2];
                  6,8:fmap_a[pixel[2]*G64+group[2]]<=write_group[2];
                  default:;
                endcase
            end
        end
    end
    always @(*) begin
        logic signed [7:0] op;
        op=0;
        for(int e=0;e<3;e++)begin
            for(int lane=0;lane<P;lane++)begin
                term_sum[e*P+lane]=0;
                if(state[e]==TERM && group[e]*P+lane<((stage[e]==10)?12:64))
                    for(int k=0;k<K_PAR;k++)
                        if(k<((stage[e]==9)?POOL_PAR:K_PAR) &&
                           term[e]+k<terms(stage[e]))begin
                            op=0;
                            case(e)
                              0:op=input_term[k];
                              1:op=(stage[e]==1 || stage[e]==3)?
                                   mid_word[k][lane*8+:8]:
                                   mid_point_word[(term[e]+k)/P-term[e]/P][((term[e]+k)%P)*8+:8];
                              2:begin
                                  if(stage[e]==5 || stage[e]==7 || stage[e]==9)
                                      op=tail_word[k][lane*8+:8];
                                  else if(stage[e]==10)op=gap[term[e]+k];
                                  else op=tail_point_word[(term[e]+k)/P-term[e]/P][((term[e]+k)%P)*8+:8];
                              end
                            endcase
                            if(stage[e]==9)
                                term_sum[e*P+lane]=term_sum[e*P+lane]+$signed(op);
                            else
                                term_sum[e*P+lane]=term_sum[e*P+lane]+$signed(op) *
                                    $signed(engine_weight(e,stage[e],group[e]*P+lane,term[e]+k));
                        end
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
            for(int e=0;e<3;e++)begin
                state[e]<=IDLE;stage[e]<=first_stage(e);pixel[e]<=0;term[e]<=0;group[e]<=0;
                for(int lane=0;lane<P;lane++)accum[e*P+lane]<=0;
            end
            done_q<=0;
            for(int c=0;c<12;c++)logits[c]<=0;
        end else begin
            done_q<=0;
            for(int e=0;e<3;e++)begin
                case(state[e])
                  IDLE:if(pending_for(e,cursor[e]))begin
                      state[e]<=INIT;stage[e]<=first_stage(e);pixel[e]<=0;group[e]<=0;
                  end
                  INIT:begin
                      term[e]<=0;
                      for(int lane=0;lane<P;lane++)
                          accum[e*P+lane]<=((group[e]*P+lane<((stage[e]==10)?12:64))?
                                           bias_at(stage[e],group[e]*P+lane):0);
                      state[e]<=TERM;
                  end
                  TERM:begin
                      for(int lane=0;lane<P;lane++)
                          if(group[e]*P+lane<((stage[e]==10)?12:64))
                              accum[e*P+lane]<=accum[e*P+lane]+term_sum[e*P+lane];
                      if(term[e]+((stage[e]==9)?POOL_PAR:K_PAR)>=terms(stage[e]))state[e]<=WRITE;
                      else term[e]<=term[e]+((stage[e]==9)?POOL_PAR:K_PAR);
                  end
                  WRITE:begin
                      if(stage[e]==9)begin
                          for(int lane=0;lane<P;lane++)if(group[e]*P+lane<64)
                              gap[group[e]*P+lane]<=pool_average(accum[e*P+lane]);
                      end else if(stage[e]==10)begin
                          for(int lane=0;lane<P;lane++)if(group[e]*P+lane<12)
                              logits[group[e]*P+lane]<=accum[e*P+lane];
                      end
                      if(group[e]+1<groups(stage[e]))begin group[e]<=group[e]+1'b1;state[e]<=INIT;end
                      else if(pixel[e]+1<pixels(stage[e]))begin group[e]<=0;pixel[e]<=pixel[e]+1'b1;state[e]<=INIT;end
                      else if(stage[e]<last_stage(e))begin stage[e]<=stage[e]+1'b1;pixel[e]<=0;group[e]<=0;state[e]<=INIT;end
                      else if(e==2)begin state[e]<=HOLD;done_q<=1;end
                      else state[e]<=IDLE;
                  end
                  HOLD:if(e==2 && (!OUTPUT_BACKPRESSURE || result_ready))state[e]<=IDLE;
                  default:state[e]<=IDLE;
                endcase
            end
        end
    end
    for(genvar e=0;e<3;e++)begin : g_stage_done
        assign stage_done[e]=(state[e]==WRITE && group[e]+1>=groups(stage[e]) &&
                              pixel[e]+1>=pixels(stage[e]) && stage[e]==last_stage(e));
    end
endmodule
