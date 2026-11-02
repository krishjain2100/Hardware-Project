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
    logic [3:0] stage [0:2];
    logic [6:0] pixel [0:2],term [0:2],group [0:2];
    logic [P*K_PAR-1:0][7:0] layer_weights [0:10];
    logic signed [P-1:0][31:0] layer_bias [0:10];
    audio_cnn_layer #(.P(P),.K_PAR(K_PAR),.TERMS(40),.W_FILE(W0_FILE),.B_FILE(B0_FILE)) conv0
        (.group_index(group[0]),.term_index(term[0]),.weight_terms(layer_weights[0]),.bias_group(layer_bias[0]));
    audio_cnn_layer #(.P(P),.K_PAR(K_PAR),.TERMS(9),.W_FILE(W1_FILE),.B_FILE(B1_FILE)) dw1
        (.group_index(group[1]),.term_index(term[1]),.weight_terms(layer_weights[1]),.bias_group(layer_bias[1]));
    audio_cnn_layer #(.P(P),.K_PAR(K_PAR),.TERMS(64),.W_FILE(W2_FILE),.B_FILE(B2_FILE)) pw1
        (.group_index(group[1]),.term_index(term[1]),.weight_terms(layer_weights[2]),.bias_group(layer_bias[2]));
    audio_cnn_layer #(.P(P),.K_PAR(K_PAR),.TERMS(9),.W_FILE(W3_FILE),.B_FILE(B3_FILE)) dw2
        (.group_index(group[1]),.term_index(term[1]),.weight_terms(layer_weights[3]),.bias_group(layer_bias[3]));
    audio_cnn_layer #(.P(P),.K_PAR(K_PAR),.TERMS(64),.W_FILE(W4_FILE),.B_FILE(B4_FILE)) pw2
        (.group_index(group[1]),.term_index(term[1]),.weight_terms(layer_weights[4]),.bias_group(layer_bias[4]));
    audio_cnn_layer #(.P(P),.K_PAR(K_PAR),.TERMS(9),.W_FILE(W5_FILE),.B_FILE(B5_FILE)) dw3
        (.group_index(group[2]),.term_index(term[2]),.weight_terms(layer_weights[5]),.bias_group(layer_bias[5]));
    audio_cnn_layer #(.P(P),.K_PAR(K_PAR),.TERMS(64),.W_FILE(W6_FILE),.B_FILE(B6_FILE)) pw3
        (.group_index(group[2]),.term_index(term[2]),.weight_terms(layer_weights[6]),.bias_group(layer_bias[6]));
    audio_cnn_layer #(.P(P),.K_PAR(K_PAR),.TERMS(9),.W_FILE(W7_FILE),.B_FILE(B7_FILE)) dw4
        (.group_index(group[2]),.term_index(term[2]),.weight_terms(layer_weights[7]),.bias_group(layer_bias[7]));
    audio_cnn_layer #(.P(P),.K_PAR(K_PAR),.TERMS(64),.W_FILE(W8_FILE),.B_FILE(B8_FILE)) pw4
        (.group_index(group[2]),.term_index(term[2]),.weight_terms(layer_weights[8]),.bias_group(layer_bias[8]));
    audio_cnn_layer #(.P(P),.K_PAR(K_PAR),.OUT_CHANNELS(12),.TERMS(64),.W_FILE(WF_FILE),.B_FILE(BF_FILE)) classifier
        (.group_index(group[2]),.term_index(term[2]),.weight_terms(layer_weights[10]),.bias_group(layer_bias[10]));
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
    // Read packed words once per reduction term, then select bytes for lanes.
    // Engine 1 and engine 2 own distinct maps, so each map has at most nine
    // depthwise reads or eight pooling reads in any cycle.
    logic signed [7:0] input_term [0:K_PAR-1];
    logic [P*8-1:0] mid_word [0:K_PAR-1],tail_word [0:K_PAR-1];
    logic [P*8-1:0] mid_point_word [0:POINT_WORDS-1];
    logic [P*8-1:0] tail_point_word [0:POINT_WORDS-1];
    wire [K_PAR-1:0] initial_valid, middle_valid, tail_valid;
    wire [K_PAR-1:0][31:0] initial_index, middle_index, tail_index;
    audio_conv_address #(.K_PAR(K_PAR),.IN_H(49),.IN_W(10),.OUT_W(5),
        .K_H(10),.K_W(4),.STRIDE_Y(2),.STRIDE_X(2),.PAD_TOP(4),.PAD_LEFT(1)) initial_address (
        .output_pixel(pixel[0]),.base_term(term[0]),
        .valid(initial_valid),.input_index(initial_index));
    audio_conv_address #(.K_PAR(K_PAR)) middle_address (
        .output_pixel(pixel[1]),.base_term(term[1]),
        .valid(middle_valid),.input_index(middle_index));
    audio_conv_address #(.K_PAR(K_PAR)) tail_address (
        .output_pixel(pixel[2]),.base_term(term[2]),
        .valid(tail_valid),.input_index(tail_index));
    always @(*) begin
        for(int k=0;k<K_PAR;k++)begin
            input_term[k]=0;
            if(state[0]==TERM && term[0]+k<40 && initial_valid[k])
                input_term[k]=input_mem[active_bank[0]*INPUT_SIZE+initial_index[k]];
        end
    end
    always @(*) begin
        for(int g=0;g<POINT_WORDS;g++)begin
            mid_point_word[g]=0;
            if(state[1]==TERM && (stage[1]==2 || stage[1]==4) && term[1]/P+g<G64)
                mid_point_word[g]=mid_b[pixel[1]*G64+term[1]/P+g];
        end
        for(int k=0;k<K_PAR;k++)begin
            mid_word[k]=0;
            if(state[1]==TERM && k<9 && term[1]+k<9 && middle_valid[k])begin
                case(stage[1])
                  1:mid_word[k]=stage0_mem[(active_bank[1]*125+middle_index[k])*G64+group[1]];
                  3:mid_word[k]=mid_a[middle_index[k]*G64+group[1]];
                  default:;
                endcase
            end
        end
    end
    always @(*) begin
        for(int g=0;g<POINT_WORDS;g++)begin
            tail_point_word[g]=0;
            if(state[2]==TERM && (stage[2]==6 || stage[2]==8) && term[2]/P+g<G64)
                tail_point_word[g]=fmap_b[pixel[2]*G64+term[2]/P+g];
        end
        for(int k=0;k<K_PAR;k++)begin
            tail_word[k]=0;
            if(stage[2]==5)begin
                if(state[2]==TERM && k<9 && term[2]+k<9 && tail_valid[k])
                    tail_word[k]=stage4_mem[(active_bank[2]*125+tail_index[k])*G64+group[2]];
            end else if(stage[2]==7 || stage[2]==9)begin
                if(state[2]==TERM && k<9 &&
                   ((stage[2]==7 && term[2]+k<9 && tail_valid[k]) ||
                    (stage[2]==9 && k<POOL_PAR && term[2]+k<125)))
                    tail_word[k]=fmap_a[((stage[2]==9)?(term[2]+k):tail_index[k])*G64+group[2]];
            end
        end
    end
    logic [P*K_PAR-1:0][7:0] mac_operands [0:2], mac_weights [0:2];
    logic signed [P-1:0][31:0] mac_sum [0:2], selected_bias [0:2];
    logic [P-1:0][7:0] pool_avg;
    logic [K_PAR-1:0] pool_mask;
    logic signed [31:0] term_sum [0:3*P-1];
    for (genvar e=0; e<3; e++) begin : g_audio_mac
        audio_cnn_mac #(.P(P),.K_PAR(K_PAR)) u_mac (
            .operands(mac_operands[e]),.weights(mac_weights[e]),.term_sum(mac_sum[e]));
    end
    audio_global_avg_pool #(.P(P),.K_PAR(K_PAR),.POSITIONS(125)) global_pool (
        .clk,.reset,.start(state[2]==INIT && stage[2]==9),
        .term_valid(state[2]==TERM && stage[2]==9),
        .operands(mac_operands[2]),.term_mask(pool_mask),.averaged(pool_avg));
    always_comb begin
        for (int k=0; k<K_PAR; k++)
            pool_mask[k]=(k<POOL_PAR && term[2]+k<125);
        mac_weights[0]=layer_weights[0];
        selected_bias[0]=layer_bias[0];
        mac_weights[1]=layer_weights[stage[1]];
        selected_bias[1]=layer_bias[stage[1]];
        mac_weights[2]=(stage[2]==9)?'0:layer_weights[stage[2]];
        selected_bias[2]=(stage[2]==9)?'0:layer_bias[stage[2]];
        for (int e=0; e<3; e++)
            for (int lane=0; lane<P; lane++)
                term_sum[e*P+lane]=mac_sum[e][lane];
    end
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
        mac_operands[0]='0;mac_operands[1]='0;mac_operands[2]='0;
        for(int e=0;e<3;e++)
            for(int lane=0;lane<P;lane++)
                if(state[e]==TERM && group[e]*P+lane<((stage[e]==10)?12:64))
                    for(int k=0;k<K_PAR;k++)
                        if(k<((stage[e]==9)?POOL_PAR:K_PAR) &&
                           term[e]+k<terms(stage[e]))begin
                            case(e)
                              0:mac_operands[e][k*P+lane]=input_term[k];
                              1:mac_operands[e][k*P+lane]=(stage[e]==1 || stage[e]==3)?
                                   mid_word[k][lane*8+:8]:
                                   mid_point_word[(term[e]+k)/P-term[e]/P][((term[e]+k)%P)*8+:8];
                              2:begin
                                  if(stage[e]==5 || stage[e]==7 || stage[e]==9)
                                      mac_operands[e][k*P+lane]=tail_word[k][lane*8+:8];
                                  else if(stage[e]==10)mac_operands[e][k*P+lane]=gap[term[e]+k];
                                  else mac_operands[e][k*P+lane]=
                                      tail_point_word[(term[e]+k)/P-term[e]/P][((term[e]+k)%P)*8+:8];
                              end
                            endcase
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
                          accum[e*P+lane]<=selected_bias[e][lane];
                      state[e]<=TERM;
                  end
                  TERM:begin
                      if (stage[e]!=9)
                          for(int lane=0;lane<P;lane++)
                              if(group[e]*P+lane<((stage[e]==10)?12:64))
                                  accum[e*P+lane]<=accum[e*P+lane]+term_sum[e*P+lane];
                      if(term[e]+((stage[e]==9)?POOL_PAR:K_PAR)>=terms(stage[e]))state[e]<=WRITE;
                      else term[e]<=term[e]+((stage[e]==9)?POOL_PAR:K_PAR);
                  end
                  WRITE:begin
                      if(stage[e]==9)begin
                          for(int lane=0;lane<P;lane++)if(group[e]*P+lane<64)
                              gap[group[e]*P+lane]<=pool_avg[lane];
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
