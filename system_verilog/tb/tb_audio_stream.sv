`timescale 1ns/1ps
module tb_audio_stream #(
    parameter int P=16, K_PAR=16, IMAGE_SLOTS=3, IMAGES=2, STALL=0, RESET_MID=0,
    parameter int S0=0,S1=0,S2=0,S3=0,S4=0,S5=0,S6=0,S7=0,S8=0,
    parameter ROM_DIR="system_verilog/mem/audio/dscnn_s_vectors"
);
    localparam int ING=(490+P-1)/P,IAW=(ING>1)?$clog2(ING):1;
    localparam int OG=(12+P-1)/P,OAW=(OG>1)?$clog2(OG):1;
    localparam int FG=(64+P-1)/P, FR=125*FG;
    logic clk=0,reset=1,start=0,in_group_we=0,result_ready=0;
    logic [IAW-1:0] in_group_addr=0;
    logic [OAW-1:0] out_group_addr=0;
    logic [P-1:0] in_group_mask='1,out_group_mask;
    logic signed [P-1:0][7:0] in_group_data=0;
    logic signed [P-1:0][31:0] out_group_data;
    logic [3:0] pred_class;
    logic busy,done,input_ready,result_valid;
    logic [31:0] result_id;
    logic [P*8-1:0] inputs [0:IMAGES*ING-1];
    logic [P*32-1:0] expected [0:IMAGES*OG-1];
    logic [P*8-1:0] expected_feature [0:IMAGES*FR-1];
    logic [P*8-1:0] expected_gap [0:IMAGES*FG-1];
    integer ticks=0,last_done=0,received=0,overlap_cycles=0;
    integer accepted_tick [0:IMAGES-1];
    // Focused demo trace: omit large feature and weight memories.
    initial begin : demo_wave
        reg [1023:0] wave_file;
        if ($value$plusargs("wave=%s", wave_file)) begin
            $dumpfile(wave_file);
            $dumpvars(0, clk, reset, start, input_ready, busy,
                      result_valid, result_ready, result_id, pred_class,
                      out_group_addr, out_group_data, out_group_mask,
                      ticks, received, overlap_cycles,
                      dut.stage_done, dut.stage[0], dut.stage[1], dut.stage[2]);
        end
    end
    always #5 clk=~clk;
    audioCNN #(.P(P),.K_PAR(K_PAR),.IMAGE_SLOTS(IMAGE_SLOTS),.OUTPUT_BACKPRESSURE(1),
        .S0(S0),.S1(S1),.S2(S2),.S3(S3),.S4(S4),.S5(S5),.S6(S6),.S7(S7),.S8(S8),
        .W0_FILE({ROM_DIR,"/audio_w0.hex"}),.B0_FILE({ROM_DIR,"/audio_b0.hex"}),
        .W1_FILE({ROM_DIR,"/audio_w1.hex"}),.B1_FILE({ROM_DIR,"/audio_b1.hex"}),
        .W2_FILE({ROM_DIR,"/audio_w2.hex"}),.B2_FILE({ROM_DIR,"/audio_b2.hex"}),
        .W3_FILE({ROM_DIR,"/audio_w3.hex"}),.B3_FILE({ROM_DIR,"/audio_b3.hex"}),
        .W4_FILE({ROM_DIR,"/audio_w4.hex"}),.B4_FILE({ROM_DIR,"/audio_b4.hex"}),
        .W5_FILE({ROM_DIR,"/audio_w5.hex"}),.B5_FILE({ROM_DIR,"/audio_b5.hex"}),
        .W6_FILE({ROM_DIR,"/audio_w6.hex"}),.B6_FILE({ROM_DIR,"/audio_b6.hex"}),
        .W7_FILE({ROM_DIR,"/audio_w7.hex"}),.B7_FILE({ROM_DIR,"/audio_b7.hex"}),
        .W8_FILE({ROM_DIR,"/audio_w8.hex"}),.B8_FILE({ROM_DIR,"/audio_b8.hex"}),
        .WF_FILE({ROM_DIR,"/audio_wf.hex"}),.BF_FILE({ROM_DIR,"/audio_bf.hex"})) dut(.*);
    always @(posedge clk) if(reset)ticks<=0;
        else begin
            ticks<=ticks+1;
            if(ticks>(IMAGES+2)*4000000)$fatal(1,"audio stream timeout");
        end
    always @(posedge clk) if(reset)overlap_cycles<=0;
        else if((dut.state[0]==2 && dut.state[1]==2) ||
                (dut.state[1]==2 && dut.state[2]==2))
            overlap_cycles<=overlap_cycles+1;
    task automatic send_sample(input integer id);
        while(!input_ready)@(negedge clk);
        for(integer i=0;i<ING;i++)begin
            @(negedge clk);
            in_group_we=1;in_group_addr=IAW'(i);in_group_data=inputs[id*ING+i];
            if(STALL && i%11==0)begin
                @(negedge clk);in_group_we=0;repeat(2)@(negedge clk);
            end
        end
        @(negedge clk);in_group_we=0;start=1;
        @(negedge clk);start=0;accepted_tick[id]=ticks;
    endtask
    task automatic receive_sample(input integer id);
        integer completed,best;
        logic signed [31:0] best_value;
        logic [3:0] held_class;
        while(!result_valid)@(negedge clk);
        completed=ticks;
        if(result_id!==id)$fatal(1,"result ID %0d expected %0d",result_id,id);
        held_class=pred_class;
        if(STALL)repeat(200)begin
            @(negedge clk);
            if(!result_valid || pred_class!==held_class || result_id!==id)
                $fatal(1,"stalled output changed");
        end
        for(integer pix=0;pix<125;pix++)
            for(integer ch=0;ch<64;ch++)begin
                if(dut.fmap_a[pix*FG+ch/P][(ch%P)*8+:8]!==expected_feature[id*FR+pix*FG+ch/P][(ch%P)*8+:8])
                    $fatal(1,"final feature mismatch sample=%0d pixel=%0d channel=%0d",id,pix,ch);
            end
        for(integer ch=0;ch<64;ch++)
            if(dut.gap[ch]!==expected_gap[id*FG+ch/P][(ch%P)*8+:8])
                $fatal(1,"GAP mismatch sample=%0d channel=%0d",id,ch);
        best=-1;best_value=0;
        for(integer g=0;g<OG;g++)begin
            out_group_addr=OAW'(g);#1;
            for(integer lane=0;lane<P;lane++)if(g*P+lane<12)begin
                if(!out_group_mask[lane] || out_group_data[lane]!==expected[id*OG+g][lane*32+:32])
                    $fatal(1,"logit mismatch sample=%0d class=%0d got=%0d expected=%0d",id,g*P+lane,
                           $signed(out_group_data[lane]),$signed(expected[id*OG+g][lane*32+:32]));
                $display("LOGIT sample=%0d class=%0d value=%0d",id,g*P+lane,$signed(out_group_data[lane]));
                if(best<0 || $signed(out_group_data[lane])>best_value)begin
                    best=g*P+lane;best_value=$signed(out_group_data[lane]);
                end
            end
        end
        if(pred_class!==best)$fatal(1,"argmax mismatch got=%0d expected=%0d",pred_class,best);
        $display("RESULT sample=%0d class=%0d latency=%0d interval=%0d",id,best,completed-accepted_tick[id],
                 id==0?0:completed-last_done);
        last_done=completed;
        @(negedge clk);result_ready=1;
        @(negedge clk);result_ready=0;received++;
    endtask
    initial begin
        $readmemh({ROM_DIR,"/audio_input.hex"},inputs);
        $readmemh({ROM_DIR,"/audio_expected.hex"},expected);
        $readmemh({ROM_DIR,"/audio_final_feature.hex"},expected_feature);
        $readmemh({ROM_DIR,"/audio_gap.hex"},expected_gap);
        repeat(4)@(negedge clk);reset=0;
        if(RESET_MID)begin
            send_sample(0);repeat(100)@(negedge clk);
            reset=1;repeat(4)@(negedge clk);reset=0;
        end
        fork
            begin for(integer id=0;id<IMAGES;id++)send_sample(id);end
            begin for(integer id=0;id<IMAGES;id++)receive_sample(id);end
        join
        repeat(4)@(negedge clk);
        if(busy || result_valid || received!=IMAGES)$fatal(1,"stream did not drain");
        if(IMAGES>1 && overlap_cycles==0)$fatal(1,"independent audio stages did not overlap");
        $display("PIPELINE overlap_cycles=%0d",overlap_cycles);
        $display("PASS audio stream samples=%0d stalls=%0d reset=%0d",IMAGES,STALL,RESET_MID);
        $finish;
    end
endmodule
