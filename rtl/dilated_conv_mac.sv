`timescale 1ns / 1ps
//==============================================================================
// dilated_conv_mac.sv — TEMIZ TIMING
//
// Anahtar fikir: weight ROM 1-cycle latency. x_sel'i hesaplayıp 1 cycle
// register'a koyarsak, weight ile aynı saatte MAC için hazır olur.
//
// Cycle-by-cycle (start cycle T):
//
//   T-1 (S_IDLE): start ↑
//   T   (S_PREP): sel_cnt = 0 → wrom_addr=0 verilir.
//                 x_sel hesaplanır: (in_ch=0, tap=0) → x_now = rb_curr[0]
//                 x_now bir register'a kapılır (x_q1).
//                 acc reset.
//   T+1 (S_MAC): wrom_data[addr=0] HAZIR (w[c0,t0]).
//                x_q1 = x_curr[0] HAZIR (önceki cycle'dan).
//                MAC: acc += x_q1 * wrom_data
//                sel_cnt = 1 → wrom_addr=1, x_sel için (0,1), x_now=rb_past[0]
//                x_q2 ← x_now register
//   T+2 (S_MAC): wrom_data = w[c0,t1]. x_q1 = x_past[0]. MAC.
//                sel_cnt = 2 → wrom_addr=2, sel (1,0). x_now=rb_curr[1]. x_q2.
//   ...
//   T+32 (S_MAC son): sel_cnt=31. MAC: w[c15,t1] * x_past[15].
//                     wrom_addr=32 (bias adresine geç).
//   T+33 (S_BIAS): wrom_data = bias[o]. acc += bias << 23. sel_cnt 33.
//   T+34 (S_QUANT): saturate + slice.
//   T+35 (S_DONE): done=1.
//
// Yani: pipe-stage var ama tek bir register (x_q1). Wrom_data 1-cycle gecikme
// burada x register ile aynı tempoyla akar.
//==============================================================================
module dilated_conv_mac #(
    parameter int IN_CH      = 16,
    parameter int OUT_CH     = 32,
    parameter int KERNEL     = 2,
    parameter int W          = 24,
    parameter int ACC_W      = 48,
    parameter int NUM_LAYER  = 8,
    parameter int DILATION_W = 8
)(
    input  logic                       clk,
    input  logic                       rst_n,
    input  logic                       start,
    input  logic [$clog2(NUM_LAYER)-1:0] layer,
    input  logic [DILATION_W-1:0]      dilation_in,

    // Ring buffer
    output logic                       rb_rd_en,
    output logic [DILATION_W-1:0]      rb_dilation,
    input  logic signed [W-1:0]        rb_curr [0:IN_CH-1],
    input  logic signed [W-1:0]        rb_past [0:IN_CH-1],

    // Weight ROM
    output logic [$clog2(NUM_LAYER)-1:0] wrom_layer,
    output logic [$clog2(IN_CH*KERNEL + 1)-1:0] wrom_addr,
    input  logic signed [W-1:0]        wrom_data [0:OUT_CH-1],

    output logic                       done,
    output logic signed [W-1:0]        z_f [0:IN_CH-1],
    output logic signed [W-1:0]        z_g [0:IN_CH-1]
);
    typedef enum logic [2:0] {
        S_IDLE, S_PREP, S_MAC, S_BIAS_WAIT, S_BIAS, S_QUANT, S_DONE
    } state_t;

    state_t state, next_state;
    localparam int MAC_CYCLES = IN_CH * KERNEL;  // 32

    // sel_cnt: bu cycle wrom_addr ne kadar (0..32)
    logic [$clog2(IN_CH*KERNEL + 1)-1:0] sel_cnt;

    // FSM
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) state <= S_IDLE;
        else        state <= next_state;
    end

    always_comb begin
        next_state = state;
        case (state)
            S_IDLE:      if (start) next_state = S_PREP;
            S_PREP:      next_state = S_MAC;
            S_MAC:       if (sel_cnt == MAC_CYCLES) next_state = S_BIAS_WAIT;
            S_BIAS_WAIT: next_state = S_BIAS;
            S_BIAS:      next_state = S_QUANT;
            S_QUANT:     next_state = S_DONE;
            S_DONE:      next_state = S_IDLE;
            default:     next_state = S_IDLE;
        endcase
    end

    // sel_cnt
    // S_PREP'te sel_cnt=0 (wrom_addr=0).
    // S_MAC'te her cycle 1 artar (1, 2, ..., 31).
    // S_BIAS_WAIT'te 32 → bias adresi.
    // mac_cnt: kaç MAC tamamlandı (0..32)
    // sel_cnt: bu cycle wrom_addr ne (0..32)
    // İlişki: sel_cnt = mac_cnt + 1 (BRAM 1-cycle latency'yi compensate eder)
    // S_MAC süresi: mac_cnt 1'den MAC_CYCLES'e ulaşana kadar = MAC_CYCLES cycle

    logic [$clog2(MAC_CYCLES+1)-1:0] mac_cnt;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            mac_cnt <= '0;
            sel_cnt <= '0;
        end else if (state == S_IDLE && start) begin
            mac_cnt <= '0;
            sel_cnt <= '0;       // S_PREP cycle'ında ROM'a addr=0 verilir
        end else if (state == S_PREP) begin
            mac_cnt <= '0;
            sel_cnt <= 'd1;      // S_MAC ilk cycle'ında addr=1
        end else if (state == S_MAC) begin
            mac_cnt <= mac_cnt + 1'b1;
            if (sel_cnt < MAC_CYCLES) sel_cnt <= sel_cnt + 1'b1;
        end
    end

    // ROM adresi
    assign wrom_addr  = sel_cnt;
    assign wrom_layer = layer;
    assign rb_rd_en   = (state != S_IDLE) || start;
    assign rb_dilation = dilation_in;

    // ===================================================
    // x_sel decode (kombinasyonel)
    // sel_cnt = in_ch * 2 + tap, sel_cnt < 32 weight, == 32 bias
    // ===================================================
    logic [$clog2(IN_CH)-1:0] sel_in_ch;
    logic                     sel_tap;
    assign sel_in_ch = sel_cnt[$clog2(IN_CH*KERNEL)-1:1];
    assign sel_tap   = sel_cnt[0];

    logic signed [W-1:0] x_now;
    always_comb begin
        x_now = sel_tap ? rb_past[sel_in_ch] : rb_curr[sel_in_ch];
    end

    // ===================================================
    // x_q: bir cycle register. Bu cycle x_now, bir sonraki cycle x_q.
    // Wrom_data da 1 cycle gecikmeli olduğundan, x_q ile wrom_data aynı saatte
    // hizalı çalışır.
    // ===================================================
    logic signed [W-1:0] x_q;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) x_q <= '0;
        else        x_q <= x_now;
    end

    // ===================================================
    // mac_valid: hangi cycle'da gerçek MAC yapılıyor?
    // S_MAC state'inde her cycle MAC yapılır (1. cycle'da bile, çünkü wrom hazır).
    // S_PREP'te henüz weight hazır değil → MAC YOK.
    // S_BIAS'ta wrom_data = bias[o] hazır → bias eklenir.
    // ===================================================
    logic mac_active;
    logic bias_active;
    assign mac_active  = (state == S_MAC);     // wrom_data hazır + x_q hazır
    assign bias_active = (state == S_BIAS);    // wrom_data = bias, x_q ignore

    // ===================================================
    // 32 paralel akümülatör
    // ===================================================
    logic signed [ACC_W-1:0] acc [0:OUT_CH-1];

    genvar o;
    generate
        for (o = 0; o < OUT_CH; o++) begin : g_mac
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    acc[o] <= '0;
                end else if (state == S_IDLE && start) begin
                    acc[o] <= '0;
                end else if (mac_active) begin
                    acc[o] <= acc[o] + ($signed(x_q) * $signed(wrom_data[o]));
                end else if (bias_active) begin
                    // Bias Q1.23 → Q2.46. Sign-extend 24→48 sonra << 23.
                    // Daha güvenli: önce sign-extend, sonra shift.
                    acc[o] <= acc[o] + ($signed({{(ACC_W){wrom_data[o][W-1]}}, wrom_data[o]}) <<< 23);
                end
            end
        end
    endgenerate

    // ===================================================
    // Saturating quantization Q2.46 → Q1.23
    // ===================================================
    logic signed [W-1:0] z_quant [0:OUT_CH-1];
    generate
        for (o = 0; o < OUT_CH; o++) begin : g_q
            always_comb begin
                logic signed [ACC_W-1:0] a;
                a = acc[o];
                if (a[ACC_W-1] != a[ACC_W-2]) begin
                    z_quant[o] = a[ACC_W-1] ? 24'h800000 : 24'h7FFFFF;
                end else begin
                    z_quant[o] = a[46:23];
                end
            end
        end
    endgenerate

    // Output register
    logic done_q;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            done_q <= 1'b0;
            for (int i = 0; i < IN_CH; i++) begin
                z_f[i] <= '0;
                z_g[i] <= '0;
            end
        end else begin
            done_q <= (state == S_DONE);
            if (state == S_QUANT) begin  // QUANT cycle'ında acc final, bir sonraki cycle done
                for (int i = 0; i < IN_CH; i++) begin
                    z_f[i] <= z_quant[i];
                    z_g[i] <= z_quant[i + IN_CH];
                end
            end
        end
    end

    assign done = done_q;

endmodule
