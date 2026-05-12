`timescale 1ns / 1ps
//==============================================================================
// post_conv_1x1_dual.sv — Residual + Skip 1×1 conv'larını paralel hesaplar
//
// İki ayrı 1×1 conv (residual ve skip) aynı input'tan (gated çıkışı) hesaplanır.
// 32 paralel DSP: 16 residual output + 16 skip output paralel MAC.
//
//   res_y[o]  = bias_res[o]  + Σ W_res[o, c_in]  · x_in[c_in]
//   skip_y[o] = bias_skip[o] + Σ W_skip[o, c_in] · x_in[c_in]
//
// Mimari: C1 ile aynı timing, sadece daha kısa (no tap, no past).
//   - 16 in_ch × 1 tap = 16 cycle MAC
//   - + 4 cycle control (PREP, BIAS_WAIT, BIAS, QUANT)
//   - Latency: ~21 cycle
//
// Adres planı:
//   sel_cnt=0..15  : weight için in_ch
//   sel_cnt=16     : bias
//==============================================================================
module post_conv_1x1_dual #(
    parameter int IN_CH      = 16,
    parameter int OUT_CH     = 16,           // residual ve skip için aynı
    parameter int W          = 24,
    parameter int ACC_W      = 48,
    parameter int NUM_LAYER  = 8
)(
    input  logic                       clk,
    input  logic                       rst_n,

    // Control
    input  logic                       start,
    input  logic [$clog2(NUM_LAYER)-1:0] layer,

    // Direkt input (gated output)
    input  logic signed [W-1:0]        x_in [0:IN_CH-1],

    // Residual weight ROM
    output logic [$clog2(NUM_LAYER)-1:0] res_wrom_layer,
    output logic [$clog2(IN_CH+1)-1:0]   res_wrom_addr,    // 0..16 (16 = bias)
    input  logic signed [W-1:0]          res_wrom_data [0:OUT_CH-1],

    // Skip weight ROM
    output logic [$clog2(NUM_LAYER)-1:0] skip_wrom_layer,
    output logic [$clog2(IN_CH+1)-1:0]   skip_wrom_addr,
    input  logic signed [W-1:0]          skip_wrom_data [0:OUT_CH-1],

    // Output
    output logic                       done,
    output logic signed [W-1:0]        residual_out [0:OUT_CH-1],
    output logic signed [W-1:0]        skip_out [0:OUT_CH-1]
);
    // ===================================================
    // FSM
    // ===================================================
    typedef enum logic [2:0] {
        S_IDLE, S_PREP, S_MAC, S_BIAS_WAIT, S_BIAS, S_QUANT, S_DONE
    } state_t;

    state_t state, next_state;
    localparam int MAC_CYCLES = IN_CH;  // 16 (tap=1)

    // sel_cnt: bu cycle wrom_addr ne kadar (0..16)
    // mac_cnt: kaç MAC tamamlandı
    logic [$clog2(IN_CH+1)-1:0]       sel_cnt;
    logic [$clog2(MAC_CYCLES+1)-1:0]  mac_cnt;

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

    // Counter logic (C1'deki ile aynı)
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            mac_cnt <= '0;
            sel_cnt <= '0;
        end else if (state == S_IDLE && start) begin
            mac_cnt <= '0;
            sel_cnt <= '0;       // S_PREP'te ROM'a addr=0 verilir
        end else if (state == S_PREP) begin
            mac_cnt <= '0;
            sel_cnt <= 'd1;
        end else if (state == S_MAC) begin
            mac_cnt <= mac_cnt + 1'b1;
            if (sel_cnt < MAC_CYCLES) sel_cnt <= sel_cnt + 1'b1;
        end
    end

    // ROM adresleri (residual ve skip aynı sırayla okunur)
    assign res_wrom_addr   = sel_cnt;
    assign res_wrom_layer  = layer;
    assign skip_wrom_addr  = sel_cnt;
    assign skip_wrom_layer = layer;

    // ===================================================
    // x_sel decode + register (C1 ile aynı pattern)
    // ===================================================
    logic [$clog2(IN_CH)-1:0] sel_in_ch;
    assign sel_in_ch = sel_cnt[$clog2(IN_CH)-1:0];   // sel_cnt 0..15 weight, 16 = bias

    logic signed [W-1:0] x_now;
    always_comb begin
        x_now = x_in[sel_in_ch];
    end

    // x_q register: 1 cycle delay (ROM data ile senkron)
    logic signed [W-1:0] x_q;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) x_q <= '0;
        else        x_q <= x_now;
    end

    logic mac_active;
    logic bias_active;
    assign mac_active  = (state == S_MAC);
    assign bias_active = (state == S_BIAS);

    // ===================================================
    // 32 paralel akümülatör (16 residual + 16 skip)
    // ===================================================
    logic signed [ACC_W-1:0] acc_res  [0:OUT_CH-1];
    logic signed [ACC_W-1:0] acc_skip [0:OUT_CH-1];

    genvar o;
    generate
        for (o = 0; o < OUT_CH; o++) begin : g_mac
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    acc_res[o]  <= '0;
                    acc_skip[o] <= '0;
                end else if (state == S_IDLE && start) begin
                    acc_res[o]  <= '0;
                    acc_skip[o] <= '0;
                end else if (mac_active) begin
                    acc_res[o]  <= acc_res[o]  + ($signed(x_q) * $signed(res_wrom_data[o]));
                    acc_skip[o] <= acc_skip[o] + ($signed(x_q) * $signed(skip_wrom_data[o]));
                end else if (bias_active) begin
                    // Bias Q1.23 → Q2.46
                    acc_res[o]  <= acc_res[o]  + ($signed({{(ACC_W){res_wrom_data[o][W-1]}},  res_wrom_data[o]})  <<< 23);
                    acc_skip[o] <= acc_skip[o] + ($signed({{(ACC_W){skip_wrom_data[o][W-1]}}, skip_wrom_data[o]}) <<< 23);
                end
            end
        end
    endgenerate

    // ===================================================
    // Saturating quantization Q2.46 → Q1.23
    // ===================================================
    logic signed [W-1:0] res_quant  [0:OUT_CH-1];
    logic signed [W-1:0] skip_quant [0:OUT_CH-1];

    generate
        for (o = 0; o < OUT_CH; o++) begin : g_q
            always_comb begin
                logic signed [ACC_W-1:0] a_r, a_s;
                a_r = acc_res[o];
                a_s = acc_skip[o];
                // Residual
                if (a_r[ACC_W-1] != a_r[ACC_W-2])
                    res_quant[o] = a_r[ACC_W-1] ? 24'h800000 : 24'h7FFFFF;
                else
                    res_quant[o] = a_r[46:23];
                // Skip
                if (a_s[ACC_W-1] != a_s[ACC_W-2])
                    skip_quant[o] = a_s[ACC_W-1] ? 24'h800000 : 24'h7FFFFF;
                else
                    skip_quant[o] = a_s[46:23];
            end
        end
    endgenerate

    // Output register
    logic done_q;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            done_q <= 1'b0;
            for (int i = 0; i < OUT_CH; i++) begin
                residual_out[i] <= '0;
                skip_out[i]     <= '0;
            end
        end else begin
            done_q <= (state == S_DONE);
            if (state == S_QUANT) begin
                for (int i = 0; i < OUT_CH; i++) begin
                    residual_out[i] <= res_quant[i];
                    skip_out[i]     <= skip_quant[i];
                end
            end
        end
    end

    assign done = done_q;

endmodule
