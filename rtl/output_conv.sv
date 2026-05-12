`timescale 1ns / 1ps
//==============================================================================
// output_conv.sv — WaveNet output stage
//
//   skip_sum (16 ch)
//     → ReLU
//     → 1×1 conv (16 → 16) + bias   [output_conv.1]
//     → ReLU
//     → 1×1 conv (16 → 1)  + bias   [output_conv.3]
//     → y_out (1 ch, ses sample'ı)
//
// İki sıralı 1×1 conv. ReLU her conv'un girişinde inline (negatif → 0).
//
// Mimari:
//   - Stage 1: 16 paralel DSP MAC (16 in × 16 out × 1 tap = 16 cycle)
//   - Stage 2: 1 DSP MAC (16 in × 1 out × 1 tap = 16 cycle)
//   - Ara hidden buffer: 16 × 24-bit register
//
// FSM:
//   IDLE → PREP1 → MAC1 → BIAS_WAIT1 → BIAS1 → QUANT1 → RELU2
//                              → PREP2 → MAC2 → BIAS_WAIT2 → BIAS2 → QUANT2 → DONE
//
// Total latency: ~42 cycle
//
// Adresleme:
//   Stage 1 ROM: output_conv_1 dosyası (16 paralel BRAM × 16 in + 1 bias = 17 derinlik)
//   Stage 2 ROM: output_conv_2 dosyası (1 BRAM × 16 in + 1 bias = 17 derinlik)
//==============================================================================
module output_conv #(
    parameter int IN_CH    = 16,
    parameter int HIDDEN   = 16,    // ara hidden boyutu
    parameter int OUT_CH   = 1,
    parameter int W        = 24,
    parameter int ACC_W    = 48
)(
    input  logic                  clk,
    input  logic                  rst_n,

    // Control
    input  logic                  start,

    // Input: skip_sum (16 kanal, ReLU'ya girer)
    input  logic signed [W-1:0]   skip_sum [0:IN_CH-1],

    // Stage 1 ROM (16 paralel) — output_conv_1
    output logic [4:0]            rom1_addr,         // 0..16
    input  logic signed [W-1:0]   rom1_data [0:HIDDEN-1],

    // Stage 2 ROM (tek kanal) — output_conv_2
    output logic [4:0]            rom2_addr,         // 0..16
    input  logic signed [W-1:0]   rom2_data,

    // Output
    output logic                  done,
    output logic signed [W-1:0]   y_out
);
    // ===================================================
    // Inline ReLU helper
    // ===================================================
    function automatic logic signed [W-1:0] relu(input logic signed [W-1:0] x);
        relu = x[W-1] ? '0 : x;  // negatif → 0
    endfunction

    // ===================================================
    // FSM
    // ===================================================
    typedef enum logic [3:0] {
        S_IDLE,
        S_PREP1, S_MAC1, S_BIAS_WAIT1, S_BIAS1, S_QUANT1,
        S_RELU2,
        S_PREP2, S_MAC2, S_BIAS_WAIT2, S_BIAS2, S_QUANT2,
        S_DONE
    } state_t;

    state_t state, next_state;

    localparam int MAC_CYCLES = IN_CH;  // 16

    logic [4:0] sel_cnt;
    logic [4:0] mac_cnt;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) state <= S_IDLE;
        else        state <= next_state;
    end

    always_comb begin
        next_state = state;
        case (state)
            S_IDLE:        if (start) next_state = S_PREP1;
            S_PREP1:       next_state = S_MAC1;
            S_MAC1:        if (sel_cnt == MAC_CYCLES) next_state = S_BIAS_WAIT1;
            S_BIAS_WAIT1:  next_state = S_BIAS1;
            S_BIAS1:       next_state = S_QUANT1;
            S_QUANT1:      next_state = S_RELU2;
            S_RELU2:       next_state = S_PREP2;
            S_PREP2:       next_state = S_MAC2;
            S_MAC2:        if (sel_cnt == MAC_CYCLES) next_state = S_BIAS_WAIT2;
            S_BIAS_WAIT2:  next_state = S_BIAS2;
            S_BIAS2:       next_state = S_QUANT2;
            S_QUANT2:      next_state = S_DONE;
            S_DONE:        next_state = S_IDLE;
            default:       next_state = S_IDLE;
        endcase
    end

    // sel_cnt: Stage 1 ve Stage 2 için ortak kullanılır (her stage'de sıfırlanır)
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            sel_cnt <= '0;
            mac_cnt <= '0;
        end else if (state == S_IDLE && start) begin
            sel_cnt <= '0;
            mac_cnt <= '0;
        end else if (state == S_PREP1 || state == S_PREP2) begin
            sel_cnt <= 'd1;
            mac_cnt <= '0;
        end else if (state == S_MAC1 || state == S_MAC2) begin
            mac_cnt <= mac_cnt + 1'b1;
            if (sel_cnt < MAC_CYCLES) sel_cnt <= sel_cnt + 1'b1;
        end else if (state == S_RELU2) begin
            sel_cnt <= '0;  // Stage 2 için reset
            mac_cnt <= '0;
        end
    end

    // ===================================================
    // Input selection: stage 1 → skip_sum (ReLU'lu),
    //                  stage 2 → hidden (ReLU'lu)
    // ===================================================
    logic [3:0] sel_in_ch;
    assign sel_in_ch = sel_cnt[3:0];   // 0..15

    // x_now: hangi stage'deyiz?
    logic signed [W-1:0] x_now;
    logic signed [W-1:0] hidden [0:HIDDEN-1];

    always_comb begin
        if (state == S_PREP1 || state == S_MAC1 || state == S_BIAS_WAIT1) begin
            // Stage 1: skip_sum'a ReLU uygula
            x_now = relu(skip_sum[sel_in_ch]);
        end else begin
            // Stage 2: hidden'a ReLU uygula
            x_now = relu(hidden[sel_in_ch]);
        end
    end

    // x_q register (ROM data ile senkron)
    logic signed [W-1:0] x_q;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) x_q <= '0;
        else        x_q <= x_now;
    end

    // ROM adresleri
    assign rom1_addr = (state == S_PREP1 || state == S_MAC1 || state == S_BIAS_WAIT1 || state == S_BIAS1)
                       ? sel_cnt : 5'd0;
    assign rom2_addr = (state == S_PREP2 || state == S_MAC2 || state == S_BIAS_WAIT2 || state == S_BIAS2)
                       ? sel_cnt : 5'd0;

    // ===================================================
    // Stage 1 akümülatörler (16 paralel)
    // ===================================================
    logic signed [ACC_W-1:0] acc1 [0:HIDDEN-1];

    logic mac1_active, bias1_active;
    assign mac1_active  = (state == S_MAC1);
    assign bias1_active = (state == S_BIAS1);

    genvar o;
    generate
        for (o = 0; o < HIDDEN; o++) begin : g_mac1
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n)
                    acc1[o] <= '0;
                else if (state == S_IDLE && start)
                    acc1[o] <= '0;
                else if (mac1_active)
                    acc1[o] <= acc1[o] + ($signed(x_q) * $signed(rom1_data[o]));
                else if (bias1_active)
                    acc1[o] <= acc1[o] + ($signed({{(ACC_W){rom1_data[o][W-1]}}, rom1_data[o]}) <<< 23);
            end
        end
    endgenerate

    // Stage 1 saturating quantization → hidden buffer
    logic signed [W-1:0] hidden_quant [0:HIDDEN-1];
    generate
        for (o = 0; o < HIDDEN; o++) begin : g_q1
            always_comb begin
                logic signed [ACC_W-1:0] a;
                a = acc1[o];
                if (a[ACC_W-1] != a[ACC_W-2])
                    hidden_quant[o] = a[ACC_W-1] ? 24'h800000 : 24'h7FFFFF;
                else
                    hidden_quant[o] = a[46:23];
            end
        end
    endgenerate

    // hidden register: Stage 1 sonunda yazılır, Stage 2'de okunur
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (int i = 0; i < HIDDEN; i++) hidden[i] <= '0;
        end else if (state == S_QUANT1) begin
            for (int i = 0; i < HIDDEN; i++) hidden[i] <= hidden_quant[i];
        end
    end

    // ===================================================
    // Stage 2: tek bir akümülatör (1 output kanalı)
    // ===================================================
    logic signed [ACC_W-1:0] acc2;

    logic mac2_active, bias2_active;
    assign mac2_active  = (state == S_MAC2);
    assign bias2_active = (state == S_BIAS2);

    // Stage 2 için acc reset noktası: S_RELU2 (Stage 1'den çıkışta)
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            acc2 <= '0;
        else if (state == S_RELU2)
            acc2 <= '0;
        else if (mac2_active)
            acc2 <= acc2 + ($signed(x_q) * $signed(rom2_data));
        else if (bias2_active)
            acc2 <= acc2 + ($signed({{(ACC_W){rom2_data[W-1]}}, rom2_data}) <<< 23);
    end

    // Stage 2 quantization
    logic signed [W-1:0] y_quant;
    always_comb begin
        logic signed [ACC_W-1:0] a;
        a = acc2;
        if (a[ACC_W-1] != a[ACC_W-2])
            y_quant = a[ACC_W-1] ? 24'h800000 : 24'h7FFFFF;
        else
            y_quant = a[46:23];
    end

    // Output register
    logic done_q;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            done_q <= 1'b0;
            y_out  <= '0;
        end else begin
            done_q <= (state == S_DONE);
            if (state == S_QUANT2) y_out <= y_quant;
        end
    end
    assign done = done_q;

endmodule
