`timescale 1ns / 1ps
//==============================================================================
// wavenet_layer.sv — Tek bir WaveNetBlock'un top integration'ı
//
// Veri akışı:
//   x_in (16ch) ──► [dilated MAC] ──► z_f (16), z_g (16)
//                       ▲                  │
//             ring buf rd_curr/rd_past     ▼
//                       ▲          [pipelined gated]
//                  (önceden yazıldı)    × 16 kanal back-to-back
//                                            │
//                                            ▼ gated (16)
//                                     [post conv 1×1 dual]
//                                            │
//                                       residual + skip
//                                            │
//                              residual_post + x_in saturate
//                                            │
//                                            ▼
//                                    residual_out (sonraki katmana)
//                                    skip_out     (skip_sum'a)
//
// ÖNEMLİ:
//   - Ring buffer yazma SORUMLULUĞU üst seviyede (top FSM):
//     Bu modül "x_in zaten ring buffer'da" varsayar.
//   - Dilated conv ring buffer'dan zaten okuyor.
//   - x_in input port'u sadece residual eklemek için kullanılır.
//
// FSM:
//   IDLE → START_DILATED → WAIT_DILATED →
//        GATED_PUMP (16 cycle giriş) → GATED_DRAIN (6 cycle pipeline boşalt) →
//        START_POST → WAIT_POST →
//        RESIDUAL_ADD (kombinasyonel saturate ekleme) →
//        DONE
//==============================================================================
module wavenet_layer #(
    parameter int CHANNELS   = 16,
    parameter int W          = 24,
    parameter int ACC_W      = 48,
    parameter int NUM_LAYER  = 8,
    parameter int DILATION_W = 8
)(
    input  logic                       clk,
    input  logic                       rst_n,

    // Control
    input  logic                       start,
    input  logic [$clog2(NUM_LAYER)-1:0] layer,
    input  logic [DILATION_W-1:0]      dilation,

    // x_in: bu katmanın input'u (residual'a eklenir)
    input  logic signed [W-1:0]        x_in [0:CHANNELS-1],

    // Ring buffer'a write (ring buffer dış modül - üst seviyede)
    // Bu modül sadece read sinyallerini kullanır
    input  logic signed [W-1:0]        rb_curr [0:CHANNELS-1],
    input  logic signed [W-1:0]        rb_past [0:CHANNELS-1],
    output logic                       rb_rd_en,
    output logic [DILATION_W-1:0]      rb_dilation_out,

    // Dilated weight ROM
    output logic [$clog2(NUM_LAYER)-1:0] dil_wrom_layer,
    output logic [5:0]                 dil_wrom_addr,
    input  logic signed [W-1:0]        dil_wrom_data [0:31],

    // Residual weight ROM
    output logic [$clog2(NUM_LAYER)-1:0] res_wrom_layer,
    output logic [4:0]                 res_wrom_addr,
    input  logic signed [W-1:0]        res_wrom_data [0:CHANNELS-1],

    // Skip weight ROM
    output logic [$clog2(NUM_LAYER)-1:0] skip_wrom_layer,
    output logic [4:0]                 skip_wrom_addr,
    input  logic signed [W-1:0]        skip_wrom_data [0:CHANNELS-1],

    // Outputs
    output logic                       done,
    output logic signed [W-1:0]        residual_out [0:CHANNELS-1],
    output logic signed [W-1:0]        skip_out [0:CHANNELS-1]
);
    // ===================================================
    // FSM
    // ===================================================
    typedef enum logic [3:0] {
        S_IDLE,
        S_START_DIL,    // dilated MAC'i başlat
        S_WAIT_DIL,     // dilated MAC bitmesini bekle
        S_GATED_PUMP,   // gated'e 16 kanal sırayla pompala
        S_GATED_DRAIN,  // pipeline'ı boşalt (6 cycle latency)
        S_START_POST,   // post conv'u başlat
        S_WAIT_POST,    // post conv bitmesini bekle
        S_RESIDUAL_ADD, // residual + x_in saturate
        S_DONE
    } state_t;

    state_t state, next_state;

    // Counters
    logic [4:0] gated_pump_cnt;   // 0..15: hangi kanal pompalanıyor
    logic [4:0] gated_drain_cnt;  // 0..5: drain countdown
    logic [4:0] gated_out_cnt;    // 0..15: kaç gated çıkışı geldi

    // İç buffer'lar
    logic signed [W-1:0] z_f_buf [0:CHANNELS-1];
    logic signed [W-1:0] z_g_buf [0:CHANNELS-1];
    logic signed [W-1:0] gated_buf [0:CHANNELS-1];
    logic signed [W-1:0] post_res_buf [0:CHANNELS-1];
    logic signed [W-1:0] post_skip_buf [0:CHANNELS-1];

    // Submodule sinyalleri
    logic dil_start, dil_done;
    logic signed [W-1:0] dil_z_f [0:CHANNELS-1];
    logic signed [W-1:0] dil_z_g [0:CHANNELS-1];

    logic gated_in_valid, gated_out_valid;
    logic signed [W-1:0] gated_in_zf, gated_in_zg;
    logic signed [W-1:0] gated_out;

    logic post_start, post_done;
    logic signed [W-1:0] post_residual_out [0:CHANNELS-1];
    logic signed [W-1:0] post_skip_out [0:CHANNELS-1];

    // ===================================================
    // FSM transitions
    // ===================================================
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) state <= S_IDLE;
        else        state <= next_state;
    end

    always_comb begin
        next_state = state;
        case (state)
            S_IDLE:        if (start)    next_state = S_START_DIL;
            S_START_DIL:   next_state = S_WAIT_DIL;
            S_WAIT_DIL:    if (dil_done) next_state = S_GATED_PUMP;
            S_GATED_PUMP:  if (gated_pump_cnt == 5'd15) next_state = S_GATED_DRAIN;
            S_GATED_DRAIN: if (gated_out_cnt == 5'd16) next_state = S_START_POST;
            S_START_POST:  next_state = S_WAIT_POST;
            S_WAIT_POST:   if (post_done) next_state = S_RESIDUAL_ADD;
            S_RESIDUAL_ADD: next_state = S_DONE;
            S_DONE:        next_state = S_IDLE;
            default:       next_state = S_IDLE;
        endcase
    end

    // ===================================================
    // Sub-module control signals
    // ===================================================
    assign dil_start = (state == S_START_DIL);
    assign post_start = (state == S_START_POST);

    // ===================================================
    // Dilated conv submodule
    // ===================================================
    dilated_conv_mac #(
        .IN_CH(16), .OUT_CH(32), .KERNEL(2),
        .W(W), .ACC_W(ACC_W),
        .NUM_LAYER(NUM_LAYER), .DILATION_W(DILATION_W)
    ) u_dilated (
        .clk(clk), .rst_n(rst_n),
        .start(dil_start),
        .layer(layer),
        .dilation_in(dilation),
        .rb_rd_en(rb_rd_en),
        .rb_dilation(rb_dilation_out),
        .rb_curr(rb_curr),
        .rb_past(rb_past),
        .wrom_layer(dil_wrom_layer),
        .wrom_addr(dil_wrom_addr),
        .wrom_data(dil_wrom_data),
        .done(dil_done),
        .z_f(dil_z_f),
        .z_g(dil_z_g)
    );

    // z_f, z_g'yi yakala (dilated done olduğunda)
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (int i = 0; i < CHANNELS; i++) begin
                z_f_buf[i] <= '0;
                z_g_buf[i] <= '0;
            end
        end else if (dil_done) begin
            for (int i = 0; i < CHANNELS; i++) begin
                z_f_buf[i] <= dil_z_f[i];
                z_g_buf[i] <= dil_z_g[i];
            end
        end
    end

    // ===================================================
    // Pipelined Gated submodule (16 kanal back-to-back)
    // ===================================================
    // pump_cnt: 0..15, her cycle bir kanal gönderilir
    // gated 6-cycle latency, çıkışlar 6 cycle gecikmeli gelir
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            gated_pump_cnt  <= '0;
            gated_drain_cnt <= '0;
            gated_out_cnt   <= '0;
        end else if (state == S_WAIT_DIL && dil_done) begin
            gated_pump_cnt  <= '0;
            gated_drain_cnt <= '0;
            gated_out_cnt   <= '0;
        end else if (state == S_GATED_PUMP) begin
            gated_pump_cnt <= gated_pump_cnt + 1'b1;
            if (gated_out_valid) gated_out_cnt <= gated_out_cnt + 1'b1;
        end else if (state == S_GATED_DRAIN) begin
            if (gated_out_valid) gated_out_cnt <= gated_out_cnt + 1'b1;
        end
    end

    assign gated_in_valid = (state == S_GATED_PUMP);
    // pump cycle'da hangi kanal pompalanıyor?
    always_comb begin
        if (state == S_GATED_PUMP) begin
            gated_in_zf = z_f_buf[gated_pump_cnt[3:0]];
            gated_in_zg = z_g_buf[gated_pump_cnt[3:0]];
        end else begin
            gated_in_zf = '0;
            gated_in_zg = '0;
        end
    end

    WaveNet_Gated_Pipelined u_gated (
        .clk(clk), .rst_n(rst_n),
        .in_valid(gated_in_valid),
        .z_f(gated_in_zf),
        .z_g(gated_in_zg),
        .out_valid(gated_out_valid),
        .y_out(gated_out)
    );

    // gated_out'u gated_buf'a sırayla yaz
    // out_cnt = kaç çıkış geldi, gated_out o anki yeni çıkış
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (int i = 0; i < CHANNELS; i++) gated_buf[i] <= '0;
        end else if (gated_out_valid && gated_out_cnt < 5'd16) begin
            gated_buf[gated_out_cnt[3:0]] <= gated_out;
        end
    end

    // ===================================================
    // Post Conv 1×1 Dual submodule
    // ===================================================
    post_conv_1x1_dual #(
        .IN_CH(CHANNELS), .OUT_CH(CHANNELS),
        .W(W), .ACC_W(ACC_W), .NUM_LAYER(NUM_LAYER)
    ) u_post (
        .clk(clk), .rst_n(rst_n),
        .start(post_start),
        .layer(layer),
        .x_in(gated_buf),
        .res_wrom_layer(res_wrom_layer),
        .res_wrom_addr(res_wrom_addr),
        .res_wrom_data(res_wrom_data),
        .skip_wrom_layer(skip_wrom_layer),
        .skip_wrom_addr(skip_wrom_addr),
        .skip_wrom_data(skip_wrom_data),
        .done(post_done),
        .residual_out(post_residual_out),
        .skip_out(post_skip_out)
    );

    // post sonuçlarını buffer'la
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (int i = 0; i < CHANNELS; i++) begin
                post_res_buf[i]  <= '0;
                post_skip_buf[i] <= '0;
            end
        end else if (post_done) begin
            for (int i = 0; i < CHANNELS; i++) begin
                post_res_buf[i]  <= post_residual_out[i];
                post_skip_buf[i] <= post_skip_out[i];
            end
        end
    end

    // ===================================================
    // Residual add: residual_out = saturate(post_res + x_in)
    // Q1.23 saturating addition
    // ===================================================
    function automatic logic signed [W-1:0] sat_add(
        input logic signed [W-1:0] a,
        input logic signed [W-1:0] b
    );
        logic signed [W:0] sum;  // 1 extra bit
        sum = $signed({a[W-1], a}) + $signed({b[W-1], b});
        if (sum[W] != sum[W-1]) begin
            sat_add = sum[W] ? 24'h800000 : 24'h7FFFFF;
        end else begin
            sat_add = sum[W-1:0];
        end
    endfunction

    // ===================================================
    // Output register
    // ===================================================
    logic done_q;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            done_q <= 1'b0;
            for (int i = 0; i < CHANNELS; i++) begin
                residual_out[i] <= '0;
                skip_out[i]     <= '0;
            end
        end else begin
            done_q <= (state == S_DONE);
            if (state == S_RESIDUAL_ADD) begin
                for (int i = 0; i < CHANNELS; i++) begin
                    residual_out[i] <= sat_add(post_res_buf[i], x_in[i]);
                    skip_out[i]     <= post_skip_buf[i];
                end
            end
        end
    end

    assign done = done_q;

endmodule
