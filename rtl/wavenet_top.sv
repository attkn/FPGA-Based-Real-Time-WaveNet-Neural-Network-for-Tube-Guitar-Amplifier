`timescale 1ns / 1ps
//==============================================================================
// wavenet_top.sv — Tam WaveNet ağı: input_conv → 8× layer → output_conv
//
// Tek bir audio sample'ı işler:
//   1. input_conv:  audio_in (1ch) → x_in (16ch)
//   2. for L = 0..7:
//      - ring_buffer[L].write(x_in)  (yeni x_in'i layer'ın buffer'ına yaz)
//      - wavenet_layer çağrısı (layer=L, dilation=2^L, x_in=x_in)
//      - x_in ← residual_out (sonraki katmana)
//      - skip_sum ← sat(skip_sum + skip_out)
//   3. output_conv(skip_sum) → audio_out
//
// Tek bir wavenet_layer modülü, FSM tarafından 8 kez tekrar çağrılır
// (DSP paylaşımı). Her katmanın ring buffer'ı ayrı.
//
// Per-sample latency: input_conv (~35) + 8 × layer (~88) + output_conv (~42)
//                    ≈ 781 cycle = 7.81 µs @ 100 MHz
// 44.1 kHz periyod = 22.7 µs, headroom ~3×.
//==============================================================================
module wavenet_top #(
    parameter int CHANNELS   = 16,
    parameter int NUM_LAYER  = 8,
    parameter int W          = 24,
    parameter int ACC_W      = 48,
    parameter int DILATION_W = 8
)(
    input  logic                   clk,
    input  logic                   rst_n,

    input  logic                   start,
    input  logic signed [W-1:0]    audio_in,

    output logic                   done,
    output logic signed [W-1:0]    audio_out
);
    // ===================================================
    // Üst seviye FSM
    // ===================================================
    typedef enum logic [3:0] {
        S_IDLE,
        S_INPUT_CONV,           // input_conv çalıştır
        S_LAYER_PREP,           // ring_buffer'a write, layer'a hazırlık
        S_LAYER_RUN,            // wavenet_layer çağrısı
        S_LAYER_NEXT,           // x_in ← residual_out, skip_sum ← +skip_out
        S_OUTPUT_CONV,          // output_conv çalıştır
        S_DONE
    } state_t;

    state_t state, next_state;

    logic [$clog2(NUM_LAYER+1)-1:0] layer_idx;   // 0..7
    logic [DILATION_W-1:0] dilation_current;
    assign dilation_current = (8'd1 << layer_idx);

    // ===================================================
    // Veri buffer'ları
    // ===================================================
    logic signed [W-1:0] x_curr     [0:CHANNELS-1];  // mevcut katman input'u
    logic signed [W-1:0] skip_sum   [0:CHANNELS-1];

    // ===================================================
    // input_conv submodule
    // ===================================================
    logic ic_start, ic_done;
    logic signed [W-1:0] ic_x_out [0:CHANNELS-1];
    logic [4:0]          ic_rom_addr;
    logic signed [W-1:0] ic_rom_data;

    assign ic_start = (state == S_INPUT_CONV) && (next_state == S_INPUT_CONV)
                      ? 1'b0  // sustain hayır
                      : (state == S_IDLE && start);

    input_conv #(.OUT_CH(CHANNELS), .W(W)) u_ic (
        .clk(clk), .rst_n(rst_n),
        .start(ic_start),
        .audio_in(audio_in),
        .rom_addr(ic_rom_addr),
        .rom_data(ic_rom_data),
        .done(ic_done),
        .x_out(ic_x_out)
    );

    weight_rom #(.DEPTH(32), .WIDTH(W), .INIT_FILE("input_conv.mem")) u_ic_rom (
        .clk(clk),
        .addr(ic_rom_addr),
        .data(ic_rom_data)
    );

    // ===================================================
    // 8 paralel ring buffer (her katman için)
    // ===================================================
    logic                        rb_wr_en [0:NUM_LAYER-1];
    logic signed [W-1:0]         rb_wr_data [0:NUM_LAYER-1][0:CHANNELS-1];
    logic [DILATION_W-1:0]       rb_dilation [0:NUM_LAYER-1];
    logic signed [W-1:0]         rb_curr_arr [0:NUM_LAYER-1][0:CHANNELS-1];
    logic signed [W-1:0]         rb_past_arr [0:NUM_LAYER-1][0:CHANNELS-1];

    genvar gl;
    generate
        for (gl = 0; gl < NUM_LAYER; gl++) begin : g_rb
            ring_buffer_layer #(
                .CHANNELS(CHANNELS), .DEPTH(256), .WIDTH(W), .DILATION_W(DILATION_W)
            ) u_rb (
                .clk(clk), .rst_n(rst_n),
                .wr_en(rb_wr_en[gl]),
                .wr_data(rb_wr_data[gl]),
                .dilation(rb_dilation[gl]),
                .rd_curr(rb_curr_arr[gl]),
                .rd_past(rb_past_arr[gl])
            );
        end
    endgenerate

    // Aktif katmanın ring buffer'ını seç
    logic signed [W-1:0] active_rb_curr [0:CHANNELS-1];
    logic signed [W-1:0] active_rb_past [0:CHANNELS-1];
    always_comb begin
        for (int c = 0; c < CHANNELS; c++) begin
            active_rb_curr[c] = rb_curr_arr[layer_idx[2:0]][c];
            active_rb_past[c] = rb_past_arr[layer_idx[2:0]][c];
        end
    end

    // Tüm RB dilation'larına aynı değer (sadece aktif olan zaten okunuyor)
    always_comb begin
        for (int L = 0; L < NUM_LAYER; L++)
            rb_dilation[L] = dilation_current;
    end

    // Write enable ve write data: sadece S_LAYER_PREP cycle'ında, aktif katmana
    always_comb begin
        for (int L = 0; L < NUM_LAYER; L++) begin
            rb_wr_en[L] = (state == S_LAYER_PREP) && (layer_idx == L);
            for (int c = 0; c < CHANNELS; c++)
                rb_wr_data[L][c] = x_curr[c];
        end
    end

    // ===================================================
    // Dilated weight bank (8 layer × 32 ch × 33 satır = tek bir bank)
    // ===================================================
    logic [2:0] dil_layer;
    logic [5:0] dil_addr;
    logic signed [W-1:0] dil_data [0:31];

    dilated_weight_bank #(
        .OUT_CH(32), .IN_CH(CHANNELS), .KERNEL(2),
        .NUM_LAYER(NUM_LAYER), .WIDTH(W)
    ) u_dil_rom (
        .clk(clk),
        .layer(dil_layer),
        .read_addr(dil_addr),
        .data(dil_data)
    );

    // ===================================================
    // Residual & skip weight banks (ortak)
    // ===================================================
    logic [2:0] res_layer;
    logic [4:0] res_addr;
    logic signed [W-1:0] res_data [0:CHANNELS-1];

    pointwise_weight_bank #(
        .OUT_CH(CHANNELS), .IN_CH(CHANNELS), .NUM_LAYER(NUM_LAYER), .WIDTH(W),
        .INIT_FILE_PREFIX("residual_conv_ch")
    ) u_res_rom (
        .clk(clk),
        .layer(res_layer),
        .read_addr(res_addr),
        .data(res_data)
    );

    logic [2:0] skip_layer;
    logic [4:0] skip_addr;
    logic signed [W-1:0] skip_data [0:CHANNELS-1];

    pointwise_weight_bank #(
        .OUT_CH(CHANNELS), .IN_CH(CHANNELS), .NUM_LAYER(NUM_LAYER), .WIDTH(W),
        .INIT_FILE_PREFIX("skip_conv_ch")
    ) u_skip_rom (
        .clk(clk),
        .layer(skip_layer),
        .read_addr(skip_addr),
        .data(skip_data)
    );

    // ===================================================
    // wavenet_layer submodule (tek instance, layer FSM tarafından çağrılır)
    // ===================================================
    logic wl_start, wl_done;
    logic signed [W-1:0] wl_residual_out [0:CHANNELS-1];
    logic signed [W-1:0] wl_skip_out [0:CHANNELS-1];
    logic                wl_rb_rd_en;
    logic [DILATION_W-1:0] wl_rb_dilation_out;

    assign wl_start = (state == S_LAYER_PREP) && (next_state == S_LAYER_RUN);

    wavenet_layer #(
        .CHANNELS(CHANNELS), .W(W), .ACC_W(ACC_W),
        .NUM_LAYER(NUM_LAYER), .DILATION_W(DILATION_W)
    ) u_layer (
        .clk(clk), .rst_n(rst_n),
        .start(wl_start),
        .layer(layer_idx[2:0]),
        .dilation(dilation_current),
        .x_in(x_curr),
        .rb_curr(active_rb_curr),
        .rb_past(active_rb_past),
        .rb_rd_en(wl_rb_rd_en),
        .rb_dilation_out(wl_rb_dilation_out),
        .dil_wrom_layer(dil_layer),
        .dil_wrom_addr(dil_addr),
        .dil_wrom_data(dil_data),
        .res_wrom_layer(res_layer),
        .res_wrom_addr(res_addr),
        .res_wrom_data(res_data),
        .skip_wrom_layer(skip_layer),
        .skip_wrom_addr(skip_addr),
        .skip_wrom_data(skip_data),
        .done(wl_done),
        .residual_out(wl_residual_out),
        .skip_out(wl_skip_out)
    );

    // ===================================================
    // output_conv submodule
    // ===================================================
    logic oc_start, oc_done;
    logic [4:0] oc_rom1_addr;
    logic [4:0] oc_rom2_addr;
    logic signed [W-1:0] oc_rom1_data [0:CHANNELS-1];
    logic signed [W-1:0] oc_rom2_data;
    logic signed [W-1:0] oc_y_out;

    assign oc_start = (state == S_OUTPUT_CONV) && (next_state == S_OUTPUT_CONV)
                      ? 1'b0
                      : (next_state == S_OUTPUT_CONV);

    output_conv #(.IN_CH(CHANNELS), .HIDDEN(CHANNELS), .OUT_CH(1), .W(W), .ACC_W(ACC_W))
        u_oc (
            .clk(clk), .rst_n(rst_n),
            .start(oc_start),
            .skip_sum(skip_sum),
            .rom1_addr(oc_rom1_addr),
            .rom1_data(oc_rom1_data),
            .rom2_addr(oc_rom2_addr),
            .rom2_data(oc_rom2_data),
            .done(oc_done),
            .y_out(oc_y_out)
        );

    // Stage 1 ROMs (16 paralel)
    genvar oi;
    generate
        for (oi = 0; oi < CHANNELS; oi++) begin : g_oc1
            localparam string FN1 = $sformatf("output_conv_1_ch%0d.mem", oi);
            weight_rom #(.DEPTH(17), .WIDTH(W), .INIT_FILE(FN1))
                u_rom (.clk(clk), .addr(oc_rom1_addr), .data(oc_rom1_data[oi]));
        end
    endgenerate

    // Stage 2 ROM (tek)
    weight_rom #(.DEPTH(17), .WIDTH(W), .INIT_FILE("output_conv_2_ch0.mem"))
        u_oc2_rom (.clk(clk), .addr(oc_rom2_addr), .data(oc_rom2_data));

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
            S_IDLE:        if (start) next_state = S_INPUT_CONV;
            S_INPUT_CONV:  if (ic_done) next_state = S_LAYER_PREP;
            S_LAYER_PREP:  next_state = S_LAYER_RUN;
            S_LAYER_RUN:   if (wl_done) next_state = S_LAYER_NEXT;
            S_LAYER_NEXT: begin
                if (layer_idx == NUM_LAYER - 1) next_state = S_OUTPUT_CONV;
                else                            next_state = S_LAYER_PREP;
            end
            S_OUTPUT_CONV: if (oc_done) next_state = S_DONE;
            S_DONE:        next_state = S_IDLE;
            default:       next_state = S_IDLE;
        endcase
    end

    // ===================================================
    // layer_idx counter
    // ===================================================
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            layer_idx <= '0;
        else if (state == S_IDLE && start)
            layer_idx <= '0;
        else if (state == S_LAYER_NEXT && layer_idx < NUM_LAYER - 1)
            layer_idx <= layer_idx + 1'b1;
    end

    // ===================================================
    // x_curr buffer (her katmana giriş)
    // İlk yükleme: input_conv done sonrası ic_x_out
    // Sonraki katmanlara: layer_run sonrası residual_out
    // ===================================================
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (int c = 0; c < CHANNELS; c++) x_curr[c] <= '0;
        end else if (state == S_INPUT_CONV && ic_done) begin
            for (int c = 0; c < CHANNELS; c++) x_curr[c] <= ic_x_out[c];
        end else if (state == S_LAYER_NEXT && layer_idx < NUM_LAYER - 1) begin
            for (int c = 0; c < CHANNELS; c++) x_curr[c] <= wl_residual_out[c];
        end
    end

    // ===================================================
    // skip_sum accumulator (saturating)
    // ===================================================
    function automatic logic signed [W-1:0] sat_add(
        input logic signed [W-1:0] a,
        input logic signed [W-1:0] b
    );
        logic signed [W:0] sum;
        sum = $signed({a[W-1], a}) + $signed({b[W-1], b});
        if (sum[W] != sum[W-1])
            sat_add = sum[W] ? 24'h800000 : 24'h7FFFFF;
        else
            sat_add = sum[W-1:0];
    endfunction

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (int c = 0; c < CHANNELS; c++) skip_sum[c] <= '0;
        end else if (state == S_IDLE && start) begin
            for (int c = 0; c < CHANNELS; c++) skip_sum[c] <= '0;
        end else if (state == S_LAYER_RUN && wl_done) begin
            // skip_sum'a wl_skip_out'u ekle (saturating)
            for (int c = 0; c < CHANNELS; c++)
                skip_sum[c] <= sat_add(skip_sum[c], wl_skip_out[c]);
        end
    end

    // ===================================================
    // Output register
    // ===================================================
    logic done_q;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            done_q    <= 1'b0;
            audio_out <= '0;
        end else begin
            done_q <= (state == S_DONE);
            if (state == S_OUTPUT_CONV && oc_done)
                audio_out <= oc_y_out;
        end
    end
    assign done = done_q;

endmodule
