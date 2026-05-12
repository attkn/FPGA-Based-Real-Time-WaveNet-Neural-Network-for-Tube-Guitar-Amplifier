`timescale 1ns / 1ps
//==============================================================================
// dilated_conv_test_wrapper.sv — MAC + ring_buffer + weight_rom test entegrasyonu
//
// Üst seviye test için: MAC array'i gerçek ring buffer ve weight ROM ile besler.
// Üst seviye TB sadece x_in (audio input) ve dilation/layer kontrolü verir.
//==============================================================================
module dilated_conv_test_wrapper (
    input  logic                 clk,
    input  logic                 rst_n,
    input  logic                 wr_en,
    input  logic signed [23:0]   wr_data [0:15],
    input  logic                 start,
    input  logic [2:0]           layer,
    input  logic [7:0]           dilation,
    output logic                 done,
    output logic signed [23:0]   z_f [0:15],
    output logic signed [23:0]   z_g [0:15],
    // DEBUG outputs
    output logic signed [23:0]   dbg_rb_curr [0:15],
    output logic signed [23:0]   dbg_rb_past [0:15],
    output logic signed [23:0]   dbg_wrom_data [0:31],
    output logic [5:0]           dbg_wrom_addr
);
    // ===== Ring Buffer =====
    logic signed [23:0] rb_curr [0:15];
    logic signed [23:0] rb_past [0:15];

    ring_buffer_layer #(
        .CHANNELS(16), .DEPTH(256), .WIDTH(24), .DILATION_W(8)
    ) u_rb (
        .clk(clk), .rst_n(rst_n),
        .wr_en(wr_en),
        .wr_data(wr_data),
        .dilation(dilation),
        .rd_curr(rb_curr),
        .rd_past(rb_past)
    );

    // ===== Weight ROM (32 paralel) =====
    logic signed [23:0] wrom_data [0:31];
    logic [5:0]         wrom_addr;
    logic [2:0]         wrom_layer;

    dilated_weight_bank #(
        .OUT_CH(32), .IN_CH(16), .KERNEL(2),
        .NUM_LAYER(8), .WIDTH(24)
    ) u_wrom (
        .clk(clk),
        .layer(wrom_layer),
        .read_addr(wrom_addr),     // 6-bit
        .data(wrom_data)
    );

    // ===== MAC array =====
    logic                rb_rd_en;
    logic [7:0]          mac_dilation;

    dilated_conv_mac #(
        .IN_CH(16), .OUT_CH(32), .KERNEL(2),
        .W(24), .ACC_W(48), .NUM_LAYER(8), .DILATION_W(8)
    ) u_mac (
        .clk(clk), .rst_n(rst_n),
        .start(start),
        .layer(layer),
        .dilation_in(dilation),
        // ring buffer
        .rb_rd_en(rb_rd_en),
        .rb_dilation(mac_dilation),
        .rb_curr(rb_curr),
        .rb_past(rb_past),
        // weight rom
        .wrom_layer(wrom_layer),
        .wrom_addr(wrom_addr),
        .wrom_data(wrom_data),
        // output
        .done(done),
        .z_f(z_f),
        .z_g(z_g)
    );

    // Debug bağlantıları
    assign dbg_rb_curr   = rb_curr;
    assign dbg_rb_past   = rb_past;
    assign dbg_wrom_data = wrom_data;
    assign dbg_wrom_addr = wrom_addr;

endmodule
