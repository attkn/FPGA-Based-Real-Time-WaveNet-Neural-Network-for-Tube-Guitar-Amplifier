`timescale 1ns / 1ps
//==============================================================================
// wavenet_layer_test_wrapper.sv
//
// Ring buffer + dilated weight ROM + residual ROM + skip ROM + wavenet_layer
// hepsini entegre eder. Üst seviye TB:
//   1) x_in ring buffer'a yazılır (test öncesinde)
//   2) wavenet_layer çağrılır
//   3) residual_out ve skip_out karşılaştırılır
//==============================================================================
module wavenet_layer_test_wrapper (
    input  logic                 clk,
    input  logic                 rst_n,

    // Ring buffer yazma
    input  logic                 rb_wr_en,
    input  logic signed [23:0]   rb_wr_data [0:15],

    // Layer trigger
    input  logic                 start,
    input  logic [2:0]           layer,
    input  logic [7:0]           dilation,

    // x_in for residual add
    input  logic signed [23:0]   x_in [0:15],

    // Outputs
    output logic                 done,
    output logic signed [23:0]   residual_out [0:15],
    output logic signed [23:0]   skip_out [0:15]
);
    // Ring buffer
    logic signed [23:0] rb_curr [0:15];
    logic signed [23:0] rb_past [0:15];

    ring_buffer_layer #(
        .CHANNELS(16), .DEPTH(256), .WIDTH(24), .DILATION_W(8)
    ) u_rb (
        .clk(clk), .rst_n(rst_n),
        .wr_en(rb_wr_en),
        .wr_data(rb_wr_data),
        .dilation(dilation),
        .rd_curr(rb_curr),
        .rd_past(rb_past)
    );

    // Dilated weight bank
    logic signed [23:0] dil_data [0:31];
    logic [5:0]         dil_addr;
    logic [2:0]         dil_layer;

    dilated_weight_bank #(
        .OUT_CH(32), .IN_CH(16), .KERNEL(2),
        .NUM_LAYER(8), .WIDTH(24)
    ) u_dil_rom (
        .clk(clk),
        .layer(dil_layer),
        .read_addr(dil_addr),
        .data(dil_data)
    );

    // Residual weight bank
    logic signed [23:0] res_data [0:15];
    logic [4:0]         res_addr;
    logic [2:0]         res_layer;

    pointwise_weight_bank #(
        .OUT_CH(16), .IN_CH(16), .NUM_LAYER(8), .WIDTH(24),
        .INIT_FILE_PREFIX("residual_conv_ch")
    ) u_res_rom (
        .clk(clk),
        .layer(res_layer),
        .read_addr(res_addr),
        .data(res_data)
    );

    // Skip weight bank
    logic signed [23:0] skip_data [0:15];
    logic [4:0]         skip_addr;
    logic [2:0]         skip_layer;

    pointwise_weight_bank #(
        .OUT_CH(16), .IN_CH(16), .NUM_LAYER(8), .WIDTH(24),
        .INIT_FILE_PREFIX("skip_conv_ch")
    ) u_skip_rom (
        .clk(clk),
        .layer(skip_layer),
        .read_addr(skip_addr),
        .data(skip_data)
    );

    // DUT
    logic rb_rd_en_unused;
    logic [7:0] rb_dil_out_unused;
    wavenet_layer #(
        .CHANNELS(16), .W(24), .ACC_W(48), .NUM_LAYER(8), .DILATION_W(8)
    ) u_dut (
        .clk(clk), .rst_n(rst_n),
        .start(start),
        .layer(layer),
        .dilation(dilation),
        .x_in(x_in),
        // ring buffer
        .rb_curr(rb_curr),
        .rb_past(rb_past),
        .rb_rd_en(rb_rd_en_unused),
        .rb_dilation_out(rb_dil_out_unused),
        // dilated rom
        .dil_wrom_layer(dil_layer),
        .dil_wrom_addr(dil_addr),
        .dil_wrom_data(dil_data),
        // residual rom
        .res_wrom_layer(res_layer),
        .res_wrom_addr(res_addr),
        .res_wrom_data(res_data),
        // skip rom
        .skip_wrom_layer(skip_layer),
        .skip_wrom_addr(skip_addr),
        .skip_wrom_data(skip_data),
        // outputs
        .done(done),
        .residual_out(residual_out),
        .skip_out(skip_out)
    );

endmodule
