`timescale 1ns / 1ps
//==============================================================================
// post_conv_test_wrapper.sv — post_conv_1x1_dual + ROM'lar test entegrasyonu
//==============================================================================
module post_conv_test_wrapper (
    input  logic                 clk,
    input  logic                 rst_n,
    input  logic                 start,
    input  logic [2:0]           layer,
    input  logic signed [23:0]   x_in [0:15],

    output logic                 done,
    output logic signed [23:0]   residual_out [0:15],
    output logic signed [23:0]   skip_out [0:15]
);
    // Residual ROM bank
    logic signed [23:0] res_wrom_data [0:15];
    logic [4:0]         res_wrom_addr;
    logic [2:0]         res_wrom_layer;

    pointwise_weight_bank #(
        .OUT_CH(16), .IN_CH(16), .NUM_LAYER(8), .WIDTH(24),
        .INIT_FILE_PREFIX("residual_conv_ch")
    ) u_res_rom (
        .clk(clk),
        .layer(res_wrom_layer),
        .read_addr(res_wrom_addr),
        .data(res_wrom_data)
    );

    // Skip ROM bank
    logic signed [23:0] skip_wrom_data [0:15];
    logic [4:0]         skip_wrom_addr;
    logic [2:0]         skip_wrom_layer;

    pointwise_weight_bank #(
        .OUT_CH(16), .IN_CH(16), .NUM_LAYER(8), .WIDTH(24),
        .INIT_FILE_PREFIX("skip_conv_ch")
    ) u_skip_rom (
        .clk(clk),
        .layer(skip_wrom_layer),
        .read_addr(skip_wrom_addr),
        .data(skip_wrom_data)
    );

    // Post conv DUT
    post_conv_1x1_dual #(
        .IN_CH(16), .OUT_CH(16), .W(24), .ACC_W(48), .NUM_LAYER(8)
    ) u_dut (
        .clk(clk), .rst_n(rst_n),
        .start(start),
        .layer(layer),
        .x_in(x_in),
        // residual ROM
        .res_wrom_layer(res_wrom_layer),
        .res_wrom_addr(res_wrom_addr),
        .res_wrom_data(res_wrom_data),
        // skip ROM
        .skip_wrom_layer(skip_wrom_layer),
        .skip_wrom_addr(skip_wrom_addr),
        .skip_wrom_data(skip_wrom_data),
        // output
        .done(done),
        .residual_out(residual_out),
        .skip_out(skip_out)
    );

endmodule
