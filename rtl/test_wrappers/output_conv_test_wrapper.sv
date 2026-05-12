`timescale 1ns / 1ps
//==============================================================================
// output_conv_test_wrapper.sv — output_conv + ROM'lar entegrasyonu
//==============================================================================
module output_conv_test_wrapper (
    input  logic                 clk,
    input  logic                 rst_n,
    input  logic                 start,
    input  logic signed [23:0]   skip_sum [0:15],

    output logic                 done,
    output logic signed [23:0]   y_out
);
    // Stage 1 ROM (16 paralel)
    logic signed [23:0] rom1_data [0:15];
    logic [4:0]         rom1_addr;

    // 16 paralel weight_rom (pointwise_weight_bank gibi ama tek-layer)
    genvar i;
    generate
        for (i = 0; i < 16; i++) begin : g_rom1
            localparam string FN = $sformatf("output_conv_1_ch%0d.mem", i);
            weight_rom #(
                .DEPTH(17), .WIDTH(24), .INIT_FILE(FN)
            ) u_rom (
                .clk(clk),
                .addr(rom1_addr),
                .data(rom1_data[i])
            );
        end
    endgenerate

    // Stage 2 ROM (tek kanal)
    logic signed [23:0] rom2_data;
    logic [4:0]         rom2_addr;

    weight_rom #(
        .DEPTH(17), .WIDTH(24), .INIT_FILE("output_conv_2_ch0.mem")
    ) u_rom2 (
        .clk(clk),
        .addr(rom2_addr),
        .data(rom2_data)
    );

    // DUT
    output_conv #(
        .IN_CH(16), .HIDDEN(16), .OUT_CH(1), .W(24), .ACC_W(48)
    ) u_dut (
        .clk(clk), .rst_n(rst_n),
        .start(start),
        .skip_sum(skip_sum),
        .rom1_addr(rom1_addr),
        .rom1_data(rom1_data),
        .rom2_addr(rom2_addr),
        .rom2_data(rom2_data),
        .done(done),
        .y_out(y_out)
    );

endmodule
