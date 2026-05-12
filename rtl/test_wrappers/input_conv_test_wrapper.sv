`timescale 1ns / 1ps
module input_conv_test_wrapper (
    input  logic                 clk,
    input  logic                 rst_n,
    input  logic                 start,
    input  logic signed [23:0]   audio_in,
    output logic                 done,
    output logic signed [23:0]   x_out [0:15]
);
    logic [4:0] rom_addr;
    logic signed [23:0] rom_data;
    weight_rom #(.DEPTH(32), .WIDTH(24), .INIT_FILE("input_conv.mem"))
        u_rom (.clk(clk), .addr(rom_addr), .data(rom_data));
    input_conv #(.OUT_CH(16), .W(24))
        u_dut (.clk(clk), .rst_n(rst_n), .start(start), .audio_in(audio_in),
               .rom_addr(rom_addr), .rom_data(rom_data),
               .done(done), .x_out(x_out));
endmodule
