`timescale 1ns / 1ps
//==============================================================================
// weight_rom.sv — Parametreli ağırlık ROM'u (genel-amaçlı)
//
// Bir conv katmanının tüm ağırlıklarını ve bias'larını tutar.
// `$readmemh` ile init edilir. Tek port, 1-cycle okuma latency'si.
//
// Vivado bunu otomatik BRAM olarak infer eder (DEPTH > 64 ise).
//
// Kullanım:
//   weight_rom #(
//     .DEPTH(1056),         // 1024 weights + 32 biases
//     .WIDTH(24),
//     .INIT_FILE("dilated_conv_L0.mem")
//   ) u_rom (
//     .clk     (clk),
//     .addr    (rom_addr),
//     .data    (rom_data)
//   );
//==============================================================================
module weight_rom #(
    parameter int    DEPTH      = 1024,
    parameter int    WIDTH      = 24,
    parameter string INIT_FILE  = ""
) (
    input  logic                       clk,
    input  logic [$clog2(DEPTH)-1:0]   addr,
    output logic signed [WIDTH-1:0]    data
);
    // Storage
    (* ram_style = "block" *) logic [WIDTH-1:0] mem [0:DEPTH-1];

    // Init from .mem file
    initial begin
        if (INIT_FILE != "") begin
            $readmemh(INIT_FILE, mem);
        end
    end

    // 1-cycle read latency (BRAM friendly)
    always_ff @(posedge clk) begin
        data <= mem[addr];
    end
endmodule


//==============================================================================
// dilated_weight_bank.sv — 8 layer × 32 paralel ROM bankı
//
// MAC array için 32 ağırlığı PARALEL olarak okur.
// İçeride 32 ayrı BRAM, her biri tek bir output kanalı için ağırlık tutar.
//
// Erişim adresi: layer (3 bit) + read_addr (5 bit) = 8 bit adres
//   read_addr aşağıdaki sırayı tarar:
//     0  : out_ch=0, in_ch=0, tap=0    → 32 BRAM her biri kendi out_ch'sının değeri
//     1  : out_ch=*, in_ch=0, tap=1
//     2  : out_ch=*, in_ch=1, tap=0
//     ...
//     31 : out_ch=*, in_ch=15, tap=1
//     32-63 : reserved (bias readable here)
//
// Yani her cycle 32 farklı output kanalının AYNI (in_ch, tap) çiftine ait ağırlığı
// paralel okunur. Conv MAC array bu 32 ağırlığı 32 DSP'ye dağıtır.
//
// NOT: Her layer için ayrı .mem dosyası yüklenir. Bu modül layer mux'unu yapar.
//==============================================================================
module dilated_weight_bank #(
    parameter int OUT_CH    = 32,
    parameter int IN_CH     = 16,
    parameter int KERNEL    = 2,
    parameter int NUM_LAYER = 8,
    parameter int WIDTH     = 24,
    // Her output kanalının .mem dosyası prefix'i (örn "dilated_conv_ch" → ch0..ch31)
    parameter string INIT_FILE_PREFIX = "dilated_conv_ch"
) (
    input  logic                          clk,
    input  logic [$clog2(NUM_LAYER)-1:0]  layer,
    // read_addr: 0..(IN_CH*KERNEL)-1 ağırlık, (IN_CH*KERNEL)..(IN_CH*KERNEL+OUT_CH-1) bias
    input  logic [$clog2(IN_CH*KERNEL + OUT_CH)-1:0] read_addr,
    output logic signed [WIDTH-1:0]       data [0:OUT_CH-1]
);
    localparam int WEIGHTS_PER_OUT = IN_CH * KERNEL;       // 32
    localparam int DEPTH_PER_LAYER = WEIGHTS_PER_OUT + 1;  // 32 weights + 1 bias = 33
    localparam int TOTAL_DEPTH     = DEPTH_PER_LAYER * NUM_LAYER;  // 33 × 8 = 264

    // Layer + addr → linear address
    logic [$clog2(TOTAL_DEPTH)-1:0] linear_addr;
    assign linear_addr = layer * DEPTH_PER_LAYER + read_addr;

    // 32 paralel ROM. Hepsinin layout'u aynı, sadece içerikleri farklı.
    // Her ROM bir output kanalı için tüm 8 layer'ı tutar.
    // ⚠ Vivado'da string concatenation localparam'da kısıtlı; generate ile farklı INIT'leri
    // sağlamak için ya tek dosyada birleştirip address-shift yaparız, ya da generate
    // içinde her output için ayrı dosya açarız.
    //
    // Pratik: tek dosyada birleştir. Aşağıdaki Python script ile birleştirilecek.

    // 32 ROM, hepsi aynı INIT dosyası ile, farklı offset'lerde okuyacak.
    // YANI dosya layout'u şu:
    //   Layer 0:
    //     out_ch=0, all weights+bias (33 satır)
    //     out_ch=1, all weights+bias (33 satır)
    //     ...
    //     out_ch=31 (33 satır)
    //   Layer 1: same pattern
    //   ...
    //   Layer 7
    //
    // Toplam: 8 layer × 32 out_ch × 33 = 8448 satır
    //
    // Her output_ch için "kendi" data'sını okumak için her ROM'a stride'lı adresleme:
    //   out_ch_i için: addr = layer * (32 * 33) + i * 33 + read_addr
    //
    // 32 ROM aynı bellek, her biri farklı offset hesaplıyor.
    // Vivado bunu 32 ayrı BRAM olarak infer eder mi? HAYIR — aynı içeriği 32 kez
    // klonlamaz. Bu yüzden 32 ROM olarak ayrı dosyalara split ediyoruz.
    //
    // Daha doğru tasarım: dump_weights.py 32 ayrı dosya üretsin, her birinde
    // 8 layer × 33 satır = 264 satır. Sonra burada generate ile 32 ROM instantiate.

    genvar i;
    generate
        for (i = 0; i < OUT_CH; i++) begin : g_rom
            // Her output kanalı için ayrı ROM
            // Adres: layer * (IN_CH*KERNEL + 1) + read_addr
            localparam string FN = $sformatf("%s%0d.mem", INIT_FILE_PREFIX, i);
            weight_rom #(
                .DEPTH(NUM_LAYER * DEPTH_PER_LAYER),
                .WIDTH(WIDTH),
                .INIT_FILE(FN)
            ) u_rom (
                .clk  (clk),
                .addr (linear_addr),
                .data (data[i])
            );
        end
    endgenerate

endmodule


//==============================================================================
// pointwise_weight_bank.sv — 1×1 conv'lar için (residual, skip)
//
// 16 paralel ROM. Her output kanalı için 8 layer × 17 satır (16 weights + 1 bias).
//==============================================================================
module pointwise_weight_bank #(
    parameter int OUT_CH    = 16,
    parameter int IN_CH     = 16,
    parameter int NUM_LAYER = 8,
    parameter int WIDTH     = 24,
    parameter string INIT_FILE_PREFIX = "residual_conv_ch"
) (
    input  logic                          clk,
    input  logic [$clog2(NUM_LAYER)-1:0]  layer,
    input  logic [$clog2(IN_CH + 1)-1:0]  read_addr,    // 0..15 weight, 16 bias
    output logic signed [WIDTH-1:0]       data [0:OUT_CH-1]
);
    localparam int DEPTH_PER_LAYER = IN_CH + 1;  // 17
    localparam int TOTAL_DEPTH     = DEPTH_PER_LAYER * NUM_LAYER;  // 136

    logic [$clog2(TOTAL_DEPTH)-1:0] linear_addr;
    assign linear_addr = layer * DEPTH_PER_LAYER + read_addr;

    genvar i;
    generate
        for (i = 0; i < OUT_CH; i++) begin : g_rom
            localparam string FN = $sformatf("%s%0d.mem", INIT_FILE_PREFIX, i);
            weight_rom #(
                .DEPTH(TOTAL_DEPTH),
                .WIDTH(WIDTH),
                .INIT_FILE(FN)
            ) u_rom (
                .clk  (clk),
                .addr (linear_addr),
                .data (data[i])
            );
        end
    endgenerate
endmodule
