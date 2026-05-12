`timescale 1ns / 1ps
//==============================================================================
// ring_buffer.sv — Per-channel dual-port BRAM ring buffer
//
// Tek bir kanal için, 256 derinlik dual-port BRAM.
//
// Vivado bunu BRAM olarak infer eder:
//   - 2 read port, 1 write port (read-during-write: read old value)
//   - Synchronous read (1-cycle latency)
//   - Block RAM (DEPTH >= 64 için)
//==============================================================================
module ring_buffer_bram #(
    parameter int DEPTH = 256,
    parameter int WIDTH = 24
) (
    input  logic                       clk,
    input  logic                       wr_en,
    input  logic [$clog2(DEPTH)-1:0]   wr_addr,
    input  logic signed [WIDTH-1:0]    wr_data,

    // Port A: x[head] (yazılan adresten okuma - read-old-value)
    input  logic [$clog2(DEPTH)-1:0]   rd_addr_a,
    output logic signed [WIDTH-1:0]    rd_data_a,

    // Port B: x[head-d]
    input  logic [$clog2(DEPTH)-1:0]   rd_addr_b,
    output logic signed [WIDTH-1:0]    rd_data_b
);
    (* ram_style = "block" *) logic [WIDTH-1:0] mem [0:DEPTH-1];

    // Initialize to zero (reset olmadığı için startup'ta sıfır olmalı)
    initial begin
        for (int i = 0; i < DEPTH; i++) mem[i] = '0;
    end

    // Port A: write + read (dual-port BRAM port A)
    always_ff @(posedge clk) begin
        if (wr_en) mem[wr_addr] <= wr_data;
        rd_data_a <= mem[rd_addr_a];   // read-old-data (write yokken)
    end

    // Port B: read only
    always_ff @(posedge clk) begin
        rd_data_b <= mem[rd_addr_b];
    end
endmodule


//==============================================================================
// ring_buffer_layer.sv — Bir WaveNet katmanı için 16 kanallı ring buffer
//
// Çalışma:
//   1. Üst seviye `wr_en=1` ve `wr_data[]` ile her cycle yeni örneği yazar.
//      Aynı cycle'da head pointer 1 artar.
//   2. `rd_en=1` ile çağrılırsa, bir cycle sonra:
//        rd_curr[c] = mem[c][head]      (en son yazılan örnek)
//        rd_past[c] = mem[c][head-d]    (dilation kadar geçmiş)
//
// Önemli: write ve read aynı cycle'da olabilir (true dual-port BRAM).
// Read-during-write davranışı: read-old-value (Xilinx BRAM default).
// Yani aynı cycle'da yazılan değeri okumayız; bir önceki değer gelir.
//==============================================================================
module ring_buffer_layer #(
    parameter int CHANNELS   = 16,
    parameter int DEPTH      = 256,        // 2^8, max dilation 128 için yeterli
    parameter int WIDTH      = 24,
    parameter int DILATION_W = 8           // dilation maksimum 255 (yeterli)
)(
    input  logic                          clk,
    input  logic                          rst_n,

    // Write port
    input  logic                          wr_en,
    input  logic signed [WIDTH-1:0]       wr_data [0:CHANNELS-1],

    // Read control
    input  logic [DILATION_W-1:0]         dilation,

    // Read outputs (1-cycle latency after wr_en/rd_en)
    output logic signed [WIDTH-1:0]       rd_curr [0:CHANNELS-1],
    output logic signed [WIDTH-1:0]       rd_past [0:CHANNELS-1]
);
    localparam int ADDR_W = $clog2(DEPTH);

    // Head pointer — her yazma sonrası artar
    logic [ADDR_W-1:0] head;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n)        head <= '0;
        else if (wr_en)    head <= head + 1'b1;
    end

    // Read adresleri kombinasyonel olarak hesapla
    // rd_curr okuması: head (yazıdan ÖNCEKİ, yani en son yazılmış slot)
    //   Şöyle: t=0'da wr_en=1 ile head=0'a yazıyoruz, head 1 oluyor.
    //   Sonraki cycle'da rd_curr için head=1'in BIR ÖNCESİ, yani 0 okumalıyız.
    //   Yani rd_addr_curr = head - 1 (yazıldıktan sonra)
    //
    // Ama eğer wr_en o cycle'da değilse, head zaten doğru pointer.
    //
    // Daha basit yöntem: rd_curr'i hep "head'den 1 önceki" yap.
    // Yani write_pointer her zaman "BIR SONRAKİ yazılacak slot"u gösterir.
    //
    // Convention:
    //   head = bir sonraki yazılacak adres
    //   rd_curr_addr = head - 1   (en son yazılan örnek = x[t])
    //   rd_past_addr = head - 1 - dilation   (x[t-d])

    logic [ADDR_W-1:0] rd_addr_curr;
    logic [ADDR_W-1:0] rd_addr_past;
    assign rd_addr_curr = head - 1'b1;
    assign rd_addr_past = head - 1'b1 - dilation[ADDR_W-1:0];

    // 16 paralel BRAM, her biri bir kanal için
    genvar c;
    generate
        for (c = 0; c < CHANNELS; c++) begin : g_chan
            ring_buffer_bram #(
                .DEPTH(DEPTH),
                .WIDTH(WIDTH)
            ) u_bram (
                .clk        (clk),
                .wr_en      (wr_en),
                .wr_addr    (head),
                .wr_data    (wr_data[c]),
                .rd_addr_a  (rd_addr_curr),
                .rd_data_a  (rd_curr[c]),
                .rd_addr_b  (rd_addr_past),
                .rd_data_b  (rd_past[c])
            );
        end
    endgenerate

endmodule
