`timescale 1ns / 1ps
//==============================================================================
// WaveNet_Gated_Pipelined — 6-stage pipelined gated activation
//
//   y_out = tanh(z_f) · σ(z_g)
//
// Pipeline:
//   Stage 1: input register (z_f, z_g, z_f>>1, z_g>>1, valid_s1)
//   Stage 2: CORDIC #1/#2/#3 iter 0..8  (9 iter, kombinasyonel zincir)
//   Stage 3: CORDIC #1/#2/#3 iter 9..17 (9 iter, kombinasyonel zincir)
//   Stage 4: CORDIC #1/#2/#3 iter 18..26 (9 iter)
//   Stage 5: NR reciprocal #1/#2/#3 (4 iter her biri) + sinh·(1/cosh) = tanh
//   Stage 6: Range reduction NR #4 + MUX + sigmoid + final multiply
//
// Throughput : 1 sample/cycle
// Latency    : 6 cycles (in_valid → out_valid)
//
// Tüm sayısal davranış kombinasyonel WaveNet_Gated.sv ile bit-perfect aynı
// olacak şekilde tasarlandı. Sadece register'lar arası bölme ekleniyor.
//
// Format (kombinasyonel versiyon ile aynı):
//   z_f, z_g, y_out : Q1.23 signed 24-bit
//   CORDIC içi      : Q4.23 signed 28-bit
//   NR domain       : Q3.22 signed 25-bit (cosh) → Q1.22 signed 24-bit (1/cosh)
//==============================================================================
module WaveNet_Gated_Pipelined (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               in_valid,
    input  logic signed [23:0] z_f,
    input  logic signed [23:0] z_g,
    output logic               out_valid,
    output logic signed [23:0] y_out
);
    // ============= Sabitler =============
    localparam int W    = 24;
    localparam int EW   = 28;
    localparam int ITER = 27;

    localparam logic signed [EW-1:0] X0_INV_KH   = 28'sh09A8F44;
    localparam logic signed [W-1:0]  ONE_Q22     = 24'sh400000;
    localparam logic signed [W:0]    TWO_Q22     = 25'sh0800000;
    localparam logic signed [W-1:0]  NR_X0       = 24'sh266666;
    localparam logic [W-1:0]         THRESHOLD_U = 24'h700000;

    localparam logic signed [W-1:0] ATANH [0:ITER-1] = '{
        24'sh464FAA, 24'sh20B15E, 24'sh101589, 24'sh0802AC, 24'sh0802AC,
        24'sh040055, 24'sh02000B, 24'sh010001, 24'sh008000, 24'sh004000,
        24'sh002000, 24'sh001000, 24'sh000800, 24'sh000400, 24'sh000400,
        24'sh000200, 24'sh000100, 24'sh000080, 24'sh000040, 24'sh000020,
        24'sh000010, 24'sh000008, 24'sh000004, 24'sh000002, 24'sh000001,
        24'sh000001, 24'sh000000
    };

    localparam int IDX [0:ITER-1] = '{
        1,  2,  3,  4,  4,  5,  6,  7,  8,  9,
        10, 11, 12, 13, 13, 14, 15, 16, 17, 18,
        19, 20, 21, 22, 23, 24, 25
    };

    // Stage sınırları — değiştirmek istersen burayı düzenle
    localparam int S2_START = 0,  S2_END = 9;    // 9 iter
    localparam int S3_START = 9,  S3_END = 18;   // 9 iter
    localparam int S4_START = 18, S4_END = 27;   // 9 iter

    // ============= valid shift register =============
    logic [5:0] valid_pipe;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) valid_pipe <= '0;
        else        valid_pipe <= {valid_pipe[4:0], in_valid};
    end
    // valid_pipe[0] = stage1 valid, valid_pipe[5] = stage6 valid (= out_valid)

    //==========================================================================
    // STAGE 1: Input register
    //==========================================================================
    logic signed [W-1:0] s1_zf,      s1_zg;
    logic signed [W-1:0] s1_zf_half, s1_zg_half;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s1_zf      <= '0;
            s1_zg      <= '0;
            s1_zf_half <= '0;
            s1_zg_half <= '0;
        end else if (in_valid) begin
            s1_zf      <= z_f;
            s1_zg      <= z_g;
            s1_zf_half <= z_f >>> 1;
            s1_zg_half <= z_g >>> 1;
        end
    end

    //==========================================================================
    // CORDIC çekirdek fonksiyonu — kombinasyonel iterasyon zinciri
    // start_iter..end_iter arası iter'leri uygular.
    //==========================================================================
    // SystemVerilog'da array dönen fonksiyon zor olduğundan, her stage için
    // ayrı always_comb bloğu yazıp tek bir "task" gibi davranmasını sağlıyoruz.

    //==========================================================================
    // STAGE 2: CORDIC iter 0..8
    //==========================================================================
    logic signed [EW-1:0] s2_c1x_in, s2_c1y_in, s2_c1z_in;
    logic signed [EW-1:0] s2_c2x_in, s2_c2y_in, s2_c2z_in;
    logic signed [EW-1:0] s2_c3x_in, s2_c3y_in, s2_c3z_in;

    // Stage 2 input = Stage 1 output (X0, 0, z_xx ext)
    assign s2_c1x_in = X0_INV_KH;
    assign s2_c1y_in = '0;
    assign s2_c1z_in = {{(EW-W){s1_zf[W-1]}},      s1_zf};

    assign s2_c2x_in = X0_INV_KH;
    assign s2_c2y_in = '0;
    assign s2_c2z_in = {{(EW-W){s1_zg_half[W-1]}}, s1_zg_half};

    assign s2_c3x_in = X0_INV_KH;
    assign s2_c3y_in = '0;
    assign s2_c3z_in = {{(EW-W){s1_zf_half[W-1]}}, s1_zf_half};

    // Stage 2 işlevsel iterasyon zinciri
    logic signed [EW-1:0] s2_c1x_chain [0:S2_END-S2_START];
    logic signed [EW-1:0] s2_c1y_chain [0:S2_END-S2_START];
    logic signed [EW-1:0] s2_c1z_chain [0:S2_END-S2_START];
    logic signed [EW-1:0] s2_c2x_chain [0:S2_END-S2_START];
    logic signed [EW-1:0] s2_c2y_chain [0:S2_END-S2_START];
    logic signed [EW-1:0] s2_c2z_chain [0:S2_END-S2_START];
    logic signed [EW-1:0] s2_c3x_chain [0:S2_END-S2_START];
    logic signed [EW-1:0] s2_c3y_chain [0:S2_END-S2_START];
    logic signed [EW-1:0] s2_c3z_chain [0:S2_END-S2_START];

    always_comb begin
        s2_c1x_chain[0] = s2_c1x_in;
        s2_c1y_chain[0] = s2_c1y_in;
        s2_c1z_chain[0] = s2_c1z_in;
        s2_c2x_chain[0] = s2_c2x_in;
        s2_c2y_chain[0] = s2_c2y_in;
        s2_c2z_chain[0] = s2_c2z_in;
        s2_c3x_chain[0] = s2_c3x_in;
        s2_c3y_chain[0] = s2_c3y_in;
        s2_c3z_chain[0] = s2_c3z_in;

        for (int k = S2_START; k < S2_END; k++) begin
            automatic logic signed [EW-1:0] atanh_ext =
                {{(EW-W){ATANH[k][W-1]}}, ATANH[k]};
            automatic int j = k - S2_START;

            // CORDIC #1
            if (s2_c1z_chain[j] >= 0) begin
                s2_c1x_chain[j+1] = s2_c1x_chain[j] + (s2_c1y_chain[j] >>> IDX[k]);
                s2_c1y_chain[j+1] = s2_c1y_chain[j] + (s2_c1x_chain[j] >>> IDX[k]);
                s2_c1z_chain[j+1] = s2_c1z_chain[j] - atanh_ext;
            end else begin
                s2_c1x_chain[j+1] = s2_c1x_chain[j] - (s2_c1y_chain[j] >>> IDX[k]);
                s2_c1y_chain[j+1] = s2_c1y_chain[j] - (s2_c1x_chain[j] >>> IDX[k]);
                s2_c1z_chain[j+1] = s2_c1z_chain[j] + atanh_ext;
            end
            // CORDIC #2
            if (s2_c2z_chain[j] >= 0) begin
                s2_c2x_chain[j+1] = s2_c2x_chain[j] + (s2_c2y_chain[j] >>> IDX[k]);
                s2_c2y_chain[j+1] = s2_c2y_chain[j] + (s2_c2x_chain[j] >>> IDX[k]);
                s2_c2z_chain[j+1] = s2_c2z_chain[j] - atanh_ext;
            end else begin
                s2_c2x_chain[j+1] = s2_c2x_chain[j] - (s2_c2y_chain[j] >>> IDX[k]);
                s2_c2y_chain[j+1] = s2_c2y_chain[j] - (s2_c2x_chain[j] >>> IDX[k]);
                s2_c2z_chain[j+1] = s2_c2z_chain[j] + atanh_ext;
            end
            // CORDIC #3
            if (s2_c3z_chain[j] >= 0) begin
                s2_c3x_chain[j+1] = s2_c3x_chain[j] + (s2_c3y_chain[j] >>> IDX[k]);
                s2_c3y_chain[j+1] = s2_c3y_chain[j] + (s2_c3x_chain[j] >>> IDX[k]);
                s2_c3z_chain[j+1] = s2_c3z_chain[j] - atanh_ext;
            end else begin
                s2_c3x_chain[j+1] = s2_c3x_chain[j] - (s2_c3y_chain[j] >>> IDX[k]);
                s2_c3y_chain[j+1] = s2_c3y_chain[j] - (s2_c3x_chain[j] >>> IDX[k]);
                s2_c3z_chain[j+1] = s2_c3z_chain[j] + atanh_ext;
            end
        end
    end

    // Stage 2 output register'ları
    logic signed [EW-1:0] s2_c1x, s2_c1y, s2_c1z;
    logic signed [EW-1:0] s2_c2x, s2_c2y, s2_c2z;
    logic signed [EW-1:0] s2_c3x, s2_c3y, s2_c3z;
    logic signed [W-1:0]  s2_zf;   // |z_f| eşik kontrolü için sonraki stage'lere taşı

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s2_c1x <= '0; s2_c1y <= '0; s2_c1z <= '0;
            s2_c2x <= '0; s2_c2y <= '0; s2_c2z <= '0;
            s2_c3x <= '0; s2_c3y <= '0; s2_c3z <= '0;
            s2_zf  <= '0;
        end else begin
            s2_c1x <= s2_c1x_chain[S2_END-S2_START];
            s2_c1y <= s2_c1y_chain[S2_END-S2_START];
            s2_c1z <= s2_c1z_chain[S2_END-S2_START];
            s2_c2x <= s2_c2x_chain[S2_END-S2_START];
            s2_c2y <= s2_c2y_chain[S2_END-S2_START];
            s2_c2z <= s2_c2z_chain[S2_END-S2_START];
            s2_c3x <= s2_c3x_chain[S2_END-S2_START];
            s2_c3y <= s2_c3y_chain[S2_END-S2_START];
            s2_c3z <= s2_c3z_chain[S2_END-S2_START];
            s2_zf  <= s1_zf;
        end
    end

    //==========================================================================
    // STAGE 3: CORDIC iter 9..17
    //==========================================================================
    logic signed [EW-1:0] s3_c1x_chain [0:S3_END-S3_START];
    logic signed [EW-1:0] s3_c1y_chain [0:S3_END-S3_START];
    logic signed [EW-1:0] s3_c1z_chain [0:S3_END-S3_START];
    logic signed [EW-1:0] s3_c2x_chain [0:S3_END-S3_START];
    logic signed [EW-1:0] s3_c2y_chain [0:S3_END-S3_START];
    logic signed [EW-1:0] s3_c2z_chain [0:S3_END-S3_START];
    logic signed [EW-1:0] s3_c3x_chain [0:S3_END-S3_START];
    logic signed [EW-1:0] s3_c3y_chain [0:S3_END-S3_START];
    logic signed [EW-1:0] s3_c3z_chain [0:S3_END-S3_START];

    always_comb begin
        s3_c1x_chain[0] = s2_c1x;  s3_c1y_chain[0] = s2_c1y;  s3_c1z_chain[0] = s2_c1z;
        s3_c2x_chain[0] = s2_c2x;  s3_c2y_chain[0] = s2_c2y;  s3_c2z_chain[0] = s2_c2z;
        s3_c3x_chain[0] = s2_c3x;  s3_c3y_chain[0] = s2_c3y;  s3_c3z_chain[0] = s2_c3z;

        for (int k = S3_START; k < S3_END; k++) begin
            automatic logic signed [EW-1:0] atanh_ext =
                {{(EW-W){ATANH[k][W-1]}}, ATANH[k]};
            automatic int j = k - S3_START;

            if (s3_c1z_chain[j] >= 0) begin
                s3_c1x_chain[j+1] = s3_c1x_chain[j] + (s3_c1y_chain[j] >>> IDX[k]);
                s3_c1y_chain[j+1] = s3_c1y_chain[j] + (s3_c1x_chain[j] >>> IDX[k]);
                s3_c1z_chain[j+1] = s3_c1z_chain[j] - atanh_ext;
            end else begin
                s3_c1x_chain[j+1] = s3_c1x_chain[j] - (s3_c1y_chain[j] >>> IDX[k]);
                s3_c1y_chain[j+1] = s3_c1y_chain[j] - (s3_c1x_chain[j] >>> IDX[k]);
                s3_c1z_chain[j+1] = s3_c1z_chain[j] + atanh_ext;
            end
            if (s3_c2z_chain[j] >= 0) begin
                s3_c2x_chain[j+1] = s3_c2x_chain[j] + (s3_c2y_chain[j] >>> IDX[k]);
                s3_c2y_chain[j+1] = s3_c2y_chain[j] + (s3_c2x_chain[j] >>> IDX[k]);
                s3_c2z_chain[j+1] = s3_c2z_chain[j] - atanh_ext;
            end else begin
                s3_c2x_chain[j+1] = s3_c2x_chain[j] - (s3_c2y_chain[j] >>> IDX[k]);
                s3_c2y_chain[j+1] = s3_c2y_chain[j] - (s3_c2x_chain[j] >>> IDX[k]);
                s3_c2z_chain[j+1] = s3_c2z_chain[j] + atanh_ext;
            end
            if (s3_c3z_chain[j] >= 0) begin
                s3_c3x_chain[j+1] = s3_c3x_chain[j] + (s3_c3y_chain[j] >>> IDX[k]);
                s3_c3y_chain[j+1] = s3_c3y_chain[j] + (s3_c3x_chain[j] >>> IDX[k]);
                s3_c3z_chain[j+1] = s3_c3z_chain[j] - atanh_ext;
            end else begin
                s3_c3x_chain[j+1] = s3_c3x_chain[j] - (s3_c3y_chain[j] >>> IDX[k]);
                s3_c3y_chain[j+1] = s3_c3y_chain[j] - (s3_c3x_chain[j] >>> IDX[k]);
                s3_c3z_chain[j+1] = s3_c3z_chain[j] + atanh_ext;
            end
        end
    end

    logic signed [EW-1:0] s3_c1x, s3_c1y, s3_c1z;
    logic signed [EW-1:0] s3_c2x, s3_c2y, s3_c2z;
    logic signed [EW-1:0] s3_c3x, s3_c3y, s3_c3z;
    logic signed [W-1:0]  s3_zf;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s3_c1x <= '0; s3_c1y <= '0; s3_c1z <= '0;
            s3_c2x <= '0; s3_c2y <= '0; s3_c2z <= '0;
            s3_c3x <= '0; s3_c3y <= '0; s3_c3z <= '0;
            s3_zf  <= '0;
        end else begin
            s3_c1x <= s3_c1x_chain[S3_END-S3_START];
            s3_c1y <= s3_c1y_chain[S3_END-S3_START];
            s3_c1z <= s3_c1z_chain[S3_END-S3_START];
            s3_c2x <= s3_c2x_chain[S3_END-S3_START];
            s3_c2y <= s3_c2y_chain[S3_END-S3_START];
            s3_c2z <= s3_c2z_chain[S3_END-S3_START];
            s3_c3x <= s3_c3x_chain[S3_END-S3_START];
            s3_c3y <= s3_c3y_chain[S3_END-S3_START];
            s3_c3z <= s3_c3z_chain[S3_END-S3_START];
            s3_zf  <= s2_zf;
        end
    end

    //==========================================================================
    // STAGE 4: CORDIC iter 18..26 (son)
    //==========================================================================
    logic signed [EW-1:0] s4_c1x_chain [0:S4_END-S4_START];
    logic signed [EW-1:0] s4_c1y_chain [0:S4_END-S4_START];
    logic signed [EW-1:0] s4_c1z_chain [0:S4_END-S4_START];
    logic signed [EW-1:0] s4_c2x_chain [0:S4_END-S4_START];
    logic signed [EW-1:0] s4_c2y_chain [0:S4_END-S4_START];
    logic signed [EW-1:0] s4_c2z_chain [0:S4_END-S4_START];
    logic signed [EW-1:0] s4_c3x_chain [0:S4_END-S4_START];
    logic signed [EW-1:0] s4_c3y_chain [0:S4_END-S4_START];
    logic signed [EW-1:0] s4_c3z_chain [0:S4_END-S4_START];

    always_comb begin
        s4_c1x_chain[0] = s3_c1x;  s4_c1y_chain[0] = s3_c1y;  s4_c1z_chain[0] = s3_c1z;
        s4_c2x_chain[0] = s3_c2x;  s4_c2y_chain[0] = s3_c2y;  s4_c2z_chain[0] = s3_c2z;
        s4_c3x_chain[0] = s3_c3x;  s4_c3y_chain[0] = s3_c3y;  s4_c3z_chain[0] = s3_c3z;

        for (int k = S4_START; k < S4_END; k++) begin
            automatic logic signed [EW-1:0] atanh_ext =
                {{(EW-W){ATANH[k][W-1]}}, ATANH[k]};
            automatic int j = k - S4_START;

            if (s4_c1z_chain[j] >= 0) begin
                s4_c1x_chain[j+1] = s4_c1x_chain[j] + (s4_c1y_chain[j] >>> IDX[k]);
                s4_c1y_chain[j+1] = s4_c1y_chain[j] + (s4_c1x_chain[j] >>> IDX[k]);
                s4_c1z_chain[j+1] = s4_c1z_chain[j] - atanh_ext;
            end else begin
                s4_c1x_chain[j+1] = s4_c1x_chain[j] - (s4_c1y_chain[j] >>> IDX[k]);
                s4_c1y_chain[j+1] = s4_c1y_chain[j] - (s4_c1x_chain[j] >>> IDX[k]);
                s4_c1z_chain[j+1] = s4_c1z_chain[j] + atanh_ext;
            end
            if (s4_c2z_chain[j] >= 0) begin
                s4_c2x_chain[j+1] = s4_c2x_chain[j] + (s4_c2y_chain[j] >>> IDX[k]);
                s4_c2y_chain[j+1] = s4_c2y_chain[j] + (s4_c2x_chain[j] >>> IDX[k]);
                s4_c2z_chain[j+1] = s4_c2z_chain[j] - atanh_ext;
            end else begin
                s4_c2x_chain[j+1] = s4_c2x_chain[j] - (s4_c2y_chain[j] >>> IDX[k]);
                s4_c2y_chain[j+1] = s4_c2y_chain[j] - (s4_c2x_chain[j] >>> IDX[k]);
                s4_c2z_chain[j+1] = s4_c2z_chain[j] + atanh_ext;
            end
            if (s4_c3z_chain[j] >= 0) begin
                s4_c3x_chain[j+1] = s4_c3x_chain[j] + (s4_c3y_chain[j] >>> IDX[k]);
                s4_c3y_chain[j+1] = s4_c3y_chain[j] + (s4_c3x_chain[j] >>> IDX[k]);
                s4_c3z_chain[j+1] = s4_c3z_chain[j] - atanh_ext;
            end else begin
                s4_c3x_chain[j+1] = s4_c3x_chain[j] - (s4_c3y_chain[j] >>> IDX[k]);
                s4_c3y_chain[j+1] = s4_c3y_chain[j] - (s4_c3x_chain[j] >>> IDX[k]);
                s4_c3z_chain[j+1] = s4_c3z_chain[j] + atanh_ext;
            end
        end
    end

    // Stage 4 sonu: cosh ve sinh raw değerleri → Q3.22 dönüşümü
    logic signed [W:0] s4_cosh1, s4_sinh1, s4_cosh2, s4_sinh2, s4_cosh3, s4_sinh3;
    logic signed [W-1:0] s4_zf;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s4_cosh1 <= '0; s4_sinh1 <= '0;
            s4_cosh2 <= '0; s4_sinh2 <= '0;
            s4_cosh3 <= '0; s4_sinh3 <= '0;
            s4_zf    <= '0;
        end else begin
            // Q4.23 → Q3.22 = bit [26:2]
            s4_cosh1 <= s4_c1x_chain[S4_END-S4_START][26:2];
            s4_sinh1 <= s4_c1y_chain[S4_END-S4_START][26:2];
            s4_cosh2 <= s4_c2x_chain[S4_END-S4_START][26:2];
            s4_sinh2 <= s4_c2y_chain[S4_END-S4_START][26:2];
            s4_cosh3 <= s4_c3x_chain[S4_END-S4_START][26:2];
            s4_sinh3 <= s4_c3y_chain[S4_END-S4_START][26:2];
            s4_zf    <= s3_zf;
        end
    end

    //==========================================================================
    // STAGE 5: NR Reciprocal × 3 + tanh hesabı
    //==========================================================================
    // NR çekirdek: 4 iterasyon, hepsi kombinasyonel.
    // x_{k+1} = x_k * (2 - D*x_k), başlangıç x_0 = NR_X0.

    // Yardımcı: tek NR yapan kombinasyonel logic. SystemVerilog'da generate ile
    // tekrarlamak yerine inline yazıyoruz (görece basit).

    // ---- NR #1: 1/cosh1 ----
    logic signed [W-1:0] s5_nr1 [0:4];
    logic signed [49:0]  s5_nr1_dx_wide [0:3];
    logic signed [W:0]   s5_nr1_dx_q22  [0:3];
    logic signed [W:0]   s5_nr1_diff    [0:3];
    logic signed [49:0]  s5_nr1_xd_wide [0:3];
    // ---- NR #2: 1/cosh2 ----
    logic signed [W-1:0] s5_nr2 [0:4];
    logic signed [49:0]  s5_nr2_dx_wide [0:3];
    logic signed [W:0]   s5_nr2_dx_q22  [0:3];
    logic signed [W:0]   s5_nr2_diff    [0:3];
    logic signed [49:0]  s5_nr2_xd_wide [0:3];
    // ---- NR #3: 1/cosh3 ----
    logic signed [W-1:0] s5_nr3 [0:4];
    logic signed [49:0]  s5_nr3_dx_wide [0:3];
    logic signed [W:0]   s5_nr3_dx_q22  [0:3];
    logic signed [W:0]   s5_nr3_diff    [0:3];
    logic signed [49:0]  s5_nr3_xd_wide [0:3];

    always_comb begin
        s5_nr1[0] = NR_X0;  s5_nr2[0] = NR_X0;  s5_nr3[0] = NR_X0;
        for (int k = 0; k < 4; k++) begin
            // NR #1
            s5_nr1_dx_wide[k] = $signed(s4_cosh1) * $signed(s5_nr1[k]);
            s5_nr1_dx_q22[k]  = s5_nr1_dx_wide[k][46:22];
            s5_nr1_diff[k]    = TWO_Q22 - s5_nr1_dx_q22[k];
            s5_nr1_xd_wide[k] = $signed(s5_nr1[k]) * $signed(s5_nr1_diff[k]);
            s5_nr1[k+1]       = s5_nr1_xd_wide[k][45:22];
            // NR #2
            s5_nr2_dx_wide[k] = $signed(s4_cosh2) * $signed(s5_nr2[k]);
            s5_nr2_dx_q22[k]  = s5_nr2_dx_wide[k][46:22];
            s5_nr2_diff[k]    = TWO_Q22 - s5_nr2_dx_q22[k];
            s5_nr2_xd_wide[k] = $signed(s5_nr2[k]) * $signed(s5_nr2_diff[k]);
            s5_nr2[k+1]       = s5_nr2_xd_wide[k][45:22];
            // NR #3
            s5_nr3_dx_wide[k] = $signed(s4_cosh3) * $signed(s5_nr3[k]);
            s5_nr3_dx_q22[k]  = s5_nr3_dx_wide[k][46:22];
            s5_nr3_diff[k]    = TWO_Q22 - s5_nr3_dx_q22[k];
            s5_nr3_xd_wide[k] = $signed(s5_nr3[k]) * $signed(s5_nr3_diff[k]);
            s5_nr3[k+1]       = s5_nr3_xd_wide[k][45:22];
        end
    end

    // tanh = sinh * (1/cosh) hesapları, hepsi kombinasyonel
    logic signed [49:0]  s5_tanh_f_wide;
    logic signed [49:0]  s5_tanh_g_half_wide;
    logic signed [49:0]  s5_tanh_f_half_wide;
    logic signed [W-1:0] s5_tanh_f_small_c;
    logic signed [W-1:0] s5_tanh_g_half_c;
    logic signed [W-1:0] s5_tanh_f_half_c;

    always_comb begin
        s5_tanh_f_wide      = $signed(s4_sinh1) * $signed(s5_nr1[4]);
        s5_tanh_g_half_wide = $signed(s4_sinh2) * $signed(s5_nr2[4]);
        s5_tanh_f_half_wide = $signed(s4_sinh3) * $signed(s5_nr3[4]);
        s5_tanh_f_small_c   = s5_tanh_f_wide     [44:21];
        s5_tanh_g_half_c    = s5_tanh_g_half_wide[44:21];
        s5_tanh_f_half_c    = s5_tanh_f_half_wide[44:21];
    end

    // Stage 5 output register
    logic signed [W-1:0] s5_tanh_f_small;
    logic signed [W-1:0] s5_tanh_g_half;
    logic signed [W-1:0] s5_tanh_f_half;
    logic signed [W-1:0] s5_zf;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s5_tanh_f_small <= '0;
            s5_tanh_g_half  <= '0;
            s5_tanh_f_half  <= '0;
            s5_zf           <= '0;
        end else begin
            s5_tanh_f_small <= s5_tanh_f_small_c;
            s5_tanh_g_half  <= s5_tanh_g_half_c;
            s5_tanh_f_half  <= s5_tanh_f_half_c;
            s5_zf           <= s4_zf;
        end
    end

    //==========================================================================
    // STAGE 6: Range reduction (NR #4) + MUX + sigmoid + final multiply
    //==========================================================================
    // Range reduction: tanh(z_f) = 2t/(1+t²),  t = tanh(z_f/2) = s5_tanh_f_half

    logic signed [47:0]  s6_tSq_wide;
    logic signed [W-1:0] s6_tSq_q23;
    logic signed [W:0]   s6_denom_q22;
    logic signed [W-1:0] s6_twoT_q23;

    logic signed [W-1:0] s6_nr4 [0:4];
    logic signed [49:0]  s6_nr4_dx_wide [0:3];
    logic signed [W:0]   s6_nr4_dx_q22  [0:3];
    logic signed [W:0]   s6_nr4_diff    [0:3];
    logic signed [49:0]  s6_nr4_xd_wide [0:3];

    logic signed [49:0]  s6_tanh_f_large_wide;
    logic signed [W-1:0] s6_tanh_f_large;
    logic [W-1:0]        s6_zf_abs;
    logic                s6_isLarge;
    logic signed [W-1:0] s6_tanh_f_final;
    logic signed [W:0]   s6_sigm_sum;
    logic signed [W-1:0] s6_sigmoid_g;
    logic signed [47:0]  s6_gated_wide;
    logic signed [W-1:0] s6_y_c;

    always_comb begin
        // Range reduction NR #4
        s6_tSq_wide   = $signed(s5_tanh_f_half) * $signed(s5_tanh_f_half);
        s6_tSq_q23    = s6_tSq_wide[46:23];
        s6_denom_q22  = 25'sh0400000 + ({s6_tSq_q23[W-1], s6_tSq_q23} >>> 1);
        s6_twoT_q23   = s5_tanh_f_half <<< 1;

        s6_nr4[0] = NR_X0;
        for (int k = 0; k < 4; k++) begin
            s6_nr4_dx_wide[k] = $signed(s6_denom_q22) * $signed(s6_nr4[k]);
            s6_nr4_dx_q22[k]  = s6_nr4_dx_wide[k][46:22];
            s6_nr4_diff[k]    = TWO_Q22 - s6_nr4_dx_q22[k];
            s6_nr4_xd_wide[k] = $signed(s6_nr4[k]) * $signed(s6_nr4_diff[k]);
            s6_nr4[k+1]       = s6_nr4_xd_wide[k][45:22];
        end

        s6_tanh_f_large_wide = $signed(s6_twoT_q23) * $signed(s6_nr4[4]);
        s6_tanh_f_large      = s6_tanh_f_large_wide[45:22];

        // MUX: |z_f| > threshold ?
        s6_zf_abs   = s5_zf[W-1] ? (~s5_zf + 1'b1) : s5_zf;
        s6_isLarge  = s6_zf_abs > THRESHOLD_U;
        s6_tanh_f_final = s6_isLarge ? s6_tanh_f_large : s5_tanh_f_small;

        // sigmoid = (tanh_g_half + 1) / 2
        s6_sigm_sum  = {s5_tanh_g_half[W-1], s5_tanh_g_half} + 25'sh0800000;
        s6_sigmoid_g = s6_sigm_sum[24:1];

        // y = tanh(z_f) * sigmoid(z_g)
        s6_gated_wide = $signed(s6_tanh_f_final) * $signed(s6_sigmoid_g);
        s6_y_c        = s6_gated_wide[46:23];
    end

    // Stage 6 output register
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) y_out <= '0;
        else        y_out <= s6_y_c;
    end

    assign out_valid = valid_pipe[5];

endmodule
