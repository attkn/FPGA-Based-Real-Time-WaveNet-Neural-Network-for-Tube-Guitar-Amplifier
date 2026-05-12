`timescale 1ns / 1ps
//==============================================================================
// input_conv.sv — Audio (1ch) → 16 kanal input convolution
// x[c] = saturate( (audio_in * W[c] + bias[c]) << 1 )
// W, bias yarıya bölünmüş; donanımda <<1 ile geri yükseltilir.
//==============================================================================
module input_conv #(
    parameter int OUT_CH = 16,
    parameter int W      = 24
)(
    input  logic                       clk,
    input  logic                       rst_n,
    input  logic                       start,
    input  logic signed [W-1:0]        audio_in,
    output logic [4:0]                 rom_addr,
    input  logic signed [W-1:0]        rom_data,
    output logic                       done,
    output logic signed [W-1:0]        x_out [0:OUT_CH-1]
);
    typedef enum logic [2:0] {
        S_IDLE, S_READ_W, S_READ_B, S_COMPUTE, S_DONE
    } state_t;
    state_t state, next_state;
    logic [4:0] cnt;
    logic signed [W-1:0] w_buf [0:OUT_CH-1];
    logic signed [W-1:0] b_buf [0:OUT_CH-1];

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) state <= S_IDLE;
        else        state <= next_state;
    end
    always_comb begin
        next_state = state;
        case (state)
            S_IDLE:    if (start)            next_state = S_READ_W;
            S_READ_W:  if (cnt == OUT_CH)    next_state = S_READ_B;
            S_READ_B:  if (cnt == OUT_CH)    next_state = S_COMPUTE;
            S_COMPUTE: next_state = S_DONE;
            S_DONE:    next_state = S_IDLE;
            default:   next_state = S_IDLE;
        endcase
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) cnt <= '0;
        else if (state == S_IDLE && start) cnt <= '0;
        else if (state == S_READ_W) cnt <= (cnt == OUT_CH) ? '0 : cnt + 1'b1;
        else if (state == S_READ_B) cnt <= (cnt == OUT_CH) ? '0 : cnt + 1'b1;
    end

    always_comb begin
        if (state == S_READ_W)      rom_addr = cnt[4:0];
        else if (state == S_READ_B) rom_addr = 5'd16 + cnt[3:0];
        else                        rom_addr = 5'd0;
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (int i = 0; i < OUT_CH; i++) begin
                w_buf[i] <= '0;
                b_buf[i] <= '0;
            end
        end else if (state == S_READ_W && cnt > 0 && cnt <= OUT_CH) begin
            w_buf[cnt - 1'b1] <= rom_data;
        end else if (state == S_READ_B && cnt > 0 && cnt <= OUT_CH) begin
            b_buf[cnt - 1'b1] <= rom_data;
        end
    end

    logic done_q;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            done_q <= 1'b0;
            for (int i = 0; i < OUT_CH; i++) x_out[i] <= '0;
        end else if (state == S_COMPUTE) begin
            for (int c = 0; c < OUT_CH; c++) begin
                automatic logic signed [47:0] prod;
                automatic logic signed [47:0] acc;
                automatic logic signed [W-1:0] q;
                prod = $signed(audio_in) * $signed(w_buf[c]);
                acc  = prod + ($signed({{(W){b_buf[c][W-1]}}, b_buf[c]}) <<< 23);
                if (acc[47] != acc[46])
                    q = acc[47] ? 24'h800000 : 24'h7FFFFF;
                else
                    q = acc[46:23];
                if (q[W-1] != q[W-2])
                    x_out[c] <= q[W-1] ? 24'h800000 : 24'h7FFFFF;
                else
                    x_out[c] <= {q[W-2:0], 1'b0};
            end
            done_q <= 1'b0;
        end else if (state == S_DONE) begin
            done_q <= 1'b1;
        end else begin
            done_q <= 1'b0;
        end
    end
    assign done = done_q;
endmodule
