import torch
import torch.nn as nn


class CausalDilatedConv1d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int):
        super().__init__()
        self.left_padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.nn.functional.pad(x, (self.left_padding, 0))
        return self.conv(x)


class TemporalMemoryResidualBlock(nn.Module):
    """
    Paper-inspired block:
    causal dilated conv -> ReLU -> LayerNorm -> RNN -> LayerNorm
    residual fusion uses concat + 1x1 conv to match the figure.
    """

    def __init__(
        self,
        channels: int,
        kernel_size: int,
        dilation: int,
        rnn_type: str = "lstm",
        rnn_layers: int = 1,
        dropout: float = 0.0,
    ):
        super().__init__()
        rnn_type = rnn_type.lower()
        if rnn_type not in {"gru", "lstm", "rnn"}:
            raise ValueError(f"Unsupported rnn_type: {rnn_type}")

        self.dilated_conv = CausalDilatedConv1d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=kernel_size,
            dilation=dilation,
        )
        self.relu = nn.ReLU()
        self.pre_rnn_norm = nn.LayerNorm(channels)

        rnn_cls = {"gru": nn.GRU, "lstm": nn.LSTM, "rnn": nn.RNN}[rnn_type]
        self.rnn = rnn_cls(
            input_size=channels,
            hidden_size=channels,
            num_layers=rnn_layers,
            batch_first=True,
            dropout=dropout if rnn_layers > 1 else 0.0,
        )
        self.post_rnn_norm = nn.LayerNorm(channels)

        self.residual_proj = nn.Conv1d(
            in_channels=channels * 2,
            out_channels=channels,
            kernel_size=1,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, seq_len, channels]
        residual = x

        y = x.transpose(1, 2)
        y = self.dilated_conv(y)
        y = y.transpose(1, 2)

        y = self.relu(y)
        y = self.pre_rnn_norm(y)
        y, _ = self.rnn(y)
        y = self.post_rnn_norm(y)

        fused = torch.cat([residual, y], dim=-1).transpose(1, 2)
        fused = self.residual_proj(fused).transpose(1, 2)
        return fused
