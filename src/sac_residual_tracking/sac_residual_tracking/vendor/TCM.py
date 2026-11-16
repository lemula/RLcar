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


class DeepLearningEnhancedMPCNet(nn.Module):
    """
    Network derived from the paper figure supplied by the user.

    Structure:
    input projection -> 3 temporal memory residual blocks (d=1,2,4, k=3)
    -> dense -> output
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        prediction_horizon: int = 1,
        hidden_dim: int = 64,
        kernel_size: int = 3,
        dilations=(1, 2, 4),
        rnn_type: str = "gru",
        rnn_layers: int = 1,
        dropout: float = 0.1,
        use_last_timestep: bool = True,
    ):
        super().__init__()
        self.use_last_timestep = use_last_timestep
        self.output_dim = output_dim
        self.prediction_horizon = prediction_horizon

        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.blocks = nn.ModuleList(
            [
                TemporalMemoryResidualBlock(
                    channels=hidden_dim,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    rnn_type=rnn_type,
                    rnn_layers=rnn_layers,
                    dropout=dropout,
                )
                for dilation in dilations
            ]
        )
        self.head = nn.Linear(hidden_dim, output_dim * prediction_horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, seq_len, input_dim]
        x = self.input_proj(x)
        for block in self.blocks:
            x = block(x)

        if self.use_last_timestep:
            x = x[:, -1, :]
            x = self.head(x).reshape(x.size(0), self.prediction_horizon, self.output_dim)
            return x

        x = self.head(x)
        return x.reshape(x.size(0), x.size(1), self.prediction_horizon, self.output_dim)


def build_paper_network(
    input_dim: int,
    output_dim: int,
    prediction_horizon: int = 1,
    hidden_dim: int = 64,
    rnn_type: str = "gru",
) -> DeepLearningEnhancedMPCNet:
    return DeepLearningEnhancedMPCNet(
        input_dim=input_dim,
        output_dim=output_dim,
        prediction_horizon=prediction_horizon,
        hidden_dim=hidden_dim,
        kernel_size=3,
        dilations=(1, 2, 4),
        rnn_type=rnn_type,
    )


if __name__ == "__main__":
    model = build_paper_network(input_dim=6, output_dim=4, prediction_horizon=10, hidden_dim=32)
    x = torch.randn(4, 20, 6)
    y = model(x)
    print("input shape :", tuple(x.shape))
    print("output shape:", tuple(y.shape))
