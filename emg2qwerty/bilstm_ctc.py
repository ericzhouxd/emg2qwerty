from __future__ import annotations
import torch
from torch import nn
from omegaconf import DictConfig
from emg2qwerty.lightning import CTCModule, charset, SpectrogramNorm, MultiBandRotationInvariantMLP

class LSTMEncoder(nn.Module):
    """LSTM over time. If ``input_norm`` is True, a LayerNorm over the feature
    dim is applied first, keeping LSTM gate pre-activations out of the
    saturated range of sigmoid/tanh (see experiments/01-gru).
    If ``bidirectional`` is True, a second LSTM reads the window backwards and
    the outputs are concatenated, so ``out_features == 2 * hidden_size``.
    ``num_layers`` stacks LSTMs; ``dropout`` is applied between stacked layers
    only (PyTorch semantics), so it has no effect when ``num_layers == 1``."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        input_norm: bool = False,
        bidirectional: bool = False,
        num_layers: int = 1,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.input_norm = nn.LayerNorm(input_size) if input_norm else nn.Identity()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            bidirectional=bidirectional,
            num_layers=num_layers,
            dropout=dropout,
        )
        self.out_features = hidden_size * (2 if bidirectional else 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        outputs, final_state = self.lstm(self.input_norm(inputs))
        return outputs

class LSTMCTCModule(CTCModule):
    NUM_BANDS: ClassVar[int] = 2
    ELECTRODE_CHANNELS: ClassVar[int] = 16

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        hidden_size: int,
        optimizer: DictConfig,
        lr_scheduler: DictConfig,
        decoder: DictConfig,
        input_norm: bool = False,
        bidirectional: bool = False,
        num_layers: int = 1,
        dropout: float = 0.0,
    ) -> None:
        super().__init__(decoder=decoder)
        self.save_hyperparameters()

        num_features = self.NUM_BANDS * mlp_features[-1]
        encoder = LSTMEncoder(
            input_size=num_features,
            hidden_size=hidden_size,
            input_norm=input_norm,
            bidirectional=bidirectional,
            num_layers=num_layers,
            dropout=dropout,
        )

        # Model
        # inputs: (T, N, bands=2, electrode_channels=16, freq)
        self.model = nn.Sequential(
            # (T, N, bands=2, C=16, freq)
            SpectrogramNorm(channels=self.NUM_BANDS * self.ELECTRODE_CHANNELS),
            # (T, N, bands=2, mlp_features[-1])
            MultiBandRotationInvariantMLP(
                in_features=in_features,
                mlp_features=mlp_features,
                num_bands=self.NUM_BANDS,
            ),
            # (T, N, num_features)
            nn.Flatten(start_dim=2),
            # (T, N, encoder.out_features)
            encoder,
            # (T, N, num_classes)
            nn.Linear(encoder.out_features, charset().num_classes),
            nn.LogSoftmax(dim=-1),
        )
