import torch
from torch import nn
from emg2qwerty.charset import charset
from emg2qwerty.lightning import CTCModule
from emg2qwerty.modules import SpectrogramNorm, MultiBandRotationInvariantMLP
from emg2qwerty.conformer_ctc import ConformerCTCModule


class ResidualBlock(nn.Module):
    def __init__(self, width, dilation, dropout):
        super().__init__()
        self.convs = nn.ModuleList(nn.Conv1d(width, width, 3, padding=dilation, dilation=dilation) for _ in range(2))
        self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in range(2))
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        residual = x
        for conv, norm in zip(self.convs, self.norms):
            x = conv(x.transpose(1, 2)).transpose(1, 2)
            x = self.dropout(self.activation(norm(x)))
        return x + residual


class TemporalConvCTC(CTCModule):
    # Reuse the project's length-grouped CTC loss, decoder and metrics.
    _step = ConformerCTCModule._step

    def __init__(self, optimizer, lr_scheduler, decoder, dilations, width=256, dropout=0.1):
        super().__init__(decoder=decoder)
        self.save_hyperparameters()
        self.front = nn.Sequential(SpectrogramNorm(channels=32), MultiBandRotationInvariantMLP(528, [384], num_bands=2), nn.Flatten(start_dim=2), nn.LayerNorm(768), nn.Linear(768, width))
        self.blocks = nn.Sequential(*(ResidualBlock(width, d, dropout) for d in dilations))
        self.readout = nn.Linear(width, charset().num_classes)
        self.radius = 2 * sum(dilations)

    def encode(self, inputs):
        features = self.front(inputs).transpose(0, 1)
        return self.readout(self.blocks(features)).transpose(0, 1).log_softmax(-1)

    def forward(self, inputs):
        if self.training or len(inputs) <= 1024:
            return self.encode(inputs)
        pieces = []
        for start in range(0, len(inputs), 1024):
            end = min(start + 1024, len(inputs))
            left = max(0, start - self.radius)
            chunk = self.encode(inputs[left:end + self.radius])
            pieces.append(chunk[start-left:end-left])
        return torch.cat(pieces)
