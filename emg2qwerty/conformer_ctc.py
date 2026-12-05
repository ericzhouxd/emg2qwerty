"""Bounded-context Conformer for Eric Zhou's emg2qwerty fork."""

import torch
from torch import nn
from torchaudio.models import Conformer

from emg2qwerty.charset import charset
from emg2qwerty.data import LabelData
from emg2qwerty.lightning import CTCModule
from emg2qwerty.modules import MultiBandRotationInvariantMLP, SpectrogramNorm


class ConformerCTCModule(CTCModule):
    def __init__(self, optimizer, lr_scheduler, decoder, width=208, layers=4,
                 heads=4, ff_dim=1040, kernel=15, core=128, context=32):
        super().__init__(decoder=decoder)
        self.save_hyperparameters()
        self.front = nn.Sequential(
            SpectrogramNorm(channels=32),
            MultiBandRotationInvariantMLP(528, [384], num_bands=2),
            nn.Flatten(start_dim=2),
            nn.LayerNorm(768),
            nn.Linear(768, width),
        )
        self.encoder = Conformer(width, heads, ff_dim, layers, kernel, dropout=0.0)
        self.readout = nn.Linear(width, charset().num_classes)

    def _encode(self, features):
        """Process overlapping windows, emitting every original frame once."""
        core, context = self.hparams.core, self.hparams.context
        total, batch, _ = features.shape
        outputs = []
        for start in range(0, total, core):
            left = max(0, start - context)
            end = min(total, start + core)
            window = features[left:end + context].transpose(0, 1)
            lengths = torch.full((batch,), window.size(1), dtype=torch.long,
                                 device=window.device)
            encoded, _ = self.encoder(window, lengths)
            center = encoded[:, start - left:end - left]
            outputs.append(self.readout(center).transpose(0, 1))
        return torch.cat(outputs).log_softmax(dim=-1)

    def forward(self, inputs):
        # Evaluation BN uses frozen statistics, so the framewise front end
        # can also run in pieces during long whole-session evaluation.
        if self.training:
            features = self.front(inputs)
        else:
            features = torch.cat([self.front(part) for part in inputs.split(512)])
        return self._encode(features)

    def _step(self, phase, batch, *args, **kwargs):
        # Exclude collate padding from attention and convolution, including
        # session-edge windows. CTC expects one padded time-major batch.
        lengths = batch["input_lengths"]
        inputs = batch["inputs"]
        groups = []
        indices = []
        for length in lengths.unique().tolist():
            rows = torch.where(lengths == length)[0]
            outputs = self(inputs[:length].index_select(1, rows))
            groups.extend(outputs.unbind(1))
            indices.extend(rows.tolist())
        ordered = [output for _, output in sorted(zip(indices, groups), key=lambda v: v[0])]
        emissions = nn.utils.rnn.pad_sequence(ordered)
        targets = batch["targets"]
        target_lengths = batch["target_lengths"]
        loss = self.ctc_loss(emissions, targets.T, lengths, target_lengths)
        predictions = self.decoder.decode_batch(
            emissions=emissions.detach().cpu().numpy(),
            emission_lengths=lengths.cpu().numpy(),
        )
        metrics = self.metrics[f"{phase}_metrics"]
        targets = targets.cpu().numpy()
        for i, size in enumerate(target_lengths.tolist()):
            metrics.update(prediction=predictions[i],
                           target=LabelData.from_labels(targets[:size, i]))
        self.log(f"{phase}/loss", loss, batch_size=len(predictions), sync_dist=True)
        return loss
