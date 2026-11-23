
import torch
import torch.nn as nn

from torch.nn.utils.rnn import (
    pack_padded_sequence,
    pad_packed_sequence,
)


class CRNN(nn.Module):
    """
    Convolutional Recurrent Neural Network.

    Architecture:
        CNN -> BiLSTM -> Linear

    Input:
        images: [B, 1, 64, W]

    Output:
        logits: [B, T, num_classes]

    Index 0 is reserved for CTC blank.
    """

    def __init__(
        self,
        num_classes: int,
        hidden_size: int = 256,
        lstm_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()

        if num_classes < 2:
            raise ValueError(
                "num_classes minimal 2, termasuk CTC blank."
            )

        # =========================================
        # CNN FEATURE EXTRACTOR
        # =========================================

        self.cnn = nn.Sequential(
            # Block 1: 1 -> 64
            nn.Conv2d(
                1, 64,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # Block 2: 64 -> 128
            nn.Conv2d(
                64, 128,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # Block 3: 128 -> 256
            nn.Conv2d(
                128, 256,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                256, 256,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            nn.MaxPool2d(
                kernel_size=(2, 1),
                stride=(2, 1)
            ),

            # Block 4: 256 -> 512
            nn.Conv2d(
                256, 512,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                512, 512,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),

            nn.MaxPool2d(
                kernel_size=(2, 1),
                stride=(2, 1)
            ),
        )

        # =========================================
        # BIDIRECTIONAL LSTM
        # =========================================

        self.lstm = nn.LSTM(
            input_size=512,
            hidden_size=hidden_size,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=(
                dropout if lstm_layers > 1 else 0.0
            ),
        )

        self.dropout = nn.Dropout(dropout)

        # =========================================
        # CHARACTER CLASSIFIER
        # =========================================

        self.classifier = nn.Linear(
            hidden_size * 2,
            num_classes
        )

        self.num_classes = num_classes
        self.hidden_size = hidden_size
        self.lstm_layers = lstm_layers

    # =============================================
    # FORWARD
    # =============================================

    def forward(
        self,
        images: torch.Tensor,
        input_widths: torch.Tensor = None,
    ) -> torch.Tensor:

        if images.ndim != 4:
            raise ValueError(
                "Input harus berbentuk [B, C, H, W]."
            )

        if images.shape[1] != 1:
            raise ValueError(
                "CRNN mengharapkan gambar grayscale (1 channel)."
            )

        # 1. CNN feature extraction
        features = self.cnn(images)

        # [B, 512, H, W] -> [B, 512, W]
        features = features.mean(dim=2)

        # [B, 512, W] -> [B, W, 512]
        sequence = features.permute(
            0, 2, 1
        ).contiguous()

        # 2. Calculate valid timestep lengths
        if input_widths is not None:

            time_lengths = torch.div(
                input_widths,
                4,
                rounding_mode="floor"
            )

            time_lengths = time_lengths.clamp(
                min=1,
                max=sequence.size(1)
            )

            # 3. Pack variable-width sequences
            packed = pack_padded_sequence(
                sequence,
                time_lengths.cpu(),
                batch_first=True,
                enforce_sorted=False
            )

            packed_output, _ = self.lstm(packed)

            sequence, _ = pad_packed_sequence(
                packed_output,
                batch_first=True,
                total_length=sequence.size(1)
            )

        else:
            sequence, _ = self.lstm(sequence)

        # 4. Dropout
        sequence = self.dropout(sequence)

        # 5. Character classification
        logits = self.classifier(sequence)

        return logits

    # =============================================
    # PARAMETER COUNT
    # =============================================

    def count_parameters(self):

        total = sum(
            parameter.numel()
            for parameter in self.parameters()
        )

        trainable = sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )

        return {
            "total": total,
            "trainable": trainable,
        }