import torch
from torch import nn


class SqueezeExcitation(nn.Module):
    def __init__(self, channels: int, squeezed_channels: int):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.reduce = nn.Conv2d(channels, squeezed_channels, 1)
        self.activation = nn.SiLU(inplace=True)
        self.expand = nn.Conv2d(squeezed_channels, channels, 1)
        self.gate = nn.Sigmoid()

    def forward(self, x):
        scale = self.pool(x)
        scale = self.expand(self.activation(self.reduce(scale)))
        return x * self.gate(scale)


class MBConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, expand_ratio: int,
                 kernel_size: int, stride: int, se_ratio: float = 0.25,
                 stochastic_depth_prob: float = 0.0):
        super().__init__()
        expanded_channels = in_channels * expand_ratio
        layers = []
        if expand_ratio != 1:
            layers.extend([
                nn.Conv2d(in_channels, expanded_channels, 1, bias=False),
                nn.BatchNorm2d(expanded_channels),
                nn.SiLU(inplace=True),
            ])
        layers.extend([
            nn.Conv2d(
                expanded_channels, expanded_channels, kernel_size,
                stride=stride, padding=kernel_size // 2,
                groups=expanded_channels, bias=False,
            ),
            nn.BatchNorm2d(expanded_channels),
            nn.SiLU(inplace=True),
            SqueezeExcitation(
                expanded_channels, max(1, int(in_channels * se_ratio))
            ),
            nn.Conv2d(expanded_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        ])
        self.block = nn.Sequential(*layers)
        self.use_residual = stride == 1 and in_channels == out_channels
        self.stochastic_depth_prob = stochastic_depth_prob

    def forward(self, x):
        result = self.block(x)
        if not self.use_residual:
            return result
        if self.training and self.stochastic_depth_prob > 0:
            keep_probability = 1.0 - self.stochastic_depth_prob
            random_tensor = keep_probability + torch.rand(
                (x.shape[0], 1, 1, 1),
                dtype=x.dtype,
                device=x.device,
            )
            result = result * random_tensor.floor()
            result = result / keep_probability
        return x + result


class EfficientNetB0(nn.Module):
    """EfficientNet-B0 feature extractor with a configurable classifier."""

    def __init__(self, num_classes: int):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
        )
        settings = [
            # expansion, channels, repeats, kernel, stride
            (1, 16, 1, 3, 1),
            (6, 24, 2, 3, 2),
            (6, 40, 2, 5, 2),
            (6, 80, 3, 3, 2),
            (6, 112, 3, 5, 1),
            (6, 192, 4, 5, 2),
            (6, 320, 1, 3, 1),
        ]
        blocks = []
        in_channels = 32
        block_count = sum(repeats for _, _, repeats, _, _ in settings)
        block_index = 0
        for expansion, channels, repeats, kernel, first_stride in settings:
            for index in range(repeats):
                stride = first_stride if index == 0 else 1
                stochastic_depth_prob = (
                    0.2 * block_index / max(1, block_count)
                )
                blocks.append(
                    MBConvBlock(
                        in_channels, channels, expansion, kernel, stride,
                        stochastic_depth_prob=stochastic_depth_prob,
                    )
                )
                in_channels = channels
                block_index += 1
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Sequential(
            nn.Conv2d(in_channels, 1280, 1, bias=False),
            nn.BatchNorm2d(1280),
            nn.SiLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(0.2)
        self.classifier = nn.Linear(1280, num_classes)

    def forward(self, x):
        x = self.head(self.blocks(self.stem(x)))
        x = self.pool(x).flatten(1)
        return self.classifier(self.dropout(x))
