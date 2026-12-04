"""Dual-branch EEG classifier with time-domain and STFT encoders."""

from collections import OrderedDict

import torch
from torch import nn
from torch.nn import functional as F


class ResidualBlock1d(nn.Module):
    """1D residual block with group norm and ELU activation."""

    def __init__(self, channels, kernel_size=3, dilation=1, reduction=2):
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2
        hidden = max(channels // reduction, 4)
        self.net = nn.Sequential(
            nn.GroupNorm(4 if channels >= 4 else 1, channels),
            nn.ELU(),
            nn.Conv1d(channels, hidden, kernel_size, padding=padding, dilation=dilation, bias=False),
            nn.GroupNorm(max(1, hidden // 2), hidden),
            nn.ELU(),
            nn.Conv1d(hidden, channels, kernel_size, padding=padding, dilation=dilation, bias=False),
        )

    def forward(self, x):
        return x + self.net(x)


class DeeperTimeUNet(nn.Module):
    """4-layer time U-Net with residual blocks for richer temporal features.

    Architecture:
    - Encoding: enc1 (31 kernel) -> enc2 (7 kernel, dilation 4) -> enc3 (5 kernel, dilation 16)
                -> enc4 (3 kernel, dilation 4) -> bottleneck pool
    - Decoding: up4, dec4 -> up3, dec3 -> up2, dec2 -> up1, dec1
    - All levels use residual blocks for gradient flow
    - Skip connections preserve spatial information
    """

    def __init__(self, channels, width):
        super().__init__()
        self.channels = channels
        self.width = width

        # Encoder: progressively increase channels, use dilations for wider receptive field
        self.enc1 = nn.Sequential(
            nn.Conv1d(channels, width, 31, padding=15, bias=False),
            nn.GroupNorm(max(1, next(g for g in (8, 4, 2, 1) if width % g == 0)), width),
            nn.ELU(),
        )
        self.pool1 = nn.MaxPool1d(2)

        self.enc2 = nn.Sequential(
            nn.Conv1d(width, width * 2, 7, padding=12, dilation=4, bias=False),
            nn.GroupNorm(4, width * 2),
            nn.ELU(),
        )
        self.pool2 = nn.MaxPool1d(2)

        self.enc3 = nn.Sequential(
            nn.Conv1d(width * 2, width * 4, 5, padding=32, dilation=16, bias=False),
            nn.GroupNorm(4, width * 4),
            nn.ELU(),
        )
        self.pool3 = nn.MaxPool1d(2)

        # 4th level
        self.enc4 = nn.Sequential(
            nn.Conv1d(width * 4, width * 8, 3, padding=4, dilation=4, bias=False),
            nn.GroupNorm(4, width * 8),
            nn.ELU(),
        )
        self.pool4 = nn.MaxPool1d(2)

        # Decoder: upsample and concatenate with skip connections
        self.up4 = nn.ConvTranspose1d(width * 8, width * 4, 2, stride=2, bias=False)
        self.dec4 = nn.Sequential(
            nn.Conv1d(width * 4 + width * 8, width * 4, 3, padding=1, bias=False),
            nn.GroupNorm(4, width * 4),
            nn.ELU(),
        )

        self.up3 = nn.ConvTranspose1d(width * 4, width * 2, 2, stride=2, bias=False)
        self.dec3 = nn.Sequential(
            nn.Conv1d(width * 2 + width * 4, width * 2, 3, padding=1, bias=False),
            nn.GroupNorm(4, width * 2),
            nn.ELU(),
        )

        self.up2 = nn.ConvTranspose1d(width * 2, width, 2, stride=2, bias=False)
        self.dec2 = nn.Sequential(
            nn.Conv1d(width + width * 2, width, 3, padding=1, bias=False),
            nn.GroupNorm(max(1, width // 2) if width % 2 == 0 else 1, width),
            nn.ELU(),
        )

        self.up1 = nn.ConvTranspose1d(width, channels, 2, stride=2, bias=False)
        # dec1 output is channels (e.g., 18 electrodes), use divisor that works for 18
        self.dec1 = nn.Sequential(
            nn.Conv1d(channels + width, channels, 3, padding=1, bias=False),
            nn.GroupNorm(max(1, next(g for g in (9, 6, 3, 2, 1) if channels % g == 0)), channels),
            nn.ELU(),
        )

        # Residual blocks at each level for gradient flow
        self.res1 = ResidualBlock1d(width)
        self.res2 = ResidualBlock1d(width * 2)
        self.res3 = ResidualBlock1d(width * 4)
        self.res4 = ResidualBlock1d(width * 8)

        self.initialize()

    def initialize(self):
        """Xavier initialization for conv weights."""
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.ConvTranspose1d)):
                nn.init.xavier_uniform_(m.weight)

    def forward(self, x):
        """4-layer U-Net forward pass with residual blocks and skip connections."""
        # Encoding with residual blocks
        x1 = self.res1(self.enc1(x))
        x2 = self.res2(self.enc2(self.pool1(x1)))
        x3 = self.res3(self.enc3(self.pool2(x2)))
        x4 = self.res4(self.enc4(self.pool3(x3)))

        # Bottleneck
        bottleneck = self.pool4(x4)  # [B, width*8, L/16]

        # Decoding with skip connections and interpolation
        d4 = self.up4(bottleneck)  # [B, width*4, L/8]
        d4 = F.interpolate(d4, size=x4.shape[-1], mode="linear", align_corners=False)
        d4 = self.dec4(torch.cat((d4, x4), dim=1))  # [B, width*4, L/8]

        d3 = self.up3(d4)  # [B, width*2, L/4]
        d3 = F.interpolate(d3, size=x3.shape[-1], mode="linear", align_corners=False)
        d3 = self.dec3(torch.cat((d3, x3), dim=1))  # [B, width*2, L/4]

        d2 = self.up2(d3)  # [B, width, L/2]
        d2 = F.interpolate(d2, size=x2.shape[-1], mode="linear", align_corners=False)
        d2 = self.dec2(torch.cat((d2, x2), dim=1))  # [B, width, L/2]

        d1 = self.up1(d2)  # [B, channels, L]
        d1 = F.interpolate(d1, size=x1.shape[-1], mode="linear", align_corners=False)
        return self.dec1(torch.cat((d1, x1), dim=1))


class FrequencyUnetBranch(nn.Module):
    def __init__(self, in_chan, base_channels=256):
        super(FrequencyUnetBranch, self).__init__()

        # Encoder
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_chan, base_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_channels),
            nn.ELU()
        )
        self.pool1 = nn.MaxPool2d(2)

        self.enc2 = nn.Sequential(
            nn.Conv2d(base_channels, base_channels * 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_channels * 2),
            nn.ELU()
        )
        self.pool2 = nn.MaxPool2d(2)

        self.enc3 = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels * 4, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_channels * 4),
            nn.ELU()
        )
        self.pool3 = nn.MaxPool2d(2)

        # Decoder
        self.up3 = nn.ConvTranspose2d(base_channels * 4, base_channels * 2, kernel_size=2, stride=2)
        self.dec3 = nn.Sequential(
            nn.Conv2d(base_channels * 6, base_channels * 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_channels * 2),
            nn.ELU()
        )

        self.up2 = nn.ConvTranspose2d(base_channels * 2, base_channels, kernel_size=2, stride=2)
        self.dec2 = nn.Sequential(
            nn.Conv2d(base_channels * 3, base_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_channels),
            nn.ELU()
        )

        self.up1 = nn.ConvTranspose2d(base_channels, in_chan, kernel_size=2, stride=2)
        self.dec1 = nn.Sequential(
            nn.Conv2d(in_chan + base_channels, in_chan, kernel_size=3, padding=1),
            nn.BatchNorm2d(in_chan),
            nn.ELU()
        )

        self.initialize()

    def forward(self, x):
        # Encoder
        x1 = self.enc1(x)         # (B, base, H, W)
        x2 = self.enc2(self.pool1(x1))  # (B, base*2, H/2, W/2)
        x3 = self.enc3(self.pool2(x2))  # (B, base*4, H/4, W/4)
        x_middle = self.pool3(x3)       # (B, base*4, H/8, W/8)

        # Decoder
        d3 = self.up3(x_middle)               # (B, base*2, H/4, W/4)
        if d3.shape[2:] != x3.shape[2:]:
            d3 = F.interpolate(d3, size=x3.shape[2:], mode='bilinear', align_corners=False)
        d3 = self.dec3(torch.cat([d3, x3], dim=1))  # concat with x3

        d2 = self.up2(d3)                     # (B, base, H/2, W/2)
        if d2.shape[2:] != x2.shape[2:]:
            d2 = F.interpolate(d2, size=x2.shape[2:], mode='bilinear', align_corners=False)
        d2 = self.dec2(torch.cat([d2, x2], dim=1))  # concat with x2

        d1 = self.up1(d2)  # (B, in_chan, H, W)
        if d1.shape[2:] != x1.shape[2:]:
            d1 = F.interpolate(d1, size=x1.shape[2:], mode='bilinear', align_corners=False)
        d1 = self.dec1(torch.cat([d1, x1], dim=1))  # concat with x1

        return d1

    def initialize(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)


def _group_norms(module):
    for name, child in list(module.named_children()):
        if isinstance(child, (nn.BatchNorm1d, nn.BatchNorm2d)):
            channels = child.num_features
            groups = next(g for g in (8, 4, 2, 1) if channels % g == 0)
            setattr(module, name, nn.GroupNorm(groups, channels))
        else:
            _group_norms(child)


class ChannelAttentionModule(nn.Module):
    """Channel Attention Module (CAM) from LMA_EEGNet.

    Learns "which channels (electrodes/frequency bands) are important" via:
    1. Global pooling (avg + max) to summarize each channel
    2. Shared MLP to compute channel weights
    3. Sigmoid activation for soft gating

    Key design: avg captures overall activation, max captures transient spikes.
    """

    def __init__(self, channels, reduction=8):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels)
        )

    def forward(self, x):
        """x: [B, C, *spatial_dims] → [B, C, *spatial_dims]"""
        # Flatten all spatial dimensions for pooling
        spatial_dims = x.shape[2:]
        x_flat = x.flatten(2)  # [B, C, N] where N = product of spatial dims

        # Dual pooling: average (overall) + max (transient peaks)
        avg_pool = x_flat.mean(dim=2)  # [B, C]
        max_pool = x_flat.max(dim=2)[0]  # [B, C]

        # Shared MLP processes both statistics
        avg_weight = self.mlp(avg_pool)  # [B, C]
        max_weight = self.mlp(max_pool)  # [B, C]

        # Combine and normalize to [0, 1]
        attn = torch.sigmoid(avg_weight + max_weight)  # [B, C]

        # Reshape and apply: [B, C, 1, 1, ...] * [B, C, H, W, ...]
        return x * attn.view(x.shape[0], x.shape[1], *([1] * len(spatial_dims)))


class SpatialAttentionModule(nn.Module):
    """Spatial attention over the time bins after channel attention."""

    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv1d = nn.Conv1d(1, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x):
        spatial = x.mean(dim=1, keepdim=True)
        return x * self.conv1d(spatial).sigmoid()


class FusionChannelGate(nn.Module):
    """Generate one scale per learned channel and window, shared across time bins."""

    def __init__(self, channels):
        super().__init__()
        hidden = max(1, channels // 8)
        self.reduce = nn.Linear(channels, hidden)
        self.activation = nn.ReLU()
        self.expand = nn.Linear(hidden, channels)
        # 2 * sigmoid(0) = 1, so fusion starts with the original features.
        nn.init.zeros_(self.expand.weight)
        nn.init.zeros_(self.expand.bias)

    def forward(self, features):
        summary = features.mean(dim=-1)
        logits = self.expand(self.activation(self.reduce(summary)))
        scales = 2 * logits.sigmoid()
        return features * scales.unsqueeze(-1)


class Dual_Branch_Net(nn.Module):
    """Fuse time-domain and STFT features with channel gating."""

    def __init__(self, in_chan, base_channels=16):
        super().__init__()
        self.in_chan = in_chan
        self.base_channels = base_channels
        self.time_branch = DeeperTimeUNet(in_chan, base_channels)

        self.freq_branch = FrequencyUnetBranch(in_chan, base_channels)
        _group_norms(self.freq_branch)
        self.freq_projection = nn.Conv2d(in_chan, base_channels * 4, 1, bias=False)

        self.time_pool = nn.Sequential(
            nn.Conv1d(in_chan * 2, base_channels * 4, 7, padding=3, bias=False),
            nn.GroupNorm(4, base_channels * 4),
            nn.ELU(),
        )
        self.time_cam = ChannelAttentionModule(base_channels * 4, reduction=4)
        self.time_sam = SpatialAttentionModule(kernel_size=7)

        self.freq_cam = ChannelAttentionModule(base_channels * 4, reduction=4)

        fusion_channels = base_channels * 8
        self.fusion = nn.Sequential(
            nn.Conv1d(fusion_channels, base_channels * 8, 3, padding=1, bias=False),
            nn.GroupNorm(4, base_channels * 8),
            nn.ELU(),
            nn.Conv1d(base_channels * 8, base_channels * 8, 3, padding=1, bias=False),
            nn.GroupNorm(4, base_channels * 8),
            nn.ELU(),
        )

        amplitude_channels = 2 * in_chan
        self.head = nn.Sequential(
            nn.Linear(base_channels * 8 + amplitude_channels, 128),
            nn.ELU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
        )

        self.time_head = nn.Sequential(
            nn.Linear(in_chan * 4, 64),
            nn.ELU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )
        self.freq_head = nn.Sequential(
            nn.Linear(base_channels * 4 * 6, 64),
            nn.ELU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

        self.register_buffer("_architecture_version", torch.tensor(8, dtype=torch.int64))
        self._initialize_weights()
        layers = OrderedDict([("channel_gate", FusionChannelGate(fusion_channels))])
        layers.update(self.fusion.named_children())
        self.fusion = nn.Sequential(layers)

    def _initialize_weights(self):
        """Xavier init for conv/linear layers."""
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.ConvTranspose1d)):
                nn.init.xavier_uniform_(m.weight)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, raw=None, stft=None):
        """Return positive-class probabilities and features for evaluation."""
        logits, _, features = self.forward_logits(raw, stft)
        return logits.sigmoid(), features

    def _time_features(self, raw, steps):
        centered = raw - raw.mean(dim=-1, keepdim=True)

        # Quantile normalization for amplitude robustness
        flat = centered.reshape(-1)
        q_low = torch.quantile(flat, 0.05)
        q_high = torch.quantile(flat, 0.95)
        q_range = q_high - q_low + 1e-8
        normalized = ((centered - q_low) / q_range).clamp(-2.0, 2.0)

        rms = centered.square().mean(dim=-1, keepdim=True).clamp_min(1e-6).sqrt()
        amplitude = torch.cat((torch.log1p(rms.squeeze(-1)),
                               torch.log1p(centered.diff(dim=-1).abs().mean(dim=-1))), dim=1)

        # === Time branch with decoupled attention ===
        time = self.time_branch(normalized)  # [B, in_chan, T]

        # Pool the temporal features into the fusion time bins.
        time_mean = F.adaptive_avg_pool1d(time, steps)
        time_var = (F.adaptive_avg_pool1d(time.square(), steps) - time_mean.square()).clamp_min(1e-6)
        time_bins = self.time_pool(torch.cat((time_mean, time_var.log()), dim=1))  # [B, base*4, S]

        time_bins = self.time_sam(self.time_cam(time_bins))
        return time, time_bins, amplitude

    def _frequency_features(self, stft):
        freq_mean = stft.mean(dim=(1, 2, 3), keepdim=True)
        freq_std = stft.var(dim=(1, 2, 3), keepdim=True, unbiased=False).clamp_min(1e-6).sqrt()
        freq = self.freq_branch(((stft - freq_mean) / freq_std).clamp(-8, 8))

        return self.freq_cam(self.freq_projection(freq))  # [B, base*4, F, S]

    def forward_logits(self, raw=None, stft=None, *, include_auxiliary=True):
        if raw is not None and raw.ndim == 4 and raw.shape[1] == 1:
            raw = raw.squeeze(1)
        if raw is None or raw.ndim != 3 or raw.shape[1] != self.in_chan or raw.shape[-1] < 16:
            raise ValueError("Expected EEG [B,C,T] with the configured channels and T >= 16")
        if stft is not None and stft.ndim == 5 and stft.shape[1] == 1:
            stft = stft.squeeze(1)
        if stft is None or stft.ndim != 4 or stft.shape[1] != self.in_chan or min(stft.shape[-2:]) < 8:
            raise ValueError("Expected offline STFT [B,C,F,S] with the configured channels and F,S >= 8")
        if raw.shape[:2] != stft.shape[:2]:
            raise ValueError("EEG and STFT batch sizes and channels must match")

        steps = stft.shape[-1]
        time, time_bins, amplitude = self._time_features(raw.float(), steps)
        freq = self._frequency_features(stft.float())
        freq_bins = F.adaptive_avg_pool2d(freq, (1, steps)).squeeze(2)
        fused = self.fusion(torch.cat((time_bins, freq_bins), dim=1))
        features = torch.cat((F.adaptive_avg_pool1d(fused, 1).squeeze(-1), amplitude), dim=1)
        logits = self.head(features)

        auxiliary = []
        if include_auxiliary:
            time_summary = torch.cat((time.mean(dim=-1),
                                      time.var(dim=-1, unbiased=False).clamp_min(1e-6).log(),
                                      amplitude), dim=1)
            auxiliary.append(self.time_head(time_summary))
            freq_summary = F.adaptive_avg_pool2d(freq, (6, 1)).flatten(1)
            auxiliary.append(self.freq_head(freq_summary))

        return logits, tuple(auxiliary), features
