"""LMA-EEGNet: Lightweight Multi-scale Attention EEGNet for seizure prediction.

Implements a lightweight EEG classification model with:
- Depthwise separable convolutions (DDS blocks)
- Channel attention mechanism (CAM)
- Multi-scale feature extraction
- Welch power spectral density features

Reference: LMA-EEGNet architecture for efficient EEG analysis.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from EEG_dataset.welch_features import WELCH_NFFT, WELCH_SAMPLE_RATE

class DDSConvBlock(nn.Module):
    def __init__(self, in_channels=16):
        super().__init__()
        self.ddw = nn.Conv1d(in_channels, in_channels, kernel_size=3, padding=2, dilation=2, groups=in_channels)
        self.pw = nn.Conv1d(in_channels, in_channels, kernel_size=1)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(kernel_size=4)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        x = self.ddw(x)
        x = self.relu(self.pw(x))
        x = self.pool(x)
        x = self.dropout(x)
        return x

class CAM(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels // 8),
            nn.ReLU(),
            nn.Linear(channels // 8, channels)
        )

    def forward(self, x):
        avg = F.adaptive_avg_pool1d(x, 1).squeeze(-1)
        maxp = F.adaptive_max_pool1d(x, 1).squeeze(-1)
        attn = torch.sigmoid(self.mlp(avg) + self.mlp(maxp)).unsqueeze(-1)
        return x * attn

class SAM(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv1d(1, 1, kernel_size, padding=kernel_size // 2)

    def forward(self, x):
        attn = torch.sigmoid(self.conv(x.mean(1, keepdim=True)))
        return x * attn

class LMA_EEGNet(nn.Module):
    def __init__(self, in_channels=18, num_classes=2, sample_rate=WELCH_SAMPLE_RATE, welch_nfft=WELCH_NFFT):
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.fs = sample_rate
        self.n_fft = welch_nfft

        # 时域分支
        self.time_init = nn.Sequential(
            nn.Conv1d(in_channels, 16, kernel_size=1),
            nn.ReLU()
        )
        self.time_feat = DDSConvBlock(16)
        self.cam = CAM(16)

        # 频域分支
        self.freq_init = nn.Sequential(
            nn.Conv1d(in_channels, 16, kernel_size=1),
            nn.ReLU()
        )
        self.freq_feat = DDSConvBlock(16)
        self.sam = SAM()

        # 融合 + 分类
        self.fusion_conv = nn.Sequential(
            nn.Conv1d(32, num_classes, kernel_size=1),
            nn.ReLU()
        )
        self.gap = nn.AdaptiveAvgPool1d(1)

    def forward(self, x_time, x_welch=None):
        if x_welch is None or x_welch.shape != (*x_time.shape[:2], self.n_fft // 2 + 1):
            raise ValueError("LMA_EEGNet requires precomputed log-Welch features shaped [batch, channel, frequency]")
        # --- 时域分支 ---
        xt = self.time_init(x_time)
        xt = self.time_feat(xt)
        xt = self.cam(xt)
        xt = F.adaptive_avg_pool1d(xt, 161)  # 调整到统一长度

        # --- 频域分支 ---
        xf = self.freq_init(x_welch)
        xf = self.freq_feat(xf)
        xf = self.sam(xf)
        xf = F.adaptive_avg_pool1d(xf, 161)

        # --- 融合 ---
        x = torch.cat([xt, xf], dim=1)  # [B, 32, 161]
        x = self.fusion_conv(x)        # [B, 2, 161]
        x = self.gap(x).squeeze(-1)    # [B, 2]
        return x,x
