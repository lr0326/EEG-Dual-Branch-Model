"""Three-tower Transformer for seizure prediction.

Implements a multi-tower transformer architecture that processes:
- Temporal features from raw EEG signals
- Spectral features from STFT representations
- Global context via self-attention mechanisms

The model uses separate encoding towers for different feature types,
followed by fusion and classification layers.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEncoding(nn.Module):
    """
    标准正弦位置编码
    输入: (B, L, D)
    """
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)  # (L, D)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)  # (L, 1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) *
            (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model % 2 == 1:
            # 奇数维时，最后一维单独处理
            pe[:, 1::2] = torch.cos(position * div_term[:pe[:, 1::2].shape[1]])
        else:
            pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)  # (1, L, D)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, L, D)
        """
        L = x.size(1)
        return x + self.pe[:, :L, :]


class TowerEncoder(nn.Module):
    """
    单个 tower:
    Linear projection -> optional positional encoding -> TransformerEncoder -> pooling
    """
    def __init__(
        self,
        input_dim: int,
        d_model: int = 128,
        nhead: int = 8,
        num_layers: int = 3,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        use_positional_encoding: bool = True,
        max_len: int = 512,
    ):
        super().__init__()

        self.proj = nn.Linear(input_dim, d_model)
        self.use_pe = use_positional_encoding
        if use_positional_encoding:
            self.pe = PositionalEncoding(d_model, max_len=max_len)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, L, input_dim)
        return: (B, d_model)
        """
        x = self.proj(x)  # (B, L, d_model)

        if self.use_pe:
            x = self.pe(x)

        x = self.encoder(x)  # (B, L, d_model)
        x = self.norm(x)

        # 论文没明确写 pooling 细节，这里用 mean pooling 做序列聚合
        x = x.mean(dim=1)  # (B, d_model)
        return x


class ThreeTowerTransformer(nn.Module):
    """
    复现论文中的 three-tower transformer:
    输入 x: (B, C, F, T)

    三路展开:
      1) channel-wise:   (B, C, F*T)
      2) frequency-wise: (B, F, C*T)
      3) step-wise:      (B, T, C*F)

    然后三路 Transformer 编码，gate 融合，最后分类。
    """
    def __init__(
        self,
        num_channels: int,
        num_freqs: int,
        num_steps: int,
        d_model: int = 128,
        nhead: int = 8,
        num_layers: int = 3,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        num_classes: int = 2
    ):
        super().__init__()

        # 三路输入维度
        channel_input_dim = num_freqs * num_steps   # channel-wise 每个 token 的特征维
        freq_input_dim = num_channels * num_steps   # frequency-wise
        step_input_dim = num_channels * num_freqs   # step-wise

        # 论文说明：frequency-wise 和 step-wise 加 positional encoding，
        # channel-wise 不加。
        self.channel_tower = TowerEncoder(
            input_dim=channel_input_dim,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            use_positional_encoding=False,
            max_len=num_channels
        )

        self.freq_tower = TowerEncoder(
            input_dim=freq_input_dim,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            use_positional_encoding=True,
            max_len=num_freqs
        )

        self.step_tower = TowerEncoder(
            input_dim=step_input_dim,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            use_positional_encoding=True,
            max_len=num_steps
        )

        # 门控融合:
        # H = W * Concat(C, S, F) + b
        # g1,g2,g3 = softmax(H)
        # y = Concat(C*g1, S*g2, F*g3)
        # 论文给出了这个公式。:contentReference[oaicite:3]{index=3}
        self.gate_fc = nn.Linear(d_model * 3, 3)

        self.classifier = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes)
        )

    def forward(self, x: torch.Tensor):
        """
        x: (B, C, F, T)
        return:
            logits: (B, num_classes)
            gate_weights: (B, 3)
        """
        B, C, Freq, T = x.shape

        # 1) channel-wise: (B, C, F*T)
        x_c = x.reshape(B, C, Freq * T)

        # 2) frequency-wise: (B, F, C*T)
        x_f = x.permute(0, 2, 1, 3).contiguous().reshape(B, Freq, C * T)

        # 3) step-wise: (B, T, C*F)
        x_s = x.permute(0, 3, 1, 2).contiguous().reshape(B, T, C * Freq)

        # 三塔编码
        c_feat = self.channel_tower(x_c)  # (B, d_model)
        f_feat = self.freq_tower(x_f)     # (B, d_model)
        s_feat = self.step_tower(x_s)     # (B, d_model)

        # 拼接
        fusion = torch.cat([c_feat, s_feat, f_feat], dim=1)  # 对应论文里的 Concat(C,S,F)

        # gate
        gate_logits = self.gate_fc(fusion)          # (B, 3)
        gate_weights = F.softmax(gate_logits, dim=1)

        g1 = gate_weights[:, 0].unsqueeze(1)  # 对应 C
        g2 = gate_weights[:, 1].unsqueeze(1)  # 对应 S
        g3 = gate_weights[:, 2].unsqueeze(1)  # 对应 F

        fused = torch.cat([
            c_feat * g1,
            s_feat * g2,
            f_feat * g3
        ], dim=1)

        logits = self.classifier(fused)
        return logits, gate_weights


class ThreeTowerTransformerWrapper(nn.Module):
    """Framework-compatible wrapper with eager build so optimizer can see parameters."""

    def __init__(
        self,
        num_channels: int,
        num_freqs: int = 59,
        num_steps: int = 114,
        d_model: int = 128,
        nhead: int = 8,
        num_layers: int = 3,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        num_classes: int = 2,
    ):
        super().__init__()
        self.num_channels = num_channels
        self.num_freqs = num_freqs
        self.num_steps = num_steps
        self.model = ThreeTowerTransformer(
            num_channels=num_channels,
            num_freqs=num_freqs,
            num_steps=num_steps,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            num_classes=num_classes,
        )

    def forward(self, x: torch.Tensor):
        # Accept legacy [B,1,C,F,T] then squeeze to [B,C,F,T].
        if x.dim() == 5 and x.size(1) == 1:
            x = x.squeeze(1)
        x = x.float()

        if x.dim() != 4:
            raise ValueError("ThreeTowerTransformer expects 4D STFT input [B,C,F,T], got {}".format(tuple(x.shape)))
        _, c, f, t = x.shape
        if c != self.num_channels or f != self.num_freqs or t != self.num_steps:
            raise ValueError(
                "ThreeTowerTransformer input shape mismatch: expected [B,{}, {}, {}], got [B,{}, {}, {}]".format(
                    self.num_channels, self.num_freqs, self.num_steps, c, f, t
                )
            )

        return self.model(x)
