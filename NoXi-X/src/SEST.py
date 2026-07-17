# -*- coding: utf-8 -*-
"""Shared SEST model for window-level engagement prediction."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class EachFeatureMLP(nn.Module):
    def __init__(self, modalities_dim, hidden_dim=512, dropout=0.1):
        super().__init__()
        self.modalities_dim = [int(dim) for dim in modalities_dim]
        self.layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(dim, hidden_dim),
                    nn.Dropout(dropout),
                    nn.GELU(),
                )
                for dim in self.modalities_dim
            ]
        )

    def forward(self, inputs):
        processed = []
        start = 0
        for dim, layer in zip(self.modalities_dim, self.layers):
            end = start + dim
            processed.append(layer(inputs[:, :, start:end]))
            start = end
        return torch.cat(processed, dim=-1)


class ModalityBiLSTM(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.encode_1 = nn.LSTM(input_dim, 1024, num_layers=1, batch_first=True, bidirectional=True)
        self.encode_2 = nn.LSTM(2048, 512, num_layers=1, batch_first=True, bidirectional=True)
        self.encode_3 = nn.LSTM(1024, 256, num_layers=1, batch_first=True, bidirectional=True)
        self.encode_4 = nn.LSTM(512, 128, num_layers=1, batch_first=True, bidirectional=True)

    def forward(self, inputs):
        x, _ = self.encode_1(inputs)
        x, _ = self.encode_2(x)
        x, _ = self.encode_3(x)
        x, _ = self.encode_4(x)
        return x


class CrossParticipantAttention(nn.Module):
    """Let the target participant attend to the partner participant."""

    def __init__(self, hidden_dim=256, num_heads=4, dropout=0.1):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.norm_attention = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Dropout(dropout),
        )
        self.norm_ffn = nn.LayerNorm(hidden_dim)

    def forward(self, target_feature, partner_feature):
        attended_partner, _ = self.attention(
            query=target_feature,
            key=partner_feature,
            value=partner_feature,
            need_weights=False,
        )
        fused = self.norm_attention(target_feature + self.dropout(attended_partner))
        return self.norm_ffn(fused + self.ffn(fused))


class SEST(nn.Module):
    """Encode a target stream with optional partner and Gemini context."""

    def __init__(
        self,
        modalities_dim,
        gemini_dim,
        num_datasets=0,
        seq_len=96,
        embedding_dim=512,
        gemini_hidden_dim=128,
        dense_output_len=None,
        sparse=False,
        sparse_num=1,
        use_gemini=True,
        partner_mode="role",
        partner_modalities_dim=None,
        output_dim=1,
        dropout=0.1,
    ):
        super().__init__()
        if partner_mode not in {"role", "env", "no_partner"}:
            raise ValueError("partner_mode must be one of: role, env, no_partner.")
        self.base_modalities_dim = [int(dim) for dim in modalities_dim]
        self.partner_mode = partner_mode
        self.output_dim = int(output_dim)
        if self.output_dim < 1:
            raise ValueError("output_dim must be >= 1.")
        self.gemini_dim = int(gemini_dim)
        self.use_gemini = bool(use_gemini)
        if self.use_gemini and self.gemini_dim < 1:
            raise ValueError("gemini_dim must be >= 1 when use_gemini is true.")
        self.num_datasets = int(num_datasets or 0)
        self.seq_len = int(seq_len)
        self.embedding_dim = int(embedding_dim)
        self.sparse = sparse
        self.sparse_num = int(sparse_num)
        default_output_len = self.seq_len * self.sparse_num if self.sparse else self.seq_len
        self.dense_output_len = int(dense_output_len or default_output_len)

        input_modalities_dim = list(self.base_modalities_dim)
        if self.num_datasets > 0:
            input_modalities_dim.append(self.embedding_dim)
            self.dataset_embedding = nn.Parameter(torch.randn(self.num_datasets, self.seq_len, self.embedding_dim))
        else:
            self.dataset_embedding = None
        self.modalities_dim = input_modalities_dim
        self.modalities_dim_len = sum(self.modalities_dim)

        self.input_norm = nn.LayerNorm(self.modalities_dim_len)
        self.input_mlp = EachFeatureMLP(self.modalities_dim, dropout=dropout)
        self.input_lstm = ModalityBiLSTM(len(self.modalities_dim) * 512)

        if self.partner_mode == "no_partner":
            self.partner_modalities_dim = []
            self.partner_norm = None
            self.partner_mlp = None
            self.partner_lstm = None
            self.cross_attention = None
        else:
            partner_dims = (
                list(self.base_modalities_dim)
                if partner_modalities_dim is None
                else [int(dim) for dim in partner_modalities_dim]
            )
            if self.partner_mode == "role" and self.num_datasets > 0:
                partner_dims.append(self.embedding_dim)
            self.partner_modalities_dim = partner_dims
            self.partner_norm = nn.LayerNorm(sum(partner_dims))
            self.partner_mlp = EachFeatureMLP(partner_dims, dropout=dropout)
            self.partner_lstm = ModalityBiLSTM(len(partner_dims) * 512)
            self.cross_attention = CrossParticipantAttention(hidden_dim=256, dropout=dropout)

        if self.use_gemini:
            gemini_pair_dim = self.gemini_dim if self.partner_mode == "no_partner" else self.gemini_dim * 4
            self.gemini_pair_mlp = nn.Sequential(
                nn.LayerNorm(gemini_pair_dim),
                nn.Linear(gemini_pair_dim, gemini_hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            predictor_in = 256 + gemini_hidden_dim
        else:
            self.gemini_pair_mlp = None
            predictor_in = 256

        self.predictor_in = predictor_in
        if self.sparse:
            self.conv_ch = nn.Sequential(
                nn.ConvTranspose1d(
                    in_channels=self.predictor_in,
                    out_channels=self.predictor_in,
                    kernel_size=self.sparse_num + 1,
                    stride=self.sparse_num,
                    padding=0,
                    output_padding=0,
                ),
                nn.SELU(),
            )

        self.fc = nn.Sequential(
            nn.LayerNorm(predictor_in),
            nn.Linear(predictor_in, 128),
            nn.SELU(),
            nn.Linear(128, self.output_dim),
        )
        self.output_activation = nn.SELU() if self.output_dim == 1 else nn.Identity()

    @staticmethod
    def _repeat_window_embedding(embedding, seq_len):
        return embedding.unsqueeze(1).expand(-1, seq_len, -1)

    @staticmethod
    def _normalize_modalities(inputs, modalities_dim):
        normalized = []
        start = 0
        for dim in modalities_dim:
            end = start + dim
            feature = inputs[:, :, start:end]
            normalized.append(F.layer_norm(feature, feature.size()[1:]))
            start = end
        if start != inputs.size(-1):
            raise ValueError(
                f"Feature dim mismatch: configured={start}, actual={inputs.size(-1)}"
            )
        return torch.cat(normalized, dim=-1)

    def normal_feature(self, inputs, dataset_ids, include_dataset_embedding=True):
        if self.dataset_embedding is not None:
            if include_dataset_embedding and dataset_ids is None:
                raise ValueError("dataset_ids are required when dataset embedding is enabled.")
            if include_dataset_embedding:
                dataset_embed = self.dataset_embedding[dataset_ids]
                inputs = torch.cat([inputs, dataset_embed], dim=-1)
        dims = self.modalities_dim if include_dataset_embedding else self.base_modalities_dim
        return self._normalize_modalities(inputs, dims)

    def _encode_pair(self, inputs, partners, dataset_ids):
        inputs = self.input_norm(self.normal_feature(inputs, dataset_ids))
        target_feature = self.input_lstm(self.input_mlp(inputs))
        if self.partner_mode == "no_partner":
            return target_feature
        if partners is None:
            raise ValueError(f"partners are required when partner_mode={self.partner_mode}.")
        if self.partner_mode == "role":
            partners = self.normal_feature(partners, dataset_ids)
        else:
            partners = self._normalize_modalities(partners, self.partner_modalities_dim)
        partners = self.partner_norm(partners)
        partner_feature = self.partner_lstm(self.partner_mlp(partners))
        return self.cross_attention(target_feature, partner_feature)

    def _upsample_sparse(self, feature):
        if self.sparse:
            feature = self.conv_ch(feature.permute(0, 2, 1))
            feature = feature[:, :, : self.dense_output_len]
            feature = feature.permute(0, 2, 1)
        return feature

    def forward(self, inputs, partners, target_gemini=None, partner_gemini=None, dataset_ids=None):
        feature = self._encode_pair(inputs, partners, dataset_ids)
        if self.use_gemini:
            if target_gemini is None:
                raise ValueError("target_gemini is required when use_gemini is true.")
            if self.partner_mode == "no_partner":
                pair = target_gemini
            else:
                if partner_gemini is None:
                    raise ValueError("partner_gemini is required when a partner and Gemini are enabled.")
                pair = torch.cat(
                    [
                        target_gemini,
                        partner_gemini,
                        torch.abs(target_gemini - partner_gemini),
                        target_gemini * partner_gemini,
                    ],
                    dim=-1,
                )
            gemini_feature = self.gemini_pair_mlp(pair)
            gemini_feature = self._repeat_window_embedding(gemini_feature, feature.size(1))
            feature = torch.cat([feature, gemini_feature], dim=-1)
        feature = self._upsample_sparse(feature)
        output = self.output_activation(self.fc(feature))
        return output.squeeze(-1) if self.output_dim == 1 else output
