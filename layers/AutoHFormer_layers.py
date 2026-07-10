import torch
import torch.nn as nn
import torch.nn.functional as F
from math import sqrt

from utils.masking import TriangularCausalMask


class AutoHFormerAttentionLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_keys=None, d_values=None, dropout=0.1, window_size=32, gamma=0.5):
        super().__init__()
        d_keys = d_keys or (d_model // n_heads)
        d_values = d_values or (d_model // n_heads)

        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_model, d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, d_values * n_heads)
        self.out_projection = nn.Linear(d_values * n_heads, d_model)

        self.n_heads = n_heads
        self.window_size = window_size
        self.dropout = nn.Dropout(dropout)
        self.d_model = d_model
        self.gamma = nn.Parameter(torch.ones(1) * gamma)

    def _compute_relative_positions(self, length, source_length):
        t = torch.arange(length).unsqueeze(1)
        t_prime = torch.arange(source_length).unsqueeze(0)
        return t - t_prime

    def _create_window_mask(self, length, source_length):
        device = next(self.parameters()).device
        t = torch.arange(length, device=device)
        start = (t - self.window_size // 2).clamp(min=0)
        end = (t + self.window_size // 2 + 1).clamp(max=source_length)
        return (
            (t.view(-1, 1) >= start.view(1, -1))
            & (t.view(-1, 1) < end.view(1, -1))
        )

    def forward(self, queries, keys, values, attn_mask=None):
        batch_size, length, _ = queries.shape
        _, source_length, _ = keys.shape
        heads = self.n_heads

        queries = self.query_projection(queries).view(batch_size, length, heads, -1)
        keys = self.key_projection(keys).view(batch_size, source_length, heads, -1)
        values = self.value_projection(values).view(batch_size, source_length, heads, -1)

        scores = torch.einsum('blhd,bshd->bhls', queries, keys) / sqrt(self.d_model)

        rel_pos = self._compute_relative_positions(length, source_length).to(scores.device)
        decay = torch.exp(-self.gamma * torch.abs(rel_pos))
        scores = scores * decay.unsqueeze(0).unsqueeze(0)

        window_mask = self._create_window_mask(length, source_length).to(scores.device)
        scores = scores.masked_fill(~window_mask.unsqueeze(0).unsqueeze(0), float('-inf'))

        if attn_mask is None:
            attn_mask = TriangularCausalMask(batch_size, length, device=scores.device)
        scores.masked_fill_(attn_mask.mask, float('-inf'))

        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        context = torch.einsum('bhls,bshd->blhd', attn, values).reshape(batch_size, length, -1)

        return self.out_projection(context), attn


class EncoderLayer(nn.Module):
    def __init__(self, attention, d_model, d_ff=None, dropout=0.1, activation='gelu'):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.attention = attention
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == 'relu' else F.gelu

    def forward(self, x, attn_mask=None):
        new_x, attn = self.attention(x, x, x, attn_mask=attn_mask)
        x = x + self.dropout(new_x)

        y = x = self.norm1(x)
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))

        return self.norm2(x + y), attn


class Encoder(nn.Module):
    def __init__(self, attn_layers, norm_layer=None):
        super().__init__()
        self.attn_layers = nn.ModuleList(attn_layers)
        self.norm = norm_layer

    def forward(self, x, attn_mask=None):
        attns = []
        for attn_layer in self.attn_layers:
            x, attn = attn_layer(x, attn_mask=attn_mask)
            attns.append(attn)

        if self.norm is not None:
            x = self.norm(x)

        return x, attns
