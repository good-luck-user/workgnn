import math
import torch
from torch import nn
import torch.nn.functional as F


class Transpose(nn.Module):
    def __init__(self, *dims, contiguous=False):
        super().__init__()
        self.dims, self.contiguous = dims, contiguous

    def forward(self, x):
        x = x.transpose(*self.dims)
        return x.contiguous() if self.contiguous else x


def get_activation_fn(activation):
    if callable(activation):
        return activation()
    if activation.lower() == 'relu':
        return nn.ReLU()
    if activation.lower() == 'gelu':
        return nn.GELU()
    raise ValueError(f'{activation} is not available')


class MovingAvg(nn.Module):
    def __init__(self, kernel_size, stride):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x):
        front = x[:, 0:1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        return self.avg(torch.cat([front, x, end], dim=1).permute(0, 2, 1)).permute(0, 2, 1)


class SeriesDecomp(nn.Module):
    def __init__(self, kernel_size):
        super().__init__()
        self.moving_avg = MovingAvg(kernel_size, stride=1)

    def forward(self, x):
        trend = self.moving_avg(x)
        return x - trend, trend


class RevIN(nn.Module):
    def __init__(self, num_features, eps=1e-5, affine=True, subtract_last=False):
        super().__init__()
        self.eps, self.affine, self.subtract_last = eps, affine, subtract_last
        if affine:
            self.affine_weight = nn.Parameter(torch.ones(num_features))
            self.affine_bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x, mode):
        if mode == 'norm':
            dim = tuple(range(1, x.ndim - 1))
            if self.subtract_last:
                self.last = x[:, -1, :].unsqueeze(1)
            else:
                self.mean = torch.mean(x, dim=dim, keepdim=True).detach()
            self.stdev = torch.sqrt(torch.var(x, dim=dim, keepdim=True, unbiased=False) + self.eps).detach()
            x = x - (self.last if self.subtract_last else self.mean)
            x = x / self.stdev
            if self.affine:
                x = x * self.affine_weight + self.affine_bias
            return x
        if self.affine:
            x = (x - self.affine_bias) / (self.affine_weight + self.eps * self.eps)
        x = x * self.stdev
        return x + (self.last if self.subtract_last else self.mean)


def positional_encoding(pe, learn_pe, q_len, d_model):
    if pe is None:
        value, learn_pe = torch.empty(q_len, d_model).uniform_(-0.02, 0.02), False
    elif pe == 'zero':
        value = torch.empty(q_len, 1).uniform_(-0.02, 0.02)
    elif pe == 'zeros':
        value = torch.empty(q_len, d_model).uniform_(-0.02, 0.02)
    elif pe in ['normal', 'gauss']:
        value = torch.zeros(q_len, 1).normal_(0.0, 0.1)
    elif pe == 'uniform':
        value = torch.zeros(q_len, 1).uniform_(0.0, 0.1)
    else:
        raise ValueError(f'{pe} is not a valid positional encoding')
    return nn.Parameter(value, requires_grad=learn_pe)


class FlattenHead(nn.Module):
    def __init__(self, individual, n_vars, nf, target_window, head_dropout=0):
        super().__init__()
        self.individual = individual
        if individual:
            self.flattens = nn.ModuleList([nn.Flatten(start_dim=-2) for _ in range(n_vars)])
            self.linears = nn.ModuleList([nn.Linear(nf, target_window) for _ in range(n_vars)])
            self.dropouts = nn.ModuleList([nn.Dropout(head_dropout) for _ in range(n_vars)])
        else:
            self.flatten, self.linear, self.dropout = nn.Flatten(start_dim=-2), nn.Linear(nf, target_window), nn.Dropout(head_dropout)

    def forward(self, x):
        if self.individual:
            return torch.stack([self.dropouts[i](self.linears[i](self.flattens[i](x[:, i]))) for i in range(x.shape[1])], dim=1)
        return self.dropout(self.linear(self.flatten(x)))


class ScaledDotProductAttention(nn.Module):
    def __init__(self, d_model, n_heads, attn_dropout=0.0, res_attention=False):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor((d_model // n_heads) ** -0.5), requires_grad=False)
        self.attn_dropout, self.res_attention = nn.Dropout(attn_dropout), res_attention

    def forward(self, q, k, v, prev=None, key_padding_mask=None, attn_mask=None):
        scores = torch.matmul(q, k) * self.scale
        if prev is not None:
            scores = scores + prev
        if attn_mask is not None:
            scores.masked_fill_(attn_mask, float('-inf')) if attn_mask.dtype == torch.bool else scores.add_(attn_mask)
        if key_padding_mask is not None:
            scores.masked_fill_(key_padding_mask.unsqueeze(1).unsqueeze(2), float('-inf'))
        weights = self.attn_dropout(F.softmax(scores, dim=-1))
        output = torch.matmul(weights, v)
        return (output, weights, scores) if self.res_attention else (output, weights)


class MultiheadAttention(nn.Module):
    def __init__(self, d_model, n_heads, d_k=None, d_v=None, res_attention=False, attn_dropout=0.0, proj_dropout=0.0):
        super().__init__()
        self.n_heads = n_heads
        self.d_k = d_model // n_heads if d_k is None else d_k
        self.d_v = d_model // n_heads if d_v is None else d_v
        self.W_Q, self.W_K, self.W_V = nn.Linear(d_model, self.d_k * n_heads), nn.Linear(d_model, self.d_k * n_heads), nn.Linear(d_model, self.d_v * n_heads)
        self.sdp_attn = ScaledDotProductAttention(d_model, n_heads, attn_dropout, res_attention)
        self.to_out = nn.Sequential(nn.Linear(n_heads * self.d_v, d_model), nn.Dropout(proj_dropout))
        self.res_attention = res_attention

    def forward(self, q, k=None, v=None, prev=None, key_padding_mask=None, attn_mask=None):
        k, v = (q if k is None else k), (q if v is None else v)
        batch_size = q.size(0)
        q = self.W_Q(q).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        k = self.W_K(k).view(batch_size, -1, self.n_heads, self.d_k).permute(0, 2, 3, 1)
        v = self.W_V(v).view(batch_size, -1, self.n_heads, self.d_v).transpose(1, 2)
        result = self.sdp_attn(q, k, v, prev, key_padding_mask, attn_mask)
        out = self.to_out(result[0].transpose(1, 2).contiguous().view(batch_size, -1, self.n_heads * self.d_v))
        return (out, result[1], result[2]) if self.res_attention else (out, result[1])


class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_k=None, d_v=None, d_ff=256, norm='BatchNorm', attn_dropout=0.0, dropout=0.0, activation='gelu', res_attention=False, pre_norm=False):
        super().__init__()
        self.res_attention, self.pre_norm = res_attention, pre_norm
        self.self_attn = MultiheadAttention(d_model, n_heads, d_k, d_v, res_attention, attn_dropout, dropout)
        self.dropout_attn, self.dropout_ffn = nn.Dropout(dropout), nn.Dropout(dropout)
        make_norm = (lambda: nn.Sequential(Transpose(1, 2), nn.BatchNorm1d(d_model), Transpose(1, 2))) if 'batch' in norm.lower() else (lambda: nn.LayerNorm(d_model))
        self.norm_attn, self.norm_ffn = make_norm(), make_norm()
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), get_activation_fn(activation), nn.Dropout(dropout), nn.Linear(d_ff, d_model))

    def forward(self, src, prev=None, key_padding_mask=None, attn_mask=None):
        x = self.norm_attn(src) if self.pre_norm else src
        result = self.self_attn(x, x, x, prev, key_padding_mask, attn_mask)
        src = src + self.dropout_attn(result[0])
        if not self.pre_norm:
            src = self.norm_attn(src)
        x = self.norm_ffn(src) if self.pre_norm else src
        src = src + self.dropout_ffn(self.ff(x))
        if not self.pre_norm:
            src = self.norm_ffn(src)
        return (src, result[2]) if self.res_attention else src


class TSTiEncoder(nn.Module):
    def __init__(self, c_in, patch_num, patch_len, n_layers=3, d_model=128, n_heads=16, d_k=None, d_v=None, d_ff=256, norm='BatchNorm', attn_dropout=0.0, dropout=0.0, act='gelu', res_attention=True, pre_norm=False, pe='zeros', learn_pe=True):
        super().__init__()
        self.W_P = nn.Linear(patch_len, d_model)
        self.W_pos = positional_encoding(pe, learn_pe, patch_num, d_model)
        self.dropout = nn.Dropout(dropout)
        self.layers = nn.ModuleList([EncoderLayer(d_model, n_heads, d_k, d_v, d_ff, norm, attn_dropout, dropout, act, res_attention, pre_norm) for _ in range(n_layers)])
        self.res_attention = res_attention

    def forward(self, x):
        n_vars = x.shape[1]
        x = self.W_P(x.permute(0, 1, 3, 2))
        x = self.dropout(x.reshape(x.shape[0] * n_vars, x.shape[2], x.shape[3]) + self.W_pos)
        scores = None
        for layer in self.layers:
            if self.res_attention:
                x, scores = layer(x, prev=scores)
            else:
                x = layer(x)
        return x.reshape(-1, n_vars, x.shape[-2], x.shape[-1]).permute(0, 1, 3, 2)


class PatchTSTBackbone(nn.Module):
    def __init__(self, c_in, context_window, target_window, patch_len, stride, n_layers, d_model, n_heads, d_ff, dropout, fc_dropout, head_dropout, padding_patch, individual, revin, affine, subtract_last, d_k=None, d_v=None, decomposition=False, **kwargs):
        super().__init__()
        self.revin = bool(revin)
        if self.revin:
            self.revin_layer = RevIN(c_in, affine=bool(affine), subtract_last=bool(subtract_last))
        self.patch_len, self.stride, self.padding_patch = patch_len, stride, padding_patch
        patch_num = int((context_window - patch_len) / stride + 1)
        if padding_patch == 'end':
            self.padding_patch_layer = nn.ReplicationPad1d((0, stride))
            patch_num += 1
        self.backbone = TSTiEncoder(c_in, patch_num, patch_len, n_layers, d_model, n_heads, d_k, d_v, d_ff, dropout=dropout)
        self.head = FlattenHead(bool(individual), c_in, d_model * patch_num, target_window, head_dropout)

    def forward(self, z):
        if self.revin:
            z = self.revin_layer(z.permute(0, 2, 1), 'norm').permute(0, 2, 1)
        if self.padding_patch == 'end':
            z = self.padding_patch_layer(z)
        z = z.unfold(-1, self.patch_len, self.stride).permute(0, 1, 3, 2)
        z = self.head(self.backbone(z))
        if self.revin:
            z = self.revin_layer(z.permute(0, 2, 1), 'denorm').permute(0, 2, 1)
        return z
