import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from layers.Embed import PositionalEmbedding
from layers.StandardNorm import Normalize
from layers.TimeFilter_layers import TimeFilter_Backbone


class PatchEmbed(nn.Module):
    def __init__(self, dim, patch_len, stride=None, pos=True):
        super().__init__()
        self.patch_len = patch_len
        self.stride = patch_len if stride is None else stride
        self.patch_proj = nn.Linear(self.patch_len, dim)
        self.pos = pos
        if self.pos:
            pos_emb_theta = 10000
            self.pe = PositionalEmbedding(dim, pos_emb_theta)
    
    def forward(self, x):
        # x: [B, N, T]
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        # x: [B, N*L, P]
        x = self.patch_proj(x) # [B, N*L, D]
        if self.pos:
            x += self.pe(x)
        return x


class FrequencyFilter(nn.Module):
    def __init__(self, dim, scale=0.02, sparsity_threshold=0.01):
        super().__init__()
        self.dim = dim
        self.sparsity_threshold = sparsity_threshold

        self.w1_real = nn.Parameter(scale * torch.randn(dim))
        self.w1_imag = nn.Parameter(scale * torch.randn(dim))
        self.b1_real = nn.Parameter(scale * torch.randn(dim))
        self.b1_imag = nn.Parameter(scale * torch.randn(dim))

        self.w2_real = nn.Parameter(scale * torch.randn(dim))
        self.w2_imag = nn.Parameter(scale * torch.randn(dim))
        self.b2_real = nn.Parameter(scale * torch.randn(dim))
        self.b2_imag = nn.Parameter(scale * torch.randn(dim))

    def forward(self, x):
        o1_real = F.relu(x.real * self.w1_real - x.imag * self.w1_imag + self.b1_real)
        o1_imag = F.relu(x.imag * self.w1_real + x.real * self.w1_imag + self.b1_imag)

        o2_real = o1_real * self.w2_real - o1_imag * self.w2_imag + self.b2_real
        o2_imag = o1_imag * self.w2_real + o1_real * self.w2_imag + self.b2_imag

        y = torch.stack([o2_real, o2_imag], dim=-1)
        y = F.softshrink(y, lambd=self.sparsity_threshold)
        return torch.view_as_complex(y)


class PatchFilter(nn.Module):
    def __init__(
        self,
        dim,
        num_patches,
        num_freq_heads=2,
        scale=0.02,
        sparsity_threshold=0.01,
        dropout=0.0,
        use_frequency_filter=True,
        use_temporal_filter=True,
    ):
        super().__init__()
        self.num_patches = num_patches
        self.use_frequency_filter = use_frequency_filter
        self.use_temporal_filter = use_temporal_filter
        self.freq_filters = nn.ModuleList([
            FrequencyFilter(dim, scale=scale, sparsity_threshold=sparsity_threshold)
            for _ in range(num_freq_heads)
        ]) if self.use_frequency_filter else nn.ModuleList()
        self.temporal_weight = nn.Parameter(scale * torch.randn(1, num_patches, 1)) if self.use_temporal_filter else None
        self.freq_norm = nn.LayerNorm(dim) if self.use_frequency_filter else None
        self.temporal_norm = nn.LayerNorm(dim) if self.use_temporal_filter else None
        self.dropout = nn.Dropout(dropout)

    def circular_convolution(self, x, w):
        x_fft = torch.fft.rfft(x, dim=2, norm='ortho')
        w_fft = torch.fft.rfft(w, dim=1, norm='ortho')
        out = torch.fft.irfft(x_fft * w_fft, n=self.num_patches, dim=2, norm='ortho')
        return out

    def forward(self, x):
        residual = x
        if self.use_frequency_filter and len(self.freq_filters) > 0:
            x_freq = torch.fft.rfft(self.freq_norm(x), dim=2, norm='ortho')
            freq_outputs = [freq_filter(x_freq) for freq_filter in self.freq_filters]
            freq_mask = torch.stack(freq_outputs, dim=0).mean(dim=0)
            x = torch.fft.irfft(x_freq * freq_mask, n=self.num_patches, dim=2, norm='ortho')
            x = residual + self.dropout(x)

        if self.use_temporal_filter:
            residual = x
            x = self.circular_convolution(self.temporal_norm(x), self.temporal_weight)
            x = residual + self.dropout(x)
        return x

class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()

        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.n_vars = configs.c_out
        self.dim = configs.d_model
        self.d_ff = configs.d_ff
        self.patch_len = configs.patch_len
        self.stride = self.patch_len
        self.num_patches = int((self.seq_len - self.patch_len) / self.stride + 1) # L

        # Filter
        self.alpha = 0.1 if configs.alpha is None else configs.alpha

        # embed
        self.patch_embed = PatchEmbed(self.dim, self.patch_len, self.stride, configs.pos)
        use_patch_filters = bool(getattr(configs, 'use_patch_filters', 1))
        use_frequency_filter = getattr(configs, 'use_frequency_filter', None)
        use_temporal_filter = getattr(configs, 'use_temporal_filter', None)
        self.use_frequency_filter = use_patch_filters if use_frequency_filter is None else bool(use_frequency_filter)
        self.use_temporal_filter = use_patch_filters if use_temporal_filter is None else bool(use_temporal_filter)
        self.use_patch_filters = self.use_frequency_filter or self.use_temporal_filter
        self.num_freq_heads = getattr(configs, 'num_freq_heads', 2)
        self.filter_scale = getattr(configs, 'filter_scale', 0.02)
        self.sparsity_threshold = getattr(configs, 'sparsity_threshold', 0.01)
        if self.use_patch_filters:
            self.patch_filter = PatchFilter(
                self.dim,
                self.num_patches,
                num_freq_heads=self.num_freq_heads,
                scale=self.filter_scale,
                sparsity_threshold=self.sparsity_threshold,
                dropout=configs.dropout,
                use_frequency_filter=self.use_frequency_filter,
                use_temporal_filter=self.use_temporal_filter,
            )

        # TimeFilter Backbone
        self.use_pcm_graph = bool(getattr(configs, 'use_pcm_graph', 0))
        self.backbone = TimeFilter_Backbone(
            self.dim,
            self.n_vars,
            self.d_ff,
            configs.n_heads,
            configs.e_layers,
            configs.dropout,
            seq_len=self.seq_len,
            num_patches=self.num_patches,
            patch_len=self.patch_len,
            use_pcm_graph=self.use_pcm_graph,
            pcm_tau=getattr(configs, 'pcm_tau', 1.0),
            pcm_hard=bool(getattr(configs, 'pcm_hard', 1)),
            pcm_strength=getattr(configs, 'pcm_strength', 1.0),
            pcm_patch_graph=getattr(configs, 'pcm_patch_graph', 'all_patches'),
            pcm_eval_threshold=getattr(configs, 'pcm_eval_threshold', 0.0),
            pcm_num_prototypes=getattr(configs, 'pcm_num_prototypes', 0),
            pcm_prototype_tau=getattr(configs, 'pcm_prototype_tau', 1.0),
            pcm_prototype_mix=getattr(configs, 'pcm_prototype_mix', 1.0),
            pcm_prototype_init_scale=getattr(configs, 'pcm_prototype_init_scale', 0.02),
        )
        
        # head
        self.head = nn.Linear(self.dim * self.num_patches, self.pred_len)

        # Without RevIN
        self.use_RevIN = False
        self.norm = Normalize(configs.enc_in, affine=self.use_RevIN)
    
    def forward(self, x, masks=None, is_training=False, target=None):
        # x: [B, T, C]
        B, T, C = x.shape
        # Normalization
        x = self.norm(x, 'norm')
        patch_series = x.permute(0, 2, 1).contiguous() if self.use_pcm_graph else None
        # x: [B, C, T]
        x = x.permute(0, 2, 1).reshape(-1, C*T) # [B, C*T]
        x = self.patch_embed(x) # [B, N, D]  N = [C*T / P]
        if self.use_patch_filters:
            x = x.reshape(B, self.n_vars, self.num_patches, self.dim)
            x = self.patch_filter(x)
            x = x.reshape(B, self.n_vars * self.num_patches, self.dim)

        x, moe_loss = self.backbone(
            x,
            alpha=self.alpha,
            is_training=is_training,
            patch_series=patch_series,
        )

        # [B, C, T/P, D]
        x = self.head(x.reshape(-1, self.n_vars, self.num_patches, self.dim).flatten(start_dim=-2)) # [B, C, T]
        x = x.permute(0, 2, 1)
        # De-Normalization
        x = self.norm(x, 'denorm')

        return x, moe_loss
        
