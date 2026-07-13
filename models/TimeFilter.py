import torch.nn as nn

from layers.Embed import PositionalEmbedding
from layers.StandardNorm import Normalize
from layers.TimeFilter_layers import TimeFilter_Backbone


class PatchEmbed(nn.Module):
    def __init__(self, dim, patch_len, stride=None, pos=True):
        super().__init__()
        self.patch_len = patch_len
        self.stride = patch_len if stride is None else stride
        self.patch_proj = nn.Linear(patch_len, dim)
        self.pos = pos
        if pos:
            self.pe = PositionalEmbedding(dim, 10000)

    def forward(self, x):
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        x = self.patch_proj(x)
        if self.pos:
            x += self.pe(x)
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
        self.num_patches = int((self.seq_len - self.patch_len) / self.stride + 1)
        self.alpha = 0.1 if configs.alpha is None else configs.alpha
        self.top_p = 0.5 if configs.top_p is None else configs.top_p
        self.patch_embed = PatchEmbed(self.dim, self.patch_len, self.stride, configs.pos)
        self.backbone = TimeFilter_Backbone(
            self.dim, self.n_vars, self.d_ff, configs.n_heads, configs.e_layers,
            self.top_p, configs.dropout, self.seq_len * self.n_vars // self.patch_len,
        )
        self.head = nn.Linear(self.dim * self.num_patches, self.pred_len)
        self.norm = Normalize(configs.enc_in, affine=False)

    def forward(self, x, masks, is_training=False, target=None):
        batch_size, seq_len, channels = x.shape
        x = self.norm(x, 'norm')
        x = x.permute(0, 2, 1).reshape(batch_size, channels * seq_len)
        x = self.patch_embed(x)
        x, moe_loss = self.backbone(x, masks, self.alpha, is_training)
        x = self.head(x.reshape(-1, self.n_vars, self.num_patches, self.dim).flatten(start_dim=-2))
        x = self.norm(x.permute(0, 2, 1), 'denorm')
        return x, moe_loss
