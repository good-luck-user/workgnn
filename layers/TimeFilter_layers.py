import torch
import torch.nn as nn
import torch.nn.functional as F


class GCN(nn.Module):
    def __init__(self, dim, n_heads):
        super().__init__()
        self.proj = nn.Linear(dim, dim)
        self.n_heads = n_heads

    def forward(self, adj, x):
        batch_size, length, _ = x.shape
        x = self.proj(x).view(batch_size, length, self.n_heads, -1)
        adj = F.normalize(adj, p=1, dim=-1)
        x = torch.einsum('bhij,bjhd->bihd', adj, x).contiguous()
        return x.view(batch_size, length, -1)


class mask_moe(nn.Module):
    def __init__(self, n_vars, top_p=0.5, num_experts=3, in_dim=96):
        super().__init__()
        self.num_experts = num_experts
        self.n_vars = n_vars
        self.in_dim = in_dim
        self.gate = nn.Linear(in_dim, num_experts, bias=False)
        self.noise = nn.Linear(in_dim, num_experts, bias=False)
        self.noisy_gating = True
        self.softplus = nn.Softplus()
        self.softmax = nn.Softmax(2)
        self.top_p = top_p

    @staticmethod
    def cv_squared(x):
        if x.shape[0] == 1:
            return torch.tensor([0], device=x.device, dtype=x.dtype)
        return x.float().var() / (x.float().mean() ** 2 + 1e-10)

    @staticmethod
    def cross_entropy(x):
        if x.shape[0] == 1:
            return torch.tensor([0], device=x.device, dtype=x.dtype)
        return -(x * torch.log(x + 1e-10)).sum(dim=1).mean()

    def noisy_top_k_gating(self, x, is_training, noise_epsilon=1e-2):
        clean_logits = self.gate(x)
        if self.noisy_gating and is_training:
            noise_stddev = self.softplus(self.noise(x)) + noise_epsilon
            logits = clean_logits + torch.randn_like(clean_logits) * noise_stddev
        else:
            logits = clean_logits
        logits = self.softmax(logits)
        loss_dynamic = self.cross_entropy(logits)
        sorted_probs, sorted_indices = torch.sort(logits, descending=True)
        mask = torch.cumsum(sorted_probs, dim=-1) > self.top_p
        threshold_indices = mask.long().argmax(dim=-1)
        threshold_mask = F.one_hot(threshold_indices, num_classes=sorted_indices.size(-1)).bool()
        mask = mask & ~threshold_mask
        top_p_mask = torch.zeros_like(mask)
        zero_indices = (mask == 0).nonzero(as_tuple=True)
        top_p_mask[zero_indices[0], zero_indices[1], sorted_indices[zero_indices[0], zero_indices[1], zero_indices[2]]] = 1
        sorted_probs = torch.where(mask, 0.0, sorted_probs)
        loss = self.cv_squared(sorted_probs.sum(0)) + 0.1 * loss_dynamic
        return top_p_mask, loss

    def forward(self, x, masks=None, is_training=None):
        batch_size, n_heads, length, _ = x.shape
        mask_base = torch.eye(length, device=x.device, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        if self.top_p == 0.0:
            return mask_base, 0.0
        x = x.reshape(batch_size * n_heads, length, length)
        gates, loss = self.noisy_top_k_gating(x, is_training)
        gates = gates.reshape(batch_size, n_heads, length, -1).float()
        if masks is None:
            masks = build_masks(length, self.n_vars, x.device)
        mask = torch.einsum('bhli,lid->bhld', gates, masks) + mask_base
        return mask, loss


def build_masks(length, n_vars, device):
    n_patches = length // n_vars
    masks = []
    indices = torch.arange(length, device=device)
    for k in range(length):
        spatial = ((indices % n_patches == k % n_patches) & (indices != k)).float()
        temporal = ((indices >= k // n_patches * n_patches) &
                    (indices < k // n_patches * n_patches + n_patches) &
                    (indices != k)).float()
        mixed = torch.ones(length, device=device) - spatial - temporal
        mixed[k] = 0.0
        masks.append(torch.stack([spatial, temporal, mixed], dim=0))
    return torch.stack(masks, dim=0)


def mask_topk(x, alpha=0.5, largest=False):
    k = int(alpha * x.shape[-1])
    _, topk_indices = torch.topk(x, k, dim=-1, largest=largest)
    mask = torch.ones_like(x, dtype=torch.float32)
    mask.scatter_(-1, topk_indices, 0)
    return mask


class GraphLearner(nn.Module):
    def __init__(self, dim, n_vars, top_p=0.5, in_dim=96):
        super().__init__()
        self.proj_1 = nn.Linear(dim, dim)
        self.proj_2 = nn.Linear(dim, dim)
        self.mask_moe = mask_moe(n_vars, top_p=top_p, in_dim=in_dim)

    def forward(self, x, masks=None, alpha=0.5, is_training=False):
        adj = F.gelu(torch.einsum('bhid,bhjd->bhij', self.proj_1(x), self.proj_2(x)))
        adj = adj * mask_topk(adj, alpha)
        mask, loss = self.mask_moe(adj, masks, is_training)
        return adj * mask, loss


class GraphFilter(nn.Module):
    def __init__(self, dim, n_vars, n_heads=4, scale=None, top_p=0.5, dropout=0.0, in_dim=96):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.scale = dim ** -0.5 if scale is None else scale
        self.dropout = nn.Dropout(dropout)
        self.graph_learner = GraphLearner(dim // n_heads, n_vars, top_p, in_dim=in_dim)
        self.graph_conv = GCN(dim, n_heads)

    def forward(self, x, masks=None, alpha=0.5, is_training=False):
        batch_size, length, _ = x.shape
        x_heads = x.reshape(batch_size, length, self.n_heads, -1).permute(0, 2, 1, 3)
        adj, loss = self.graph_learner(x_heads, masks, alpha, is_training)
        adj = self.dropout(torch.softmax(adj, dim=-1))
        return self.graph_conv(adj, x), loss


class GraphBlock(nn.Module):
    def __init__(self, dim, n_vars, d_ff=None, n_heads=4, top_p=0.5, dropout=0.0, in_dim=96):
        super().__init__()
        d_ff = dim * 4 if d_ff is None else d_ff
        self.gnn = GraphFilter(dim, n_vars, n_heads, top_p=top_p, dropout=dropout, in_dim=in_dim)
        self.norm1 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, dim))
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x, masks=None, alpha=0.5, is_training=False):
        out, loss = self.gnn(self.norm1(x), masks, alpha, is_training)
        x = x + out
        x = x + self.ffn(self.norm2(x))
        return x, loss


class TimeFilter_Backbone(nn.Module):
    def __init__(self, hidden_dim, n_vars, d_ff=None, n_heads=4, n_blocks=3, top_p=0.5, dropout=0.0, in_dim=96):
        super().__init__()
        d_ff = hidden_dim * 2 if d_ff is None else d_ff
        self.blocks = nn.ModuleList([
            GraphBlock(hidden_dim, n_vars, d_ff, n_heads, top_p, dropout, in_dim)
            for _ in range(n_blocks)
        ])
        self.n_blocks = n_blocks

    def forward(self, x, masks=None, alpha=0.5, is_training=False):
        moe_loss = 0.0
        for block in self.blocks:
            x, loss = block(x, masks, alpha, is_training)
            moe_loss += loss
        return x, moe_loss / self.n_blocks
