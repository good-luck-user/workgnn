import torch
import torch.nn as nn
import torch.nn.functional as F

class GCN(nn.Module):
    def __init__(self, dim, n_heads):
        super().__init__()
        self.proj = nn.Linear(dim, dim)
        self.n_heads = n_heads

    def forward(self, adj, x):
        # adj [B, H, L, L]
        B, L, D = x.shape
        x = self.proj(x).view(B, L, self.n_heads, -1)  # [B, L, H, D_]
        adj = F.normalize(adj, p=1, dim=-1)
        x = torch.einsum("bhij,bjhd->bihd", adj, x).contiguous()  # [B, L, H, D_]
        x = x.view(B, L, -1)
        return x

def mask_topk(x, alpha=0.5, largest=False):
    # B, L = x.shape[0], x.shape[-1]
    # x: [B, H, L, L]
    k = int(alpha * x.shape[-1])
    _, topk_indices = torch.topk(x, k, dim=-1, largest=largest)
    mask = torch.ones_like(x, dtype=torch.float32)
    mask.scatter_(-1, topk_indices, 0)  # 1 is topk
    return mask  # [B, H, L, L]


class GraphLearner(nn.Module):
    def __init__(self, dim, n_vars):
        super().__init__()
        self.dim = dim
        self.proj_1 = nn.Linear(dim, dim)
        self.proj_2 = nn.Linear(dim, dim)
        self.n_vars = n_vars

    def forward(self, x, alpha=0.5):
        # x: [B, H, L, D]
        adj = F.gelu(torch.einsum('bhid,bhjd->bhij', self.proj_1(x), self.proj_2(x)))
        adj = adj * mask_topk(adj, alpha)  # KNN
        mask = torch.eye(adj.shape[-1], device=adj.device, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        adj = adj * mask

        return adj, 0.0  # [B, H, L, L]


class PCMGraphMask(nn.Module):
    def __init__(
        self,
        seq_len,
        n_vars,
        n_heads,
        num_patches,
        patch_len,
        tau=1.0,
        hard=True,
        strength=1.0,
        patch_graph='all_patches',
        eval_threshold=0.0,
        num_prototypes=0,
        prototype_tau=1.0,
        prototype_mix=1.0,
        prototype_init_scale=0.02,
    ):
        super().__init__()
        self.n_vars = n_vars
        self.n_heads = n_heads
        self.num_patches = num_patches
        self.patch_len = patch_len
        self.tau = tau
        self.hard = bool(hard)
        self.strength = max(0.0, min(1.0, float(strength)))
        self.patch_graph = patch_graph
        self.eval_threshold = eval_threshold
        self.num_prototypes = int(num_prototypes)
        self.prototype_tau = max(float(prototype_tau), 1e-6)
        self.prototype_mix = max(0.0, min(1.0, float(prototype_mix)))

        frequency_size = self.patch_len // 2 + 1
        self.A = nn.Parameter(torch.eye(frequency_size))
        if self.num_prototypes > 0:
            self.prototypes = nn.Parameter(
                prototype_init_scale * torch.randn(self.num_prototypes, frequency_size)
            )
        else:
            self.prototypes = None

    def _patch_frequency(self, x):
        # x: [B, C, T]
        x = x.float()
        end = self.num_patches * self.patch_len
        patches = x[..., :end].unfold(dimension=-1, size=self.patch_len, step=self.patch_len)
        patches = patches.reshape(x.shape[0], self.n_vars * self.num_patches, self.patch_len)

        x_freq = torch.abs(torch.fft.rfft(patches, dim=-1))
        return torch.matmul(x_freq, self.A.t())

    def _normalize_relation_prob(self, prob):
        length = self.n_vars * self.num_patches
        eye = torch.eye(length, device=prob.device, dtype=prob.dtype).unsqueeze(0)
        off_diag = 1.0 - eye
        prob = prob * off_diag
        prob_max = prob.max(dim=-1, keepdim=True)[0].detach().clamp_min(1e-10)
        prob = prob / prob_max
        prob = prob * off_diag + eye
        return prob.clamp(1e-6, 1.0 - 1e-6)

    def _pairwise_probability(self, transformed):
        squared_norm = torch.sum(transformed * transformed, dim=-1, keepdim=True)
        dist = squared_norm + squared_norm.transpose(1, 2)
        dist = dist - 2.0 * torch.matmul(transformed, transformed.transpose(1, 2))
        dist = dist.clamp_min(0.0)

        prob = 1.0 / (dist + 1e-10)
        return self._normalize_relation_prob(prob)

    def _prototype_probability(self, transformed):
        spectral_tokens = F.normalize(transformed, p=2, dim=-1)
        spectral_prototypes = F.normalize(self.prototypes, p=2, dim=-1)
        dist = torch.cdist(spectral_tokens, spectral_prototypes, p=2).pow(2)
        assignment = torch.softmax(-dist / self.prototype_tau, dim=-1)
        prob = torch.matmul(assignment, assignment.transpose(1, 2))
        return self._normalize_relation_prob(prob)

    def _patch_probability(self, x):
        transformed = self._patch_frequency(x)
        pairwise_prob = self._pairwise_probability(transformed)
        if self.prototypes is None:
            return pairwise_prob

        prototype_prob = self._prototype_probability(transformed)
        if self.prototype_mix >= 1.0:
            return prototype_prob
        prob = (1.0 - self.prototype_mix) * pairwise_prob + self.prototype_mix * prototype_prob
        return self._normalize_relation_prob(prob)

    def _sample_patch_mask(self, prob, is_training):
        if is_training:
            logits = torch.stack([
                torch.log(prob) - torch.log1p(-prob),
                torch.log1p(-prob) - torch.log(prob),
            ], dim=-1)
            return F.gumbel_softmax(logits, tau=self.tau, hard=self.hard, dim=-1)[..., 0]
        if self.eval_threshold > 0:
            return (prob >= self.eval_threshold).to(prob.dtype)
        return prob

    def _limit_to_patch_graph(self, patch_mask, length):
        B, _, _ = patch_mask.shape
        device = patch_mask.device
        dtype = patch_mask.dtype
        token_ids = torch.arange(length, device=device)
        patch_ids = token_ids % self.num_patches
        self_edges = torch.eye(length, device=device, dtype=torch.bool)

        if self.patch_graph == 'same_patch':
            controlled_edges = (patch_ids[:, None] == patch_ids[None, :]) & (~self_edges)
        elif self.patch_graph == 'all_patches':
            controlled_edges = ~self_edges
        else:
            raise ValueError(f'Unsupported pcm_patch_graph: {self.patch_graph}')

        mask = torch.ones(B, length, length, device=device, dtype=dtype)
        mask = torch.where(controlled_edges.unsqueeze(0), patch_mask, mask)
        mask = 1.0 + self.strength * (mask - 1.0)
        return mask.unsqueeze(1).expand(B, self.n_heads, length, length)

    def forward(self, patch_series, length, is_training=False):
        if patch_series is None or self.n_vars <= 1 or self.strength <= 0:
            return None
        if patch_series.shape[1] != self.n_vars:
            raise ValueError(
                f'PCMGraphMask expected {self.n_vars} variables, '
                f'but got {patch_series.shape[1]}.'
            )
        expected_length = self.n_vars * self.num_patches
        if length != expected_length:
            raise ValueError(
                f'PCMGraphMask expected {expected_length} patch tokens, '
                f'but got {length}.'
            )
        prob = self._patch_probability(patch_series)
        patch_mask = self._sample_patch_mask(prob, is_training)
        eye = torch.eye(length, device=patch_mask.device, dtype=patch_mask.dtype).unsqueeze(0)
        patch_mask = torch.maximum(patch_mask, eye)
        return self._limit_to_patch_graph(patch_mask, length)


class GraphFilter(nn.Module):
    def __init__(self, dim, n_vars, n_heads=4, scale=None, dropout=0.):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.scale = dim ** (-0.5) if scale is None else scale
        self.dropout = nn.Dropout(dropout)
        self.graph_learner = GraphLearner(self.dim // self.n_heads, n_vars)
        self.graph_conv = GCN(self.dim, self.n_heads)

    def forward(self, x, alpha=0.5, pcm_mask=None):
        # x: [B, L, D]
        B, L, D = x.shape

        adj, loss = self.graph_learner(
            x.reshape(B, L, self.n_heads, -1).permute(0, 2, 1, 3),
            alpha,
        )  # [B, H, L, L]

        adj = torch.softmax(adj, dim=-1)
        if pcm_mask is not None:
            adj = adj * pcm_mask.to(device=adj.device, dtype=adj.dtype)
        adj = self.dropout(adj)
        out = self.graph_conv(adj, x)
        return out, loss  # [B, L, D]


class GraphBlock(nn.Module):
    def __init__(self, dim, n_vars, d_ff=None, n_heads=4, dropout=0.):
        super().__init__()
        self.dim = dim
        self.d_ff = dim * 4 if d_ff is None else d_ff
        self.gnn = GraphFilter(self.dim, n_vars, n_heads, dropout=dropout)
        self.norm1 = nn.LayerNorm(self.dim)
        self.ffn = nn.Sequential(
            nn.Linear(self.dim, self.d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.d_ff, self.dim),
        )
        self.norm2 = nn.LayerNorm(self.dim)

    def forward(self, x, alpha=0.5, pcm_mask=None):
        # x: [B, L, D], time_embed: [B, time_embed_dim]
        out, loss = self.gnn(self.norm1(x), alpha, pcm_mask)
        x = x + out
        x = x + self.ffn(self.norm2(x))
        return x, loss


class TimeFilter_Backbone(nn.Module):
    def __init__(
        self,
        hidden_dim,
        n_vars,
        d_ff=None,
        n_heads=4,
        n_blocks=3,
        dropout=0.,
        seq_len=96,
        num_patches=1,
        patch_len=1,
        use_pcm_graph=False,
        pcm_tau=1.0,
        pcm_hard=True,
        pcm_strength=1.0,
        pcm_patch_graph='all_patches',
        pcm_eval_threshold=0.0,
        pcm_num_prototypes=0,
        pcm_prototype_tau=1.0,
        pcm_prototype_mix=1.0,
        pcm_prototype_init_scale=0.02,
    ):
        super().__init__()
        self.dim = hidden_dim
        self.d_ff = self.dim * 2 if d_ff is None else d_ff
        # graph blocks
        self.blocks = nn.ModuleList([
            GraphBlock(self.dim, n_vars, self.d_ff, n_heads, dropout)
            for _ in range(n_blocks)
        ])
        self.n_blocks = n_blocks
        self.use_pcm_graph = bool(use_pcm_graph)
        self.pcm_graph_mask = PCMGraphMask(
            seq_len=seq_len,
            n_vars=n_vars,
            n_heads=n_heads,
            num_patches=num_patches,
            patch_len=patch_len,
            tau=pcm_tau,
            hard=pcm_hard,
            strength=pcm_strength,
            patch_graph=pcm_patch_graph,
            eval_threshold=pcm_eval_threshold,
            num_prototypes=pcm_num_prototypes,
            prototype_tau=pcm_prototype_tau,
            prototype_mix=pcm_prototype_mix,
            prototype_init_scale=pcm_prototype_init_scale,
        ) if self.use_pcm_graph else None

    def forward(self, x, alpha=0.5, is_training=False, patch_series=None):
        # x: [B, N, T]
        moe_loss = 0.0
        pcm_mask = None
        if self.pcm_graph_mask is not None:
            pcm_mask = self.pcm_graph_mask(patch_series, x.shape[1], is_training)
        for block in self.blocks:
            x, loss = block(x, alpha, pcm_mask)
            moe_loss += loss
        moe_loss /= self.n_blocks
        return x, moe_loss  # [B, N, T]
