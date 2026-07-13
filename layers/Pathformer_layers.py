import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.fft as fft
from einops import rearrange, reduce, repeat
from torch.distributions.normal import Normal
from torch.nn import init


class RevIN(nn.Module):
    def __init__(self, num_features, eps=1e-5, affine=True, subtract_last=False):
        super().__init__()
        self.num_features, self.eps = num_features, eps
        self.affine, self.subtract_last = affine, subtract_last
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
            x = (x - (self.last if self.subtract_last else self.mean)) / self.stdev
            if self.affine:
                x = x * self.affine_weight + self.affine_bias
            return x
        if mode != 'denorm':
            raise NotImplementedError
        if self.affine:
            x = (x - self.affine_bias) / (self.affine_weight + self.eps * self.eps)
        return x * self.stdev + (self.last if self.subtract_last else self.mean)


class SparseDispatcher:
    def __init__(self, num_experts, gates):
        self._gates, self._num_experts = gates, num_experts
        sorted_experts, index_sorted_experts = torch.nonzero(gates).sort(0)
        _, self._expert_index = sorted_experts.split(1, dim=1)
        self._batch_index = torch.nonzero(gates)[index_sorted_experts[:, 1], 0]
        self._part_sizes = (gates > 0).sum(0).tolist()
        gates_exp = gates[self._batch_index.flatten()]
        self._nonzero_gates = torch.gather(gates_exp, 1, self._expert_index)

    def dispatch(self, inp):
        return torch.split(inp[self._batch_index].squeeze(1), self._part_sizes, dim=0)

    def combine(self, expert_out, multiply_by_gates=True):
        stitched = torch.cat(expert_out, 0).exp()
        if multiply_by_gates:
            stitched = torch.einsum('ijkh,ik->ijkh', stitched, self._nonzero_gates)
        zeros = torch.zeros(self._gates.size(0), *expert_out[-1].shape[1:], requires_grad=True, device=stitched.device)
        combined = zeros.index_add(0, self._batch_index, stitched.float())
        combined[combined == 0] = np.finfo(float).eps
        return combined.log()


class MLP(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.fc = nn.Conv2d(input_size, output_size, kernel_size=(1, 1), bias=True)

    def forward(self, x):
        return self.fc(x)


class moving_avg(nn.Module):
    def __init__(self, kernel_size, stride):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x):
        front = x[:, 0:1, :].repeat(1, self.kernel_size - 1 - math.floor((self.kernel_size - 1) // 2), 1)
        end = x[:, -1:, :].repeat(1, math.floor((self.kernel_size - 1) // 2), 1)
        return self.avg(torch.cat([front, x, end], dim=1).permute(0, 2, 1)).permute(0, 2, 1)


class series_decomp_multi(nn.Module):
    def __init__(self, kernel_size):
        super().__init__()
        self.moving_avg = [moving_avg(kernel, stride=1) for kernel in kernel_size]
        self.layer = nn.Linear(1, len(kernel_size))

    def forward(self, x):
        means = torch.cat([func(x).unsqueeze(-1) for func in self.moving_avg], dim=-1)
        means = torch.sum(means * nn.Softmax(-1)(self.layer(x.unsqueeze(-1))), dim=-1)
        return x - means, means


class FourierLayer(nn.Module):
    def __init__(self, pred_len, k=None, low_freq=1, output_attention=False):
        super().__init__()
        self.pred_len, self.k = pred_len, k
        self.low_freq, self.output_attention = low_freq, output_attention

    def forward(self, x):
        batch_size, length, dim = x.shape
        x_freq = fft.rfft(x, dim=1)
        if length % 2 == 0:
            x_freq, freq = x_freq[:, self.low_freq:-1], fft.rfftfreq(length)[self.low_freq:-1]
        else:
            x_freq, freq = x_freq[:, self.low_freq:], fft.rfftfreq(length)[self.low_freq:]
        values, indices = torch.topk(x_freq.abs(), self.k, dim=1, largest=True, sorted=True)
        mesh_a, mesh_b = torch.meshgrid(torch.arange(batch_size), torch.arange(dim), indexing='ij')
        index_tuple = (mesh_a.unsqueeze(1), indices, mesh_b.unsqueeze(1))
        x_freq = x_freq[index_tuple]
        freq = repeat(freq, 'f -> b f d', b=batch_size, d=dim).to(x.device)
        freq = rearrange(freq[index_tuple], 'b f d -> b f () d')
        x_freq = torch.cat([x_freq, x_freq.conj()], dim=1)
        freq = torch.cat([freq, -freq], dim=1)
        times = rearrange(torch.arange(length + self.pred_len, dtype=torch.float), 't -> () () t ()').to(x.device)
        amp = rearrange(x_freq.abs() / length, 'b f d -> b f () d')
        phase = rearrange(x_freq.angle(), 'b f d -> b f () d')
        return reduce(amp * torch.cos(2 * math.pi * freq * times + phase), 'b f t d -> b t d', 'sum'), None


def positional_encoding(pe, learn_pe, q_len, d_model):
    if pe == 'zeros':
        value = torch.empty(q_len, d_model)
        nn.init.uniform_(value, -0.02, 0.02)
    else:
        raise ValueError(f'Unsupported positional encoding: {pe}')
    return nn.Parameter(value, requires_grad=learn_pe)


class Transpose(nn.Module):
    def __init__(self, *dims, contiguous=False):
        super().__init__()
        self.dims, self.contiguous = dims, contiguous

    def forward(self, x):
        x = x.transpose(*self.dims)
        return x.contiguous() if self.contiguous else x


class CustomLinear(nn.Module):
    def __init__(self, factorized):
        super().__init__()
        self.factorized = factorized

    def forward(self, inputs, weights, biases):
        if self.factorized:
            return torch.matmul(inputs.unsqueeze(3), weights).squeeze(3) + biases
        return torch.matmul(inputs, weights) + biases


class Intra_Patch_Attention(nn.Module):
    def __init__(self, d_model, factorized):
        super().__init__()
        self.head = 2
        if d_model % self.head != 0:
            raise ValueError('Hidden size is not divisible by the number of attention heads')
        self.head_size = d_model // self.head
        self.custom_linear = CustomLinear(factorized)

    def forward(self, query, key, value, weights_distinct, biases_distinct, weights_shared, biases_shared):
        batch_size = query.shape[0]
        key = self.custom_linear(key, weights_distinct[0], biases_distinct[0])
        value = self.custom_linear(value, weights_distinct[1], biases_distinct[1])
        query = torch.cat(torch.split(query, self.head_size, dim=-1), dim=0)
        key = torch.cat(torch.split(key, self.head_size, dim=-1), dim=0)
        value = torch.cat(torch.split(value, self.head_size, dim=-1), dim=0)
        attention = torch.matmul(query.permute(0, 2, 1, 3), key.permute(0, 2, 3, 1)) / self.head_size ** 0.5
        attention = torch.softmax(attention, dim=-1)
        x = torch.matmul(attention, value.permute(0, 2, 1, 3)).permute(0, 2, 1, 3)
        x = torch.cat(torch.split(x, batch_size, dim=0), dim=-1)
        if x.shape[0] == 0:
            x = x.repeat(1, 1, 1, int(weights_shared[0].shape[-1] / x.shape[-1]))
        x = self.custom_linear(x, weights_shared[0], biases_shared[0])
        x = torch.relu(x)
        return self.custom_linear(x, weights_shared[1], biases_shared[1]), attention


class ScaledDotProductAttention(nn.Module):
    def __init__(self, d_model, n_heads, attn_dropout=0.0, res_attention=False, lsa=False):
        super().__init__()
        self.attn_dropout = nn.Dropout(attn_dropout)
        self.res_attention = res_attention
        self.scale = nn.Parameter(torch.tensor((d_model // n_heads) ** -0.5), requires_grad=lsa)

    def forward(self, q, k, v, prev=None, key_padding_mask=None, attn_mask=None):
        scores = torch.matmul(q, k) * self.scale
        weights = self.attn_dropout(F.softmax(scores, dim=-1))
        return torch.matmul(weights, v), weights


class Inter_Patch_Attention(nn.Module):
    def __init__(self, d_model, out_dim, n_heads, d_k=None, d_v=None, res_attention=False, attn_dropout=0.0, proj_dropout=0.0, qkv_bias=True, lsa=False):
        super().__init__()
        self.n_heads = n_heads
        self.d_k = d_model // n_heads if d_k is None else d_k
        self.d_v = d_model // n_heads if d_v is None else d_v
        self.W_Q = nn.Linear(d_model, self.d_k * n_heads, bias=qkv_bias)
        self.W_K = nn.Linear(d_model, self.d_k * n_heads, bias=qkv_bias)
        self.W_V = nn.Linear(d_model, self.d_v * n_heads, bias=qkv_bias)
        self.res_attention = res_attention
        self.sdp_attn = ScaledDotProductAttention(d_model, n_heads, attn_dropout, res_attention, lsa)
        self.to_out = nn.Sequential(nn.Linear(n_heads * self.d_v, out_dim), nn.Dropout(proj_dropout))

    def forward(self, Q, K=None, V=None, prev=None, key_padding_mask=None, attn_mask=None):
        K, V = (Q if K is None else K), (Q if V is None else V)
        batch_size = Q.size(0)
        q = self.W_Q(Q).view(batch_size, Q.shape[1], self.n_heads, self.d_k).transpose(1, 2)
        k = self.W_K(K).view(batch_size, K.shape[1], self.n_heads, self.d_k).permute(0, 2, 3, 1)
        v = self.W_V(V).view(batch_size, V.shape[1], self.n_heads, self.d_v).transpose(1, 2)
        output, weights = self.sdp_attn(q, k, v, prev, key_padding_mask, attn_mask)
        output = output.transpose(1, 2).contiguous().view(batch_size, Q.shape[1], self.n_heads * self.d_v)
        return self.to_out(output), weights


class WeightGenerator(nn.Module):
    def __init__(self, in_dim, out_dim, mem_dim, num_nodes, factorized, number_of_weights=4):
        super().__init__()
        self.number_of_weights, self.mem_dim = number_of_weights, mem_dim
        self.num_nodes, self.factorized, self.out_dim = num_nodes, factorized, out_dim
        if factorized:
            self.memory = nn.Parameter(torch.randn(num_nodes, mem_dim), requires_grad=True).to('cpu')
            self.generator = nn.Sequential(nn.Linear(mem_dim, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 100))
            self.mem_dim = 10
            self.P = nn.ParameterList([nn.Parameter(torch.Tensor(in_dim, self.mem_dim)) for _ in range(number_of_weights)])
            self.Q = nn.ParameterList([nn.Parameter(torch.Tensor(self.mem_dim, out_dim)) for _ in range(number_of_weights)])
            self.B = nn.ParameterList([nn.Parameter(torch.Tensor(self.mem_dim ** 2, out_dim)) for _ in range(number_of_weights)])
        else:
            self.P = nn.ParameterList([nn.Parameter(torch.Tensor(in_dim, out_dim)) for _ in range(number_of_weights)])
            self.B = nn.ParameterList([nn.Parameter(torch.Tensor(1, out_dim)) for _ in range(number_of_weights)])
        self.reset_parameters()

    def reset_parameters(self):
        lists = [self.P, self.Q, self.B] if self.factorized else [self.P]
        for params in lists:
            for weight in params:
                init.kaiming_uniform_(weight, a=math.sqrt(5))
        if not self.factorized:
            for index in range(self.number_of_weights):
                fan_in, _ = init._calculate_fan_in_and_fan_out(self.P[index])
                bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
                init.uniform_(self.B[index], -bound, bound)

    def forward(self):
        if not self.factorized:
            return self.P, self.B
        memory = self.generator(self.memory.unsqueeze(1))
        bias = [torch.matmul(memory, self.B[i]).squeeze(1) for i in range(self.number_of_weights)]
        memory = memory.view(self.num_nodes, self.mem_dim, self.mem_dim)
        weights = [torch.matmul(torch.matmul(self.P[i], memory), self.Q[i]) for i in range(self.number_of_weights)]
        return weights, bias


class Transformer_Layer(nn.Module):
    def __init__(self, device, d_model, d_ff, num_nodes, patch_nums, patch_size, dynamic, factorized, layer_number, batch_norm):
        super().__init__()
        self.device, self.d_model, self.num_nodes = device, d_model, num_nodes
        self.dynamic, self.patch_nums, self.patch_size = dynamic, patch_nums, patch_size
        self.layer_number, self.batch_norm = layer_number, batch_norm
        self.intra_embeddings = nn.Parameter(torch.rand(patch_nums, 1, 1, num_nodes, 16))
        self.embeddings_generator = nn.ModuleList([nn.Sequential(nn.Linear(16, d_model)) for _ in range(patch_nums)])
        self.intra_d_model = d_model
        self.intra_patch_attention = Intra_Patch_Attention(d_model, factorized)
        self.weights_generator_distinct = WeightGenerator(d_model, d_model, 16, num_nodes, factorized, 2)
        self.weights_generator_shared = WeightGenerator(d_model, d_model, None, num_nodes, False, 2)
        self.intra_Linear = nn.Linear(patch_nums, patch_nums * patch_size)
        self.stride = patch_size
        self.inter_d_model = d_model * patch_size
        self.emb_linear = nn.Linear(self.inter_d_model, self.inter_d_model)
        self.W_pos = positional_encoding('zeros', True, patch_nums, self.inter_d_model)
        self.inter_patch_attention = Inter_Patch_Attention(self.inter_d_model, self.inter_d_model, d_model, self.inter_d_model // d_model, self.inter_d_model // d_model, proj_dropout=0.1)
        self.norm_attn = nn.Sequential(Transpose(1, 2), nn.BatchNorm1d(d_model), Transpose(1, 2))
        self.norm_ffn = nn.Sequential(Transpose(1, 2), nn.BatchNorm1d(d_model), Transpose(1, 2))
        self.d_ff = d_ff
        self.dropout = nn.Dropout(0.1)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(0.2), nn.Linear(d_ff, d_model))

    def forward(self, x):
        new_x, batch_size = x, x.size(0)
        shared_w, shared_b = self.weights_generator_shared()
        distinct_w, distinct_b = self.weights_generator_distinct()
        outputs = []
        for i in range(self.patch_nums):
            segment = x[:, i * self.patch_size:(i + 1) * self.patch_size]
            embedding = self.embeddings_generator[i](self.intra_embeddings[i]).expand(batch_size, -1, -1, -1)
            outputs.append(self.intra_patch_attention(embedding, torch.cat([embedding, segment], dim=1), torch.cat([embedding, segment], dim=1), distinct_w, distinct_b, shared_w, shared_b)[0])
        intra = torch.cat(outputs, dim=1).permute(0, 3, 2, 1)
        intra = self.intra_Linear(intra).permute(0, 3, 2, 1)
        patched = x.unfold(1, self.patch_size, self.stride).permute(0, 2, 1, 3, 4)
        b, nvar, patch_num, dim, patch_len = patched.shape
        patched = patched.reshape(b * nvar, patch_num, dim * patch_len)
        patched = self.dropout(self.emb_linear(patched) + self.W_pos)
        inter = self.inter_patch_attention(patched, patched, patched)[0]
        inter = inter.reshape(b, nvar, patch_num, self.patch_size, self.d_model).reshape(b, self.patch_size * self.patch_nums, nvar, self.d_model)
        out = new_x + intra + inter
        if self.batch_norm:
            out = self.norm_attn(out.reshape(b * nvar, self.patch_size * self.patch_nums, self.d_model))
        out = self.dropout(out)
        out = self.ff(out) + out
        if self.batch_norm:
            out = self.norm_ffn(out).reshape(b, self.patch_size * self.patch_nums, nvar, self.d_model)
        return out, None


class AMS(nn.Module):
    def __init__(self, input_size, output_size, num_experts, device, num_nodes=1, d_model=32, d_ff=64, dynamic=False, patch_size=(8, 6, 4, 2), noisy_gating=True, k=4, layer_number=1, residual_connection=1, batch_norm=False):
        super().__init__()
        self.num_experts, self.output_size, self.input_size, self.k = num_experts, output_size, input_size, k
        self.start_linear = nn.Linear(num_nodes, 1)
        self.seasonality_model = FourierLayer(pred_len=0, k=3)
        self.trend_model = series_decomp_multi([4, 8, 12])
        self.experts = nn.ModuleList([
            Transformer_Layer(device, d_model, d_ff, num_nodes, int(input_size / patch), patch, dynamic, True, layer_number, batch_norm)
            for patch in patch_size
        ])
        self.MLPs = nn.ModuleList()
        self.w_noise = nn.Linear(input_size, num_experts)
        self.w_gate = nn.Linear(input_size, num_experts)
        self.residual_connection = residual_connection
        self.end_MLP = MLP(input_size, output_size)
        self.noisy_gating = noisy_gating
        self.softplus, self.softmax = nn.Softplus(), nn.Softmax(1)
        self.register_buffer('mean', torch.tensor([0.0]))
        self.register_buffer('std', torch.tensor([1.0]))
        assert k <= num_experts

    @staticmethod
    def cv_squared(x):
        if x.shape[0] == 1:
            return torch.tensor([0], device=x.device, dtype=x.dtype)
        return x.float().var() / (x.float().mean() ** 2 + 1e-10)

    def noisy_top_k_gating(self, x, train, noise_epsilon=1e-2):
        x = self.start_linear(x).squeeze(-1)
        clean = self.w_gate(x)
        if self.noisy_gating and train:
            noise_std = self.softplus(self.w_noise(x)) + noise_epsilon
            logits = clean + torch.randn_like(clean) * noise_std
        else:
            logits, noise_std = clean, None
        top_logits, top_indices = logits.topk(min(self.k + 1, self.num_experts), dim=1)
        gates = torch.zeros_like(logits, requires_grad=True).scatter(1, top_indices[:, :self.k], self.softmax(top_logits[:, :self.k]))
        if self.noisy_gating and self.k < self.num_experts and train:
            flat = top_logits.flatten(); batch = clean.size(0); m = top_logits.size(1)
            positions = torch.arange(batch, device=clean.device) * m + self.k
            in_threshold = torch.gather(flat, 0, positions).unsqueeze(1)
            out_threshold = torch.gather(flat, 0, positions - 1).unsqueeze(1)
            normal = Normal(self.mean, self.std)
            is_in = logits > in_threshold
            load = torch.where(is_in, normal.cdf((clean - in_threshold) / noise_std), normal.cdf((clean - out_threshold) / noise_std)).sum(0)
        else:
            load = (gates > 0).sum(0)
        return gates, load

    def forward(self, x, loss_coef=1e-2):
        values = x[:, :, :, 0]
        _, trend = self.trend_model(values)
        seasonality, _ = self.seasonality_model(values)
        gates, load = self.noisy_top_k_gating(values + seasonality + trend, self.training)
        importance = gates.sum(0)
        balance_loss = (self.cv_squared(importance) + self.cv_squared(load)) * loss_coef
        dispatcher = SparseDispatcher(self.num_experts, gates)
        expert_inputs = dispatcher.dispatch(x)
        expert_outputs = [self.experts[i](expert_inputs[i])[0] for i in range(self.num_experts)]
        output = dispatcher.combine(expert_outputs)
        if self.residual_connection:
            output = output + x
        return output, balance_loss
