import torch
import torch.nn as nn

from layers.Embed import DataEmbedding_inverted, PositionalEmbedding
from layers.iTransformer_layers import AttentionLayer, FullAttention
from layers.TimeXer_layers import Encoder, EncoderLayer, EnEmbedding, FlattenHead


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.task_name = configs.task_name
        self.features = configs.features
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.use_norm = configs.use_norm
        self.patch_len = configs.patch_len
        self.patch_num = configs.seq_len // configs.patch_len
        self.n_vars = 1 if configs.features == 'MS' else configs.enc_in
        self.en_embedding = EnEmbedding(self.n_vars, configs.d_model, self.patch_len, configs.dropout, PositionalEmbedding(configs.d_model))
        self.ex_embedding = DataEmbedding_inverted(configs.seq_len, configs.d_model, configs.embed, configs.freq, configs.dropout)
        self.encoder = Encoder([
            EncoderLayer(
                AttentionLayer(FullAttention(False, configs.factor, attention_dropout=configs.dropout, output_attention=False), configs.d_model, configs.n_heads),
                AttentionLayer(FullAttention(False, configs.factor, attention_dropout=configs.dropout, output_attention=False), configs.d_model, configs.n_heads),
                configs.d_model, configs.d_ff, dropout=configs.dropout, activation=configs.activation,
            ) for _ in range(configs.e_layers)
        ], norm_layer=nn.LayerNorm(configs.d_model))
        self.head = FlattenHead(configs.enc_in, configs.d_model * (self.patch_num + 1), configs.pred_len, head_dropout=configs.dropout)

    def forecast_multi(self, x_enc, x_mark_enc):
        if self.use_norm:
            means = x_enc.mean(1, keepdim=True).detach()
            x_enc = x_enc - means
            stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x_enc = x_enc / stdev
        en_embed, n_vars = self.en_embedding(x_enc.permute(0, 2, 1))
        ex_embed = self.ex_embedding(x_enc, x_mark_enc)
        enc_out = self.encoder(en_embed, ex_embed).reshape(-1, n_vars, en_embed.shape[1], en_embed.shape[2]).permute(0, 1, 3, 2)
        dec_out = self.head(enc_out).permute(0, 2, 1)
        if self.use_norm:
            dec_out = dec_out * stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1) + means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)
        return dec_out

    def forecast(self, x_enc, x_mark_enc):
        if self.use_norm:
            means = x_enc.mean(1, keepdim=True).detach()
            x_enc = x_enc - means
            stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x_enc = x_enc / stdev
        en_embed, n_vars = self.en_embedding(x_enc[:, :, -1].unsqueeze(-1).permute(0, 2, 1))
        ex_embed = self.ex_embedding(x_enc[:, :, :-1], x_mark_enc)
        enc_out = self.encoder(en_embed, ex_embed).reshape(-1, n_vars, en_embed.shape[1], en_embed.shape[2]).permute(0, 1, 3, 2)
        dec_out = self.head(enc_out).permute(0, 2, 1)
        if self.use_norm:
            dec_out = dec_out * stdev[:, 0, -1:].unsqueeze(1).repeat(1, self.pred_len, 1) + means[:, 0, -1:].unsqueeze(1).repeat(1, self.pred_len, 1)
        return dec_out

    def forward(self, x_enc, x_mark_enc=None, is_training=False):
        if self.features == 'M':
            out = self.forecast_multi(x_enc, x_mark_enc)
        else:
            out = self.forecast(x_enc, x_mark_enc)
        return out[:, -self.pred_len:, :], x_enc.new_zeros(())
