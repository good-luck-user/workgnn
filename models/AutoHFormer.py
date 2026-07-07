import torch
import torch.nn as nn

from layers.AutoHFormer_layers import AutoHFormerAttentionLayer, Encoder, EncoderLayer
from layers.Embed import DataEmbedding_inverted


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.output_attention = getattr(configs, 'output_attention', False)
        self.use_norm = bool(getattr(configs, 'use_norm', 1))
        self.n_vars = configs.enc_in

        self.enc_embedding = DataEmbedding_inverted(
            configs.seq_len,
            configs.d_model,
            configs.embed,
            configs.freq,
            configs.dropout,
        )
        self.class_strategy = getattr(configs, 'class_strategy', 'projection')

        d_keys = getattr(configs, 'd_k', None)
        d_values = getattr(configs, 'd_v', None)
        window_size = getattr(configs, 'window_size', 32)
        gamma = getattr(configs, 'gamma', 0.5)

        self.encoder = Encoder(
            [
                EncoderLayer(
                    AutoHFormerAttentionLayer(
                        configs.d_model,
                        configs.n_heads,
                        d_keys=d_keys,
                        d_values=d_values,
                        dropout=configs.dropout,
                        window_size=window_size,
                        gamma=gamma,
                    ),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation,
                )
                for _ in range(configs.e_layers)
            ],
            norm_layer=nn.LayerNorm(configs.d_model),
        )
        self.projector = nn.Linear(configs.d_model, configs.pred_len, bias=True)

    def forecast(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None):
        if self.use_norm:
            means = x_enc.mean(1, keepdim=True).detach()
            x_enc = x_enc - means
            stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x_enc = x_enc / stdev

        _, _, n_vars = x_enc.shape
        enc_out = self.enc_embedding(x_enc, x_mark_enc)
        enc_out, attns = self.encoder(enc_out, attn_mask=None)
        dec_out = self.projector(enc_out).permute(0, 2, 1)[:, :, :n_vars]

        if self.use_norm:
            dec_out = dec_out * stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)
            dec_out = dec_out + means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)

        return dec_out, attns

    def forward(
        self,
        x_enc,
        x_mark_enc=None,
        x_dec=None,
        x_mark_dec=None,
        mask=None,
        is_training=False,
        target=None,
    ):
        dec_out, _ = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
        moe_loss = dec_out.new_zeros(())
        return dec_out[:, -self.pred_len:, :], moe_loss
