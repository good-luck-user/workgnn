import torch.nn as nn

from layers.PatchTST_layers import PatchTSTBackbone, SeriesDecomp


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        kwargs = dict(
            c_in=configs.enc_in, context_window=configs.seq_len, target_window=configs.pred_len,
            patch_len=configs.patch_len, stride=configs.stride, n_layers=configs.e_layers,
            d_model=configs.d_model, n_heads=configs.n_heads, d_ff=configs.d_ff,
            dropout=configs.dropout, fc_dropout=configs.fc_dropout, head_dropout=configs.head_dropout,
            padding_patch=configs.padding_patch, individual=configs.individual, revin=configs.revin,
            affine=configs.affine, subtract_last=configs.subtract_last,
        )
        self.decomposition = bool(configs.decomposition)
        if self.decomposition:
            self.decomp_module = SeriesDecomp(configs.kernel_size)
            self.model_res, self.model_trend = PatchTSTBackbone(**kwargs), PatchTSTBackbone(**kwargs)
        else:
            self.model = PatchTSTBackbone(**kwargs)

    def forward(self, x, is_training=False):
        if self.decomposition:
            residual, trend = self.decomp_module(x)
            out = self.model_res(residual.permute(0, 2, 1)) + self.model_trend(trend.permute(0, 2, 1))
        else:
            out = self.model(x.permute(0, 2, 1))
        return out.permute(0, 2, 1), x.new_zeros(())
