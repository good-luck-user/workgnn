import torch.nn as nn

from layers.DUET_layers import DUETBackbone


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self._prepare_config(configs)
        self.pred_len = configs.pred_len
        self.backbone = DUETBackbone(configs)

    @staticmethod
    def _prepare_config(configs):
        defaults = {
            "hidden_size": 256,
            "freq": "h",
            "factor": 1,
            "activation": "gelu",
            "output_attention": False,
            "patch_len": 16,
            "stride": 8,
            "period_len": 4,
            "dropout": 0.2,
            "fc_dropout": 0.2,
            "moving_avg": 25,
            "num_experts": 4,
            "noisy_gating": True,
            "k": 1,
            "CI": True,
            "norm": True,
            "parallel_strategy": "DP",
        }
        for name, value in defaults.items():
            if not hasattr(configs, name):
                setattr(configs, name, value)

        configs.CI = bool(configs.CI)
        configs.norm = bool(configs.norm)
        configs.noisy_gating = bool(configs.noisy_gating)
        configs.horizon = configs.pred_len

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
        output, importance_loss = self.backbone(x_enc)
        return output[:, -self.pred_len:, :], importance_loss
