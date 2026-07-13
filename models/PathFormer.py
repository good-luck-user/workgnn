import torch.nn as nn

from layers.Pathformer_layers import AMS, RevIN


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.layer_nums = configs.layer_nums
        self.num_nodes = configs.num_nodes
        self.pre_len = configs.pred_len
        self.seq_len = configs.seq_len
        self.k = configs.k
        self.num_experts_list = configs.num_experts_list
        self.patch_size_list = configs.patch_size_list
        self.d_model = configs.d_model
        self.d_ff = configs.d_ff
        self.residual_connection = configs.residual_connection
        self.revin = configs.revin
        if self.revin:
            self.revin_layer = RevIN(configs.num_nodes, affine=False, subtract_last=False)
        self.start_fc = nn.Linear(1, self.d_model)
        self.AMS_lists = nn.ModuleList()
        self.device = configs.pathformer_device
        self.batch_norm = configs.batch_norm
        for index in range(self.layer_nums):
            self.AMS_lists.append(AMS(
                self.seq_len, self.seq_len, self.num_experts_list[index], self.device,
                k=self.k, num_nodes=self.num_nodes, patch_size=self.patch_size_list[index],
                noisy_gating=True, d_model=self.d_model, d_ff=self.d_ff,
                layer_number=index + 1, residual_connection=self.residual_connection,
                batch_norm=self.batch_norm,
            ))
        self.projections = nn.Sequential(nn.Linear(self.seq_len * self.d_model, self.pre_len))

    def forward(self, x, is_training=False):
        balance_loss = 0
        if self.revin:
            x = self.revin_layer(x, 'norm')
        out = self.start_fc(x.unsqueeze(-1))
        batch_size = x.shape[0]
        for layer in self.AMS_lists:
            out, aux_loss = layer(out)
            balance_loss += aux_loss
        out = out.permute(0, 2, 1, 3).reshape(batch_size, self.num_nodes, -1)
        out = self.projections(out).transpose(2, 1)
        if self.revin:
            out = self.revin_layer(out, 'denorm')
        return out, balance_loss
