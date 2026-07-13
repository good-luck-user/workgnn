from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from utils.tools import EarlyStopping, adjust_learning_rate, visual
from utils.metrics import metric
import torch
import torch.nn as nn
from torch import optim
from torch.optim import lr_scheduler
import os
import time
import warnings
import numpy as np

warnings.filterwarnings('ignore')


class Exp_Long_Term_Forecast(Exp_Basic):
    def __init__(self, args):
        super(Exp_Long_Term_Forecast, self).__init__(args)
        self.timefilter_masks = self._build_timefilter_masks() if args.model == 'TimeFilter' else None

    def _build_timefilter_masks(self):
        length = self.args.seq_len * self.args.c_out // self.args.patch_len
        n_patches = self.args.seq_len // self.args.patch_len
        indices = torch.arange(length, device=self.device)
        masks = []
        for k in range(length):
            spatial = ((indices % n_patches == k % n_patches) & (indices != k)).float()
            temporal = ((indices >= k // n_patches * n_patches) &
                        (indices < k // n_patches * n_patches + n_patches) &
                        (indices != k)).float()
            mixed = torch.ones(length, device=self.device) - spatial - temporal
            mixed[k] = 0.0
            masks.append(torch.stack([spatial, temporal, mixed], dim=0))
        return torch.stack(masks, dim=0)

    def _build_model(self):
        model = self.model_dict[self.args.model].Model(self.args).float()

        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag)
        return data_set, data_loader

    def _select_optimizer(self):
        model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate)
        return model_optim

    def _select_criterion(self):
        if self.args.model == 'PathFormer':
            return nn.L1Loss()
        loss_name = str(getattr(self.args, 'loss', 'MSE')).upper()
        if loss_name == 'MAE':
            return nn.L1Loss()
        if loss_name in ['HUBER', 'HUBERLOSS']:
            return nn.HuberLoss(delta=0.5)
        return nn.MSELoss()

    def _run_model(self, batch_x, batch_x_mark=None, is_training=False):
        if self.args.model == 'AutoHFormer':
            batch_x_mark = batch_x_mark.float().to(self.device) if batch_x_mark is not None else None
            return self.model(batch_x, batch_x_mark, is_training=is_training)
        if self.args.model == 'iTransformer':
            if 'PEMS' in self.args.data or 'Solar' in self.args.data:
                batch_x_mark = None
            else:
                batch_x_mark = batch_x_mark.float().to(self.device) if batch_x_mark is not None else None
            return self.model(batch_x, batch_x_mark, is_training=is_training)
        if self.args.model == 'DUET':
            return self.model(batch_x, is_training=is_training)
        if self.args.model == 'TimeXer':
            batch_x_mark = batch_x_mark.float().to(self.device) if batch_x_mark is not None else None
            return self.model(batch_x, batch_x_mark, is_training=is_training)
        if self.args.model == 'PatchTST':
            return self.model(batch_x, is_training=is_training)
        if self.args.model == 'TimeFilter':
            return self.model(batch_x, self.timefilter_masks, is_training=is_training)
        if self.args.model == 'PathFormer':
            return self.model(batch_x, is_training=is_training)
        return self.model(batch_x, is_training=is_training)
    
    def vali(self, vali_data, vali_loader, criterion):
        total_loss = []
        total_squared_error = 0.0
        total_elements = 0
        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(vali_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float()

                # encoder - decoder
                outputs, _ = self._run_model(batch_x, batch_x_mark, is_training=False)
                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

                if self.args.model in ['AutoHFormer', 'iTransformer', 'DUET', 'PathFormer', 'PatchTST', 'TimeFilter', 'TimeXer']:
                    loss = criterion(outputs, batch_y)
                    total_loss.append(loss.item())
                else:
                    pred = outputs.detach().cpu()
                    true = batch_y.detach().cpu()

                    squared_error = (pred - true) ** 2
                    total_squared_error += squared_error.sum().item()
                    total_elements += squared_error.numel()
        total_loss = (
            np.average(total_loss)
            if self.args.model in ['AutoHFormer', 'iTransformer', 'DUET', 'PathFormer', 'PatchTST', 'TimeFilter', 'TimeXer']
            else total_squared_error / total_elements
        )
        self.model.train()
        return total_loss

    def train(self, setting):
        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')
        test_data, test_loader = self._get_data(flag='test')

        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        time_now = time.time()

        train_steps = len(train_loader)
        early_stopping = EarlyStopping(
            patience=self.args.patience,
            verbose=True,
            save_best_only=self.args.model in ['AutoHFormer', 'iTransformer', 'DUET', 'PathFormer', 'PatchTST', 'TimeFilter', 'TimeXer'],
        )

        model_optim = self._select_optimizer()
        criterion = self._select_criterion()

        scheduler = None
        if self.args.model in ['PatchTST', 'PathFormer'] and self.args.lradj == 'TST':
            scheduler = lr_scheduler.OneCycleLR(
                optimizer=model_optim,
                steps_per_epoch=train_steps,
                pct_start=self.args.pct_start,
                epochs=self.args.train_epochs,
                max_lr=self.args.learning_rate,
            )

        if self.args.use_amp:
            scaler = torch.cuda.amp.GradScaler()

        for epoch in range(self.args.train_epochs):
            iter_count = 0
            train_loss = []

            self.model.train()
            epoch_time = time.time()
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(train_loader):
                iter_count += 1
                model_optim.zero_grad()
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                # encoder - decoder
                outputs, moe_loss = self._run_model(batch_x, batch_x_mark, is_training=True)

                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                if self.args.model in ['AutoHFormer', 'iTransformer']:
                    loss = criterion(outputs, batch_y)
                elif self.args.model == 'DUET':
                    loss = criterion(outputs, batch_y) + moe_loss
                elif self.args.model == 'PathFormer':
                    loss = criterion(outputs, batch_y) + moe_loss
                else:
                    alpha = 0.05
                    loss = criterion(outputs, batch_y) + alpha * moe_loss
                train_loss.append(loss.item())

                if (i + 1) % 100 == 0:
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()

                if self.args.use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(model_optim)
                    scaler.update()
                else:
                    loss.backward()
                    model_optim.step()

                if scheduler is not None:
                    adjust_learning_rate(model_optim, epoch + 1, self.args, scheduler=scheduler, printout=False)
                    scheduler.step()

            print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))
            train_loss = np.average(train_loss)
            vali_loss = self.vali(vali_data, vali_loader, criterion)
            test_loss = self.vali(test_data, test_loader, criterion)

            print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f} Test Loss: {4:.7f}".format(
                epoch + 1, train_steps, train_loss, vali_loss, test_loss))
            early_stopping(vali_loss, self.model, path)
            if early_stopping.early_stop:
                print("Early stopping")
                break

            if scheduler is None:
                adjust_learning_rate(model_optim, epoch + 1, self.args)
            else:
                print('Updating learning rate to {}'.format(scheduler.get_last_lr()[0]))

        best_model_path = path + '/' + 'checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path))

        return self.model

    def test(self, setting, test=0):
        test_data, test_loader = self._get_data(flag='test')
        if test:
            print('loading model')
            self.model.load_state_dict(torch.load(os.path.join('./checkpoints/' + setting, 'checkpoint.pth')))

        preds = []
        trues = []
        inputs = []

        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                # encoder - decoder
                outputs, _ = self._run_model(batch_x, batch_x_mark, is_training=False)

                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, :]
                batch_y = batch_y[:, -self.args.pred_len:, :].to(self.device)
                outputs = outputs.detach().cpu().numpy()
                batch_y = batch_y.detach().cpu().numpy()
                batch_x = batch_x.detach().cpu().numpy()
                if test_data.scale and self.args.inverse:
                    shape = outputs.shape
                    outputs = test_data.inverse_transform(outputs.squeeze(0)).reshape(shape)
                    batch_y = test_data.inverse_transform(batch_y.squeeze(0)).reshape(shape)
        
                outputs = outputs[:, :, f_dim:]
                batch_y = batch_y[:, :, f_dim:]
                batch_x = batch_x[:, :, f_dim:]

                input_ = batch_x
                pred = outputs
                true = batch_y

                inputs.append(input_)
                preds.append(pred)
                trues.append(true)

        inputs = np.concatenate(inputs, axis=0)
        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)
        inputs = inputs.reshape(-1, inputs.shape[-2], inputs.shape[-1])
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
        
        # result save
        folder_path = './results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)
        
        mae, mse, rmse, mape, mspe = metric(preds, trues)
        print('mse:{}, mae:{}'.format(mse, mae))
        f = open("result_long_term_forecast.txt", 'a')
        f.write(setting + "  \n")
        f.write('mse:{}, mae:{}'.format(mse, mae))
        f.write('\n')
        f.write('\n')
        f.close()

        # np.save(folder_path + 'metrics.npy', np.array([mae, mse, rmse, mape, mspe]))
        # np.save(folder_path + 'input.npy', inputs)
        # np.save(folder_path + 'pred.npy', preds)
        # np.save(folder_path + 'true.npy', trues)

        return
