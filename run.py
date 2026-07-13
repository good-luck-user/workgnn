import argparse
import os
import sys
import torch
from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
from exp.exp_short_term_forecasting import Exp_Short_Term_Forecast
from utils.print_args import print_args
import random
import numpy as np

if __name__ == '__main__':
    fix_seed = 2021
    random.seed(fix_seed)
    torch.manual_seed(fix_seed)
    np.random.seed(fix_seed)

    parser = argparse.ArgumentParser(description='PatchTST')

    # basic config
    parser.add_argument('--task_name', type=str, default='long_term_forecast',
                        help='task name, options:[long_term_forecast, short_term_forecast, imputation, classification, anomaly_detection]')
    parser.add_argument('--is_training', type=int, required=True, default=1, help='status')
    parser.add_argument('--model_id', type=str, required=True, default='test', help='model id')
    parser.add_argument('--model', type=str, required=True, default='PatchTST',
                        help='model name, options: [Autoformer, Transformer, TimesNet]')
    parser.add_argument('--random_seed', type=int, default=2021, help='random seed')

    # data loader
    parser.add_argument('--data', type=str, required=True, default='ETTh1', help='dataset type')
    parser.add_argument('--root_path', type=str, default='./data/', help='root path of the data file')
    parser.add_argument('--data_path', type=str, default='ETTh1.csv', help='data file')
    parser.add_argument('--features', type=str, default='M',
                        help='forecasting task, options:[M, S, MS]; M:multivariate predict multivariate, S:univariate predict univariate, MS:multivariate predict univariate')
    parser.add_argument('--target', type=str, default='OT', help='target feature in S or MS task')
    parser.add_argument('--freq', type=str, default='h',
                        help='freq for time features encoding, options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly], you can also use more detailed freq like 15min or 3h')
    parser.add_argument('--checkpoints', type=str, default='./checkpoints/', help='location of model checkpoints')

    # forecasting task
    parser.add_argument('--seq_len', type=int, default=96, help='input sequence length')
    parser.add_argument('--label_len', type=int, default=48, help='start token length')
    parser.add_argument('--pred_len', type=int, default=96, help='prediction sequence length')
    parser.add_argument('--seasonal_patterns', type=str, default='Monthly', help='subset for M4')
    parser.add_argument('--inverse', action='store_true', help='inverse output data', default=False)

    # inputation task
    parser.add_argument('--mask_rate', type=float, default=0.25, help='mask ratio')

    # anomaly detection task
    parser.add_argument('--anomaly_ratio', type=float, default=0.25, help='prior anomaly ratio percent')

    # model define
    parser.add_argument('--top_k', type=int, default=5, help='for TimesBlock')
    parser.add_argument('--num_kernels', type=int, default=6, help='for Inception')
    parser.add_argument('--enc_in', type=int, default=7, help='encoder input size')
    parser.add_argument('--dec_in', type=int, default=7, help='decoder input size')
    parser.add_argument('--c_out', type=int, default=7, help='output size')
    parser.add_argument('--d_model', type=int, default=512, help='dimension of model')
    parser.add_argument('--n_heads', type=int, default=4, help='num of heads')
    parser.add_argument('--e_layers', type=int, default=2, help='num of encoder layers')
    parser.add_argument('--d_layers', type=int, default=1, help='num of decoder layers')
    parser.add_argument('--d_ff', type=int, default=2048, help='dimension of fcn')
    parser.add_argument('--moving_avg', type=int, default=25, help='window size of moving average')
    parser.add_argument('--factor', type=int, default=1, help='attn factor')
    parser.add_argument('--pos', type=int, choices=[0, 1], default=1, help='Positional Embedding. Set pos to 0 or 1')
    parser.add_argument('--distil', action='store_false',
                        help='whether to use distilling in encoder, using this argument means not using distilling',
                        default=True)
    parser.add_argument('--dropout', type=float, default=0.1, help='dropout')
    parser.add_argument('--embed', type=str, default='timeF',
                        help='time features encoding, options:[timeF, fixed, learned]')
    parser.add_argument('--activation', type=str, default='gelu', help='activation')
    parser.add_argument('--output_attention', action='store_true', help='whether to output attention in ecoder')
    parser.add_argument('--channel_independence', type=int, default=1,
                        help='0: channel dependence 1: channel independence for FreTS model')
    parser.add_argument('--decomp_method', type=str, default='moving_avg',
                        help='method of series decompsition, only support moving_avg or dft_decomp')
    parser.add_argument('--use_norm', type=int, default=1, help='whether to use normalize; True 1 False 0')
    parser.add_argument('--class_strategy', type=str, default='projection',
                        help='projection strategy for inverted-token transformer models')
    parser.add_argument('--down_sampling_layers', type=int, default=0, help='num of down sampling layers')
    parser.add_argument('--down_sampling_window', type=int, default=1, help='down sampling window size')
    parser.add_argument('--down_sampling_method', type=str, default='avg',
                        help='down sampling method, only support avg, max, conv')
    parser.add_argument('--window_size', type=int, default=32, help='AutoHFormer local attention window size')
    parser.add_argument('--gamma', type=float, default=0.5, help='AutoHFormer temporal attention decay initialization')
    parser.add_argument('--d_k', type=int, default=None, help='AutoHFormer key projection dimension per head')
    parser.add_argument('--d_v', type=int, default=None, help='AutoHFormer value projection dimension per head')
    parser.add_argument('--hidden_dim', type=int, default=64, help='AutoHFormer hidden dimension')
    parser.add_argument('--beta', type=float, default=0.1, help='AutoHFormer attention bias parameter')
    parser.add_argument('--attn_decay_type', type=str, default='powerLaw', help='AutoHFormer attention decay type')
    parser.add_argument('--attn_decay_scale', type=float, default=0.5, help='AutoHFormer attention decay scale')
    parser.add_argument('--stride', type=int, default=8, help='AutoHFormer patch stride')

    # PatchTST
    parser.add_argument('--head_dropout', type=float, default=0.0, help='PatchTST prediction head dropout')
    parser.add_argument('--padding_patch', type=str, default='end', help='PatchTST patch padding mode')
    parser.add_argument('--revin', type=int, choices=[0, 1], default=1, help='enable PatchTST RevIN')
    parser.add_argument('--affine', type=int, choices=[0, 1], default=0, help='enable affine PatchTST RevIN')
    parser.add_argument('--subtract_last', type=int, choices=[0, 1], default=0, help='PatchTST RevIN subtract last value')
    parser.add_argument('--decomposition', type=int, choices=[0, 1], default=0, help='enable PatchTST decomposition')
    parser.add_argument('--kernel_size', type=int, default=25, help='PatchTST decomposition kernel size')
    parser.add_argument('--individual', type=int, choices=[0, 1], default=0, help='use an individual PatchTST head per channel')
    parser.add_argument('--pct_start', type=float, default=0.3, help='PatchTST OneCycleLR warmup ratio')

    # PathFormer
    parser.add_argument('--num_nodes', type=int, default=7, help='PathFormer number of variables')
    parser.add_argument('--layer_nums', type=int, default=3, help='PathFormer AMS layer count')
    parser.add_argument('--num_experts_list', type=int, nargs='+', default=[4, 4, 4], help='PathFormer experts per AMS layer')
    parser.add_argument('--patch_size_list', type=int, nargs='+', default=[16, 12, 8, 32, 12, 8, 6, 4, 8, 6, 4, 2], help='flattened PathFormer patch sizes')
    parser.add_argument('--drop', type=float, default=0.1, help='PathFormer dropout ratio')
    parser.add_argument('--residual_connection', type=int, choices=[0, 1], default=0, help='enable PathFormer AMS residual connection')
    parser.add_argument('--metric', type=str, default='mae', help='PathFormer training metric')
    parser.add_argument('--batch_norm', type=int, choices=[0, 1], default=0, help='enable PathFormer batch normalization')

    # DUET
    parser.add_argument('--fc_dropout', type=float, default=0.2, help='DUET linear head dropout')
    parser.add_argument('--hidden_size', type=int, default=256, help='DUET router hidden size')
    parser.add_argument('--num_experts', type=int, default=4, help='DUET number of temporal experts')
    parser.add_argument('--noisy_gating', type=int, choices=[0, 1], default=1, help='enable DUET noisy top-k gating')
    parser.add_argument('--k', type=int, default=1, help='DUET top-k experts per sample')
    parser.add_argument('--CI', type=int, choices=[0, 1], default=1, help='DUET channel-independent temporal expert mode')
    parser.add_argument('--norm', type=int, choices=[0, 1], default=1, help='DUET benchmark normalization flag')
    parser.add_argument('--normalization', type=int, choices=[0, 1], default=1, help='DUET dataset-level normalization flag')
    
    # PPCG
    parser.add_argument('--patch_len', type=int, default=16, help='length of patch')
    parser.add_argument('--alpha', type=float, default=0.1, help='KNN for Graph Construction')
    parser.add_argument('--top_p', type=float, default=0.5, help='TimeFilter dynamic routing threshold')
    parser.add_argument('--use_patch_filters', type=int, default=1, help='deprecated: default switch for both patch filters')
    parser.add_argument('--use_frequency_filter', type=int, choices=[0, 1], default=None, help='enable patch-level FrequencyFilter')
    parser.add_argument('--use_temporal_filter', type=int, choices=[0, 1], default=None, help='enable patch-level temporal filter')
    parser.add_argument('--num_freq_heads', type=int, default=2, help='number of frequency filter heads')
    parser.add_argument('--filter_scale', type=float, default=0.02, help='initialization scale for patch filters')
    parser.add_argument('--sparsity_threshold', type=float, default=0.01, help='soft shrinkage threshold in frequency filters')
    parser.add_argument('--use_pcm_graph', type=int, choices=[0, 1], default=0,
                        help='enable standalone DUET-style PCM graph mask')
    parser.add_argument('--pcm_strength', type=float, default=1.0,
                        help='strength of PCM graph mask, 0 means no effect and 1 means full mask')
    parser.add_argument('--pcm_tau', type=float, default=1.0, help='temperature for PCM Gumbel Softmax')
    parser.add_argument('--pcm_hard', type=int, choices=[0, 1], default=1,
                        help='use hard binary PCM samples during training')
    parser.add_argument('--pcm_patch_graph', type=str, choices=['same_patch', 'all_patches'], default='all_patches',
                        help='control same-index patch-token edges or all patch-token edges')
    parser.add_argument('--pcm_eval_threshold', type=float, default=0.0,
                        help='if >0, binarize PCM probabilities by this threshold during evaluation')
    parser.add_argument('--pcm_num_prototypes', type=int, default=0,
                        help='number of learnable spectral prototypes for prototype-based PCM; 0 disables it')
    parser.add_argument('--pcm_prototype_tau', type=float, default=1.0,
                        help='temperature for soft assignment from patch tokens to PCM prototypes')
    parser.add_argument('--pcm_prototype_mix', type=float, default=1.0,
                        help='blend ratio of prototype PCM with pairwise PCM, 1 means prototype-only')
    parser.add_argument('--pcm_prototype_init_scale', type=float, default=0.02,
                        help='initialization scale for learnable PCM prototypes')

    # optimization
    parser.add_argument('--num_workers', type=int, default=1, help='data loader num workers')
    parser.add_argument('--itr', type=int, default=1, help='experiments times')
    parser.add_argument('--train_epochs', type=int, default=10, help='train epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='batch size of train input data')
    parser.add_argument('--patience', type=int, default=3, help='early stopping patience')
    parser.add_argument('--learning_rate', type=float, default=0.0001, help='optimizer learning rate')
    parser.add_argument('--des', type=str, default='test', help='exp description')
    parser.add_argument('--loss', type=str, default='MSE', help='loss function')
    parser.add_argument('--lradj', type=str, default='cosine', help='adjust learning rate')
    parser.add_argument('--use_amp', action='store_true', help='use automatic mixed precision training', default=False)

    # GPU
    parser.add_argument('--use_gpu', type=bool, default=True, help='use gpu')
    parser.add_argument('--gpu', type=int, default=0, help='gpu')
    parser.add_argument('--use_multi_gpu', action='store_true', help='use multiple gpus', default=False)
    parser.add_argument('--devices', type=str, default='0,1,2,3', help='device ids of multile gpus')

    # de-stationary projector params
    parser.add_argument('--p_hidden_dims', type=int, nargs='+', default=[128, 128],
                        help='hidden layer dimensions of projector (List)')
    parser.add_argument('--p_hidden_layers', type=int, default=2, help='number of hidden layers in projector')

     # metrics (dtw)
    parser.add_argument('--use_dtw', type=bool, default=False, 
                        help='the controller of using dtw metric (dtw is time consuming, not suggested unless necessary)')
    
    # Augmentation
    parser.add_argument('--augmentation_ratio', type=int, default=0, help="How many times to augment")
    parser.add_argument('--seed', type=int, default=2, help="Randomization seed")
    parser.add_argument('--jitter', default=False, action="store_true", help="Jitter preset augmentation")
    parser.add_argument('--scaling', default=False, action="store_true", help="Scaling preset augmentation")
    parser.add_argument('--permutation', default=False, action="store_true", help="Equal Length Permutation preset augmentation")
    parser.add_argument('--randompermutation', default=False, action="store_true", help="Random Length Permutation preset augmentation")
    parser.add_argument('--magwarp', default=False, action="store_true", help="Magnitude warp preset augmentation")
    parser.add_argument('--timewarp', default=False, action="store_true", help="Time warp preset augmentation")
    parser.add_argument('--windowslice', default=False, action="store_true", help="Window slice preset augmentation")
    parser.add_argument('--windowwarp', default=False, action="store_true", help="Window warp preset augmentation")
    parser.add_argument('--rotation', default=False, action="store_true", help="Rotation preset augmentation")
    parser.add_argument('--spawner', default=False, action="store_true", help="SPAWNER preset augmentation")
    parser.add_argument('--dtwwarp', default=False, action="store_true", help="DTW warp preset augmentation")
    parser.add_argument('--shapedtwwarp', default=False, action="store_true", help="Shape DTW warp preset augmentation")
    parser.add_argument('--wdba', default=False, action="store_true", help="Weighted DBA preset augmentation")
    parser.add_argument('--discdtw', default=False, action="store_true", help="Discrimitive DTW warp preset augmentation")
    parser.add_argument('--discsdtw', default=False, action="store_true", help="Discrimitive shapeDTW warp preset augmentation")
    parser.add_argument('--extra_tag', type=str, default="", help="Anything extra")

    lradj_was_set = any(
        arg == '--lradj' or arg.startswith('--lradj=') for arg in sys.argv
    )
    random_seed_was_set = any(
        arg == '--random_seed' or arg.startswith('--random_seed=') for arg in sys.argv
    )
    n_heads_was_set = any(
        arg == '--n_heads' or arg.startswith('--n_heads=') for arg in sys.argv
    )
    num_workers_was_set = any(
        arg == '--num_workers' or arg.startswith('--num_workers=') for arg in sys.argv
    )
    pct_start_was_set = any(
        arg == '--pct_start' or arg.startswith('--pct_start=') for arg in sys.argv
    )
    args = parser.parse_args()
    if args.model == 'AutoHFormer' and not lradj_was_set:
        args.lradj = 'type3'
    if args.model == 'DUET' and not lradj_was_set:
        args.lradj = 'type3'
    if args.model == 'TimeXer':
        if not lradj_was_set:
            args.lradj = 'type1'
        if not num_workers_was_set:
            args.num_workers = 10
    if args.model == 'PathFormer':
        if not lradj_was_set:
            args.lradj = 'TST'
        if not random_seed_was_set:
            args.random_seed = 1024
        if not num_workers_was_set:
            args.num_workers = 10
        if not pct_start_was_set:
            args.pct_start = 0.4
        if len(args.num_experts_list) != args.layer_nums:
            parser.error('--num_experts_list must contain one value per PathFormer layer')
        if len(args.patch_size_list) % args.layer_nums != 0:
            parser.error('--patch_size_list length must be divisible by --layer_nums')
        args.patch_size_list = np.array(args.patch_size_list).reshape(args.layer_nums, -1).tolist()
    if args.model == 'iTransformer':
        if not lradj_was_set:
            args.lradj = 'type1'
        if not random_seed_was_set:
            args.random_seed = 2023
        if not n_heads_was_set:
            args.n_heads = 8
        if not num_workers_was_set:
            args.num_workers = 10
    random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)
    np.random.seed(args.random_seed)
    args.use_gpu = True if torch.cuda.is_available() and args.use_gpu else False
    args.pathformer_device = torch.device('cuda:{}'.format(args.gpu) if args.use_gpu else 'cpu')

    if args.use_gpu and args.use_multi_gpu:
        args.devices = args.devices.replace(' ', '')
        device_ids = args.devices.split(',')
        args.device_ids = [int(id_) for id_ in device_ids]
        args.gpu = args.device_ids[0]

    print('Args in experiment:')
    print_args(args)

    if args.task_name == 'long_term_forecast':
        Exp = Exp_Long_Term_Forecast
    elif args.task_name == 'short_term_forecast':
        Exp = Exp_Short_Term_Forecast
    else:
        Exp = Exp_Long_Term_Forecast

    def tag_value(value):
        return str(value).replace('-', 'm').replace('.', 'p')

    if args.model == 'AutoHFormer':
        method_tag = 'ahf_hd{}_ws{}_gm{}_dk{}_dv{}_bt{}_ad{}_as{}_pa{}_st{}'.format(
            args.hidden_dim,
            args.window_size,
            tag_value(args.gamma),
            args.d_k,
            args.d_v,
            tag_value(args.beta),
            args.attn_decay_type,
            tag_value(args.attn_decay_scale),
            args.patch_len,
            args.stride,
        )
    elif args.model == 'iTransformer':
        method_tag = 'itr_cs{}_un{}'.format(
            args.class_strategy,
            args.use_norm,
        )
    elif args.model == 'DUET':
        method_tag = 'duet_ci{}_ne{}_k{}_pa{}_fd{}_hs{}_ng{}_nm{}'.format(
            args.CI,
            args.num_experts,
            args.k,
            args.patch_len,
            tag_value(args.fc_dropout),
            args.hidden_size,
            args.noisy_gating,
            args.norm,
        )
    elif args.model == 'PatchTST':
        method_tag = 'ptst_pa{}_st{}_rv{}_af{}_sl{}_dc{}_ks{}_id{}_fd{}_hd{}'.format(
            args.patch_len, args.stride, args.revin, args.affine, args.subtract_last,
            args.decomposition, args.kernel_size, args.individual,
            tag_value(args.fc_dropout), tag_value(args.head_dropout),
        )
    elif args.model == 'TimeXer':
        method_tag = 'tx_pa{}_un{}'.format(args.patch_len, args.use_norm)
    elif args.model == 'TimeFilter':
        method_tag = 'tf_pa{}_al{}_tp{}_ps{}'.format(
            args.patch_len,
            tag_value(args.alpha),
            tag_value(args.top_p),
            args.pos,
        )
    elif args.model == 'PathFormer':
        patch_tag = '-'.join(str(value) for layer in args.patch_size_list for value in layer)
        method_tag = 'path_ln{}_ne{}_k{}_ps{}_rv{}_rc{}_bn{}'.format(
            args.layer_nums,
            '-'.join(str(value) for value in args.num_experts_list),
            args.k,
            patch_tag,
            args.revin,
            args.residual_connection,
            args.batch_norm,
        )
    else:
        method_tag = 'pa{}_pf{}_ff{}_tf{}_pcm{}_ps{}_pg{}_pk{}_pt{}_pm{}'.format(
            args.patch_len,
            args.use_patch_filters,
            args.use_frequency_filter,
            args.use_temporal_filter,
            args.use_pcm_graph,
            tag_value(args.pcm_strength),
            args.pcm_patch_graph,
            args.pcm_num_prototypes,
            tag_value(args.pcm_prototype_tau),
            tag_value(args.pcm_prototype_mix),
        )

    if args.is_training:
        for ii in range(args.itr):
            # setting record of experiments
            exp = Exp(args)  # set experiments
            setting = '{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_fc{}_eb{}_dt{}_{}_{}_{}'.format(
                args.task_name,
                args.model_id,
                args.model,
                args.data,
                args.features,
                args.seq_len,
                args.label_len,
                args.pred_len,
                args.d_model,
                args.n_heads,
                args.e_layers,
                args.d_layers,
                args.d_ff,
                args.factor,
                args.embed,
                args.distil,
                method_tag,
                args.des, ii)

            print('>>>>>>>start training : {}>>>>>>>>>>>>>>>>>>>>>>>>>>'.format(setting))
            exp.train(setting)

            print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
            exp.test(setting)
            del exp 
            torch.cuda.empty_cache()
            
    else:
        ii = 0
        setting = '{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_fc{}_eb{}_dt{}_{}_{}_{}'.format(
            args.task_name,
            args.model_id,
            args.model,
            args.data,
            args.features,
            args.seq_len,
            args.label_len,
            args.pred_len,
            args.d_model,
            args.n_heads,
            args.e_layers,
            args.d_layers,
            args.d_ff,
            args.factor,
            args.embed,
            args.distil,
            method_tag,
            args.des, ii)

        exp = Exp(args)  # set experiments
        print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
        exp.test(setting, test=1)
        del exp 
        torch.cuda.empty_cache()
