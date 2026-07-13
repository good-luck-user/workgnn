import os


COL_WIDTH = 34


def _bold(text):
    return "\033[1m" + text + "\033[0m"


def _has(args, name):
    return hasattr(args, name)


def _get(args, name, default=None):
    return getattr(args, name, default)


def _format(value):
    if isinstance(value, bool):
        return str(int(value))
    if value is None:
        return "-"
    return str(value)


def _join(args, names, sep='/'):
    return sep.join(_format(_get(args, name)) for name in names)


def _section(title, items, columns=2):
    items = [(label, value) for label, value in items if value is not None]
    if not items:
        return

    print(_bold(title))
    for start in range(0, len(items), columns):
        row = items[start:start + columns]
        cells = [f'{label}: {_format(value)}' for label, value in row]
        print('  ' + ''.join(cell.ljust(COL_WIDTH) for cell in cells).rstrip())
    print()


def _data_path(args):
    root_path = _get(args, 'root_path')
    data_path = _get(args, 'data_path')
    if not root_path:
        return data_path
    if not data_path:
        return root_path
    return os.path.join(root_path, data_path)


def _device(args):
    if not _get(args, 'use_gpu', False):
        return 'cpu'
    if _get(args, 'use_multi_gpu', False):
        return f"gpu:{_get(args, 'devices', '-')}"
    return f"gpu:{_get(args, 'gpu', 0)}"


def _model_items(args):
    model = _get(args, 'model', '')
    if model == 'AutoHFormer':
        return (
            'AutoHFormer',
            [
                ('hidden/window', _join(args, ['hidden_dim', 'window_size'])),
                ('gamma/beta', _join(args, ['gamma', 'beta'])),
                ('d_k/d_v', _join(args, ['d_k', 'd_v'])),
                ('decay', f"{_format(_get(args, 'attn_decay_type'))}@{_format(_get(args, 'attn_decay_scale'))}"),
                ('patch/stride', _join(args, ['patch_len', 'stride'])),
            ],
        )

    if model == 'iTransformer':
        return (
            'iTransformer',
            [
                ('class_strategy', _get(args, 'class_strategy')),
                ('use_norm', _get(args, 'use_norm')),
            ],
        )

    if model == 'DUET':
        return (
            'DUET',
            [
                ('CI/norm', _join(args, ['CI', 'norm'])),
                ('experts/k', _join(args, ['num_experts', 'k'])),
                ('hidden/fc_drop', _join(args, ['hidden_size', 'fc_dropout'])),
                ('patch_len', _get(args, 'patch_len')),
                ('noisy_gating', _get(args, 'noisy_gating')),
            ],
        )

    if model == 'PatchTST':
        return (
            'PatchTST',
            [
                ('patch/stride', _join(args, ['patch_len', 'stride'])),
                ('revin/affine', _join(args, ['revin', 'affine'])),
                ('head/fc_drop', _join(args, ['head_dropout', 'fc_dropout'])),
                ('decomp/kernel', _join(args, ['decomposition', 'kernel_size'])),
            ],
        )

    if model == 'TimeXer':
        return ('TimeXer', [('patch_len', _get(args, 'patch_len')), ('use_norm', _get(args, 'use_norm'))])

    if model == 'TimeFilter':
        return (
            'TimeFilter',
            [
                ('patch_len', _get(args, 'patch_len')),
                ('alpha/top_p', _join(args, ['alpha', 'top_p'])),
                ('pos', _get(args, 'pos')),
            ],
        )

    if model == 'PathFormer':
        return (
            'PathFormer',
            [
                ('layers/experts', f"{_get(args, 'layer_nums')}/{_format(_get(args, 'num_experts_list'))}"),
                ('nodes/k', _join(args, ['num_nodes', 'k'])),
                ('revin/residual', _join(args, ['revin', 'residual_connection'])),
                ('batch_norm', _get(args, 'batch_norm')),
                ('patch_sizes', _get(args, 'patch_size_list')),
            ],
        )

    items = [
        ('patch_len', _get(args, 'patch_len')),
        ('pos', _get(args, 'pos')),
        ('freq_filter', _get(args, 'use_frequency_filter')),
        ('temp_filter', _get(args, 'use_temporal_filter')),
        ('freq_heads', _get(args, 'num_freq_heads')),
        ('filter_scale', _get(args, 'filter_scale')),
        ('sparse_thres', _get(args, 'sparsity_threshold')),
    ]

    if _has(args, 'use_pcm_graph'):
        items.extend([
            ('pcm_graph', _get(args, 'use_pcm_graph')),
            ('pcm_strength', _get(args, 'pcm_strength')),
            ('pcm_hard', _get(args, 'pcm_hard')),
            ('pcm_scope', _get(args, 'pcm_patch_graph')),
            ('pcm_proto', _get(args, 'pcm_num_prototypes')),
            ('proto_tau/mix', _join(args, ['pcm_prototype_tau', 'pcm_prototype_mix'])),
        ])

    return ('Patch Graph Filter', items)


def print_args(args):
    _section('Experiment', [
        ('task', _get(args, 'task_name')),
        ('model', _get(args, 'model')),
        ('model_id', _get(args, 'model_id')),
        ('seed', _get(args, 'random_seed')),
    ])

    _section('Data', [
        ('data', _get(args, 'data')),
        ('path', _data_path(args)),
        ('features', _get(args, 'features')),
        ('target', _get(args, 'target')),
        ('freq', _get(args, 'freq')),
    ])

    if _get(args, 'task_name') in ['long_term_forecast', 'short_term_forecast']:
        _section('Forecast', [
            ('seq/label/pred', _join(args, ['seq_len', 'label_len', 'pred_len'])),
            ('enc/dec/out', _join(args, ['enc_in', 'dec_in', 'c_out'])),
        ])
    elif _get(args, 'task_name') == 'imputation':
        _section('Imputation', [('mask_rate', _get(args, 'mask_rate'))])
    elif _get(args, 'task_name') == 'anomaly_detection':
        _section('Anomaly Detection', [('anomaly_ratio', _get(args, 'anomaly_ratio'))])

    _section('Architecture', [
        ('d_model', _get(args, 'd_model')),
        ('n_heads', _get(args, 'n_heads')),
        ('e_layers', _get(args, 'e_layers')),
        ('d_ff', _get(args, 'd_ff')),
        ('dropout', _get(args, 'dropout')),
        ('embed', _get(args, 'embed')),
        ('activation', _get(args, 'activation')),
    ])

    title, items = _model_items(args)
    _section(title, items)

    _section('Training', [
        ('epochs', _get(args, 'train_epochs')),
        ('batch_size', _get(args, 'batch_size')),
        ('lr', _get(args, 'learning_rate')),
        ('patience', _get(args, 'patience')),
        ('loss', _get(args, 'loss')),
        ('lradj', _get(args, 'lradj')),
        ('itr', _get(args, 'itr')),
        ('amp', _get(args, 'use_amp')),
    ])

    _section('Runtime', [
        ('device', _device(args)),
        ('workers', _get(args, 'num_workers')),
    ])
