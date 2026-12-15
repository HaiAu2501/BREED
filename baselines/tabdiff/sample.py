"""TabDiff sampling from the kept EMA checkpoint: as many rows as the training split, 50 stochastic second-order steps,
batches of 10,000 rows, decoded back to the table.

usage: python sample.py --table magic --out s0.csv [--gpu 0] [--work runs/tabdiff/magic] [--seed k]
       python sample.py --table magic --out samples/ --draws 20 [--first i --stride n]   (draw k uses seed k)"""
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
import common
from train import setup

if __name__ == '__main__':
    p = common.sample_parser()
    p.add_argument('--batch', type=int, default=10000)
    args = p.parse_args()
    work = common.work_dir('tabdiff', args.table, args.work)
    device = common.device_of(args.gpu)
    compile_on, bf16 = common.speedups(device)
    info = common.load_info(args.table)

    _, (num_inv, int_inv, cat_inv), diffusion = setup(args.table, device)
    diffusion.load_state_dict(torch.load(os.path.join(work, 'model.pt'), map_location=device))
    diffusion.eval()
    diffusion._denoise_fn.denoise_fn_F.bf16 = bf16
    if compile_on:  # every batch has the same shape
        diffusion._denoise_fn = torch.compile(diffusion._denoise_fn)

    for seed, path in common.draws(args):
        common.seed_all(seed)
        t0 = time.time()
        x = diffusion.sample_all(common.sample_size(args.table), args.batch).numpy()
        if np.isnan(x).any():
            raise SystemExit('NaN in a sample')

        k = len(info['target_col_idx'])
        n_num = len(info['num_col_idx']) + (k if info['task_type'] == 'regression' else 0)
        syn_num = int_inv(num_inv(x[:, :n_num]).astype(np.float32)).astype(np.float32)
        syn_cat = cat_inv(x[:, n_num:])
        if info['task_type'] == 'regression':
            syn_target, syn_num = syn_num[:, :k], syn_num[:, k:]
        else:
            syn_target, syn_cat = syn_cat[:, :k], syn_cat[:, k:]
        common.to_dataframe(syn_num, syn_cat, syn_target, info).to_csv(path, index=False)
        print(f'{len(x)} rows in {time.time() - t0:.1f} s -> {path}')
