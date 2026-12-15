"""TabDDPM sampling: as many rows as the training split, upstream's 1000-step ancestral sampler (batches of at most
10,000 rows, split into equal batches), decoded back to the table.

usage: python sample.py --table magic --out s0.csv [--gpu 0] [--work runs/tabddpm/magic] [--seed k]
       python sample.py --table magic --out samples/ --draws 20 [--first i --stride n]   (draw k uses seed k)"""
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
import common
from model import GaussianMultinomialDiffusion
from train import TIMESTEPS, setup

if __name__ == '__main__':
    p = common.sample_parser()
    p.add_argument('--batch', type=int, default=10000)
    args = p.parse_args()
    work = common.work_dir('tabddpm', args.table, args.work)
    device = common.device_of(args.gpu)
    compile_on, bf16 = common.speedups(device)
    info = common.load_info(args.table)

    D, K, n_num, model = setup(args.table, 'cpu')
    model.load_state_dict(torch.load(os.path.join(work, 'model.pt'), map_location='cpu'))
    diffusion = GaussianMultinomialDiffusion(K, n_num, model, TIMESTEPS, device=device).to(device).eval()
    model.bf16 = bf16
    step = torch.compile(diffusion.sample_step) if compile_on else diffusion.sample_step

    for seed, path in common.draws(args):
        common.seed_all(seed)
        n = common.sample_size(args.table)
        batch = -(-n // -(-n // args.batch))  # equal batches that add up to n
        t0, parts, done = time.time(), [], 0
        while done < n:
            x = diffusion.sample(batch, step)
            if x.isnan().any():
                raise SystemExit('NaN in a sample')
            parts.append(x)
            done += x.shape[0]
        x = torch.cat(parts, dim=0)[:n].numpy()

        k = len(info['target_col_idx'])
        n_num_cols = len(info['num_col_idx']) + (k if info['task_type'] == 'regression' else 0)
        num_inverse = D.num_transform.inverse_transform if D.num_transform is not None else np.asarray
        syn_num = num_inverse(x[:, :n_num_cols]).astype(np.float32)
        syn_cat = D.cat_transform.inverse_transform(x[:, n_num_cols:])
        if info['task_type'] == 'regression':
            syn_target, syn_num = syn_num[:, :k], syn_num[:, k:]
        else:
            syn_target, syn_cat = syn_cat[:, :k], syn_cat[:, k:]
        common.to_dataframe(syn_num, syn_cat, syn_target, info).to_csv(path, index=False)
        print(f'{n} rows in {time.time() - t0:.1f} s -> {path}')
