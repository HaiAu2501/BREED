"""TabSyn sampling: as many rows as the training split, EDM sampler with 50 steps (upstream default), decoded by the
VAE decoder (argmax for categories) and mapped back to the table.

usage: python sample.py --table magic --out s0.csv [--gpu 0] [--work runs/tabsyn/magic] [--seed k]
       python sample.py --table magic --out samples/ --draws 20 [--first i --stride n]   (draw k uses seed k)"""
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common
from model import Decoder_model, MLPDiffusion, Model, sample
from train import D_TOKEN, FACTOR, N_HEAD, NUM_LAYERS

if __name__ == '__main__':
    p = common.sample_parser()
    p.add_argument('--steps', type=int, default=50)
    args = p.parse_args()
    work = common.work_dir('tabsyn', args.table, args.work)
    device = common.device_of(args.gpu)
    info = common.load_info(args.table)
    _, _, categories, d_numerical, num_inverse, cat_inverse = common.preprocess(args.table, inverse=True)

    train_z = torch.tensor(np.load(os.path.join(work, 'train_z.npy'))).float()[:, 1:, :]
    n, tokens, token_dim = train_z.shape
    train_z = train_z.reshape(n, tokens * token_dim)
    decoder = Decoder_model(NUM_LAYERS, d_numerical, categories, D_TOKEN, n_head=N_HEAD, factor=FACTOR)
    decoder.load_state_dict(torch.load(os.path.join(work, 'decoder.pt'), map_location='cpu'))
    model = Model(MLPDiffusion(train_z.shape[1], 1024)).to(device)
    model.load_state_dict(torch.load(os.path.join(work, 'model.pt'), map_location=device))

    for seed, path in common.draws(args):
        common.seed_all(seed)
        t0 = time.time()
        m = common.sample_size(args.table)
        x = sample(model.denoise_fn_D, m, train_z.shape[1], num_steps=args.steps, device=device)
        x = (x * 2 + train_z.mean(0).to(device)).float().cpu()
        with torch.no_grad():
            x_num, x_cat = decoder(x.reshape(m, -1, token_dim))
        syn_num = num_inverse(x_num.numpy())
        syn_cat = cat_inverse(torch.stack([c.argmax(dim=-1) for c in x_cat]).t().numpy())
        k = len(info['target_col_idx'])
        if info['task_type'] == 'regression':
            syn_target, syn_num = syn_num[:, :k], syn_num[:, k:]
        else:
            syn_target, syn_cat = syn_cat[:, :k], syn_cat[:, k:]
        common.to_dataframe(syn_num, syn_cat, syn_target, info).to_csv(path, index=False)
        print(f'{m} rows in {time.time() - t0:.1f} s -> {path}')
