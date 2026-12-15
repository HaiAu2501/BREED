"""TabDLM training (cell tokens, model.py) with the authors' settings for the TabDLM-170M family (scripts/configs.json
upstream): batch 64, AdamW (lr 4e-4, betas 0.9 / 0.98, weight decay 1e-4 except biases), cosine schedule with 10%
warm-up, gradient norm clipped at 1, numerical loss weight ramped up over the first 2000 steps, 60 epochs (80 on
Adult, 120 on Shoppers). Backbone from scratch: 12 blocks of width 256, 4 heads, conditioning 128 (size chosen here:
about the 11M parameters of the other generators). Seed 111 as upstream.

Data (as upstream's dataset class): numerical columns (and a regression target) filled with the training mean and
quantile-normalised per column (normal output, seed 111); categorical columns (and a classification target) become one
token per distinct training value.

Speed changes (same procedure): rows on the GPU, the incomplete last batch of an epoch left out (fixed shapes), the
whole loss compiled into CUDA graphs (forward and backward), bf16 backbone, fused AdamW, TF32.

usage: python train.py --table magic [--gpu 0] [--work runs/tabdlm/magic]"""
import argparse
import math
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import QuantileTransformer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
import common
from model import CellDLM

EPOCHS = {'adult': 80, 'shoppers': 120}  # 60 elsewhere
BATCH, LR, WARMUP_RATIO, WARM, SEED = 64, 4e-4, 0.1, 2000, 111
SIZE = dict(blocks=12, hidden=256, heads=4, cond=128)


class Table:
    """The training split: numerical cells (normalised) and categorical cells (per-column value indices)."""

    def __init__(self, table):
        info = common.load_info(table)
        names = info['column_names']
        self.num_cols = [names[i] for i in info['num_col_idx']]
        if info['task_type'] == 'regression':
            self.num_cols += [names[i] for i in info['target_col_idx']]
        self.cat_cols = [c for c in names if c not in self.num_cols]
        self.names = names
        df = pd.read_csv(os.path.join(common.data_dir(table), 'train.csv'))
        self.train = df
        self.qt, num = {}, []
        for col in self.num_cols:
            x = pd.to_numeric(df[col], errors='coerce')
            x = x.fillna(x.mean() if not pd.isna(x.mean()) else 0.0).to_numpy().reshape(-1, 1)
            self.qt[col] = QuantileTransformer(output_distribution='normal', n_quantiles=max(min(len(x) // 30, 1000), 10),
                                               subsample=int(1e9), random_state=SEED).fit(x)
            num.append(self.qt[col].transform(x).ravel())
        self.num = torch.tensor(np.stack(num, 1) if num else np.zeros((len(df), 0)), dtype=torch.float32)
        # categorical values as strings, as upstream (a missing value is the value 'nan'); original spelling kept
        text = {c: df[c].astype(str) for c in self.cat_cols}
        self.vocab = [sorted(text[c].unique()) for c in self.cat_cols]
        self.original = [dict(zip(text[c], df[c])) for c in self.cat_cols]
        offsets = np.cumsum([0] + [len(v) for v in self.vocab])[:-1]
        codes = [text[c].map({v: i for i, v in enumerate(vs)}).to_numpy() + o
                 for c, vs, o in zip(self.cat_cols, self.vocab, offsets)]
        self.cat = torch.tensor(np.stack(codes, 1) if codes else np.zeros((len(df), 0)), dtype=torch.long)


def build(table, device):
    return CellDLM(len(table.num_cols), table.vocab, **SIZE).to(device)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--table', required=True)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--work', default=None)
    args = p.parse_args()
    work = common.work_dir('tabdlm', args.table, args.work)
    device = common.device_of(args.gpu)
    compile_on, bf16 = common.speedups(device)
    torch.manual_seed(SEED)

    table = Table(args.table)
    x_num, cat = table.num.to(device), table.cat.to(device)
    model = build(table, device).train()
    model.dlm.bf16 = bf16
    n = len(cat)
    batch = min(BATCH, n)
    per_epoch = n // batch
    epochs = EPOCHS.get(common.base_table(args.table), 60)
    total = max(1, round(per_epoch * epochs * common.budget()))  # BREED_BUDGET: equal-compute experiment
    max_steps = common.max_epochs(0)  # BREED_MAX_EPOCHS = optimiser steps here (short test runs)
    params = [q for q in model.parameters() if q.requires_grad]
    print(f'{len(table.num_cols)} numerical + {len(table.cat_cols)} categorical cells, {model.n_values} values, '
          f'{sum(q.numel() for q in params)} trainable parameters, {total} steps', flush=True)
    decay = [q for name, q in model.named_parameters() if q.requires_grad and 'bias' not in name]
    no_decay = [q for name, q in model.named_parameters() if q.requires_grad and 'bias' in name]
    optimizer = torch.optim.AdamW([{'params': decay, 'weight_decay': 1e-4}, {'params': no_decay, 'weight_decay': 0.0}],
                                  lr=LR, betas=(0.9, 0.98), eps=1e-8, fused=True)
    warm = int(total * WARMUP_RATIO)  # = transformers.get_cosine_schedule_with_warmup(optimizer, warm, total)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: step / max(1, warm) if step < warm else
                                                  max(0.0, 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))))
    loss_fn = torch.compile(model.loss, mode='reduce-overhead') if compile_on else model.loss  # CUDA graphs

    step, t0 = 0, time.time()
    sums = torch.zeros(2, device=device)
    done = False
    for epoch in range(epochs):
        order = torch.randperm(n, device=device)[:per_epoch * batch].view(per_epoch, batch)
        for idx in order:
            cat_loss, num_loss = loss_fn(x_num[idx], cat[idx])
            (cat_loss + min(1.0, step / WARM) * num_loss).backward()
            sums += torch.stack([cat_loss.detach(), num_loss.detach()])
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            step += 1
            if step % 100 == 0:
                c, m = (sums / 100).tolist()
                print(f'epoch {epoch} step {step}/{total} num_loss {m:.4f} cat_loss {c:.4f} '
                      f'({(time.time() - t0) / 100 * 1000:.1f} ms/step)', flush=True)
                sums.zero_()
                t0 = time.time()
            if step in (max_steps, total):  # total < the epochs' steps only under BREED_BUDGET
                done = True
                break
        if done:
            break
    torch.save(model.state_dict(), os.path.join(work, 'model.pt'))
    with open(os.path.join(work, 'vocab.pkl'), 'wb') as f:
        pickle.dump(table.vocab, f)
    print(f'saved {work}')
