"""TabPC training (Scassola et al., arXiv:2603.23016; github.com/april-tools/tabpc, commit b821a47, Apache-2.0) with
the authors' tuned settings (train_scripts/pc_sota.py): the training rows go through the preprocessing pipeline
(preprocess.py), 10% of them (random) are held out for validation, and the circuit (model.py) is fitted by maximum
likelihood with RAdam (lr 0.25 on Adult, Beijing, Diabetes, 0.1 elsewhere), batch 512 (256 on Magic), up to 150
epochs, ReduceLROnPlateau on the validation loss (patience 0, factor 0.85, min lr 2e-4), early stopping after 10
epochs without a relative improvement of 1e-4. Seed 0, as the authors' runs.

Size: the number of units is reduced so that every circuit has about 11M parameters, the
size of the other network generators (authors' units in UNITS_FULL; BREED_TABPC_SIZE=full restores them). Tables
outside the TabPC paper get the most common tuned values (2048 units, batch 512, lr 0.1).

Upstream keeps a reference to the state_dict of the best validation epoch and loads it at the end; a state_dict holds
the live tensors, so the model it restores is the one of the last epoch. That is what the authors' runs used, and so
does this script.

Speed changes (same procedure): batches sliced from one permutation of the rows on the GPU, TF32, the RAdam update
compiled, losses summed on the GPU; no FLOP counter, plots, full-size test sample or scoring after training.

usage: python train.py --table magic [--gpu 0] [--work runs/tabpc/magic] [--count]"""
import argparse
import os
import pickle
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
from cirkit.backend.torch.queries import IntegrateQuery

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
import common
from model import compile_circuit, symbolic_circuit
from preprocess import Pipeline

# table: (units of the authors, batch size, learning rate)
TUNED = {'adult': (4096, 512, 0.25), 'beijing': (4096, 512, 0.25), 'diabetes': (2048, 512, 0.25),
         'default': (512, 512, 0.1), 'magic': (2048, 256, 0.1), 'news': (1024, 512, 0.1), 'shoppers': (2048, 512, 0.1)}
UNITS_11M = {'adult': 636, 'default': 473, 'shoppers': 551, 'magic': 856, 'beijing': 757, 'news': 306, 'diabetes': 430,
             'abalone': 956, 'wine': 760, 'drybean': 650, 'bank': 660, 'gesture': 455}
EPOCHS, PATIENCE, VALIDATION = 150, 10, 0.10


def setup(table, units=None):
    """Seeded preprocessing, train / validation split and the symbolic circuit (as upstream, seed 0 first)."""
    torch.manual_seed(0), np.random.seed(0), random.seed(0)
    full_units, batch, lr = TUNED.get(common.base_table(table), (2048, 512, 0.1))
    if units is None:
        units = full_units if os.environ.get('BREED_TABPC_SIZE') == 'full' else UNITS_11M[common.base_table(table)]
    df = pd.read_csv(os.path.join(common.data_dir(table), 'train.csv'))
    pipe = Pipeline()
    x, types = pipe.fit_transform(df)
    perm = torch.randperm(x.shape[0])
    k = int(x.shape[0] * (1 - VALIDATION))
    x_train, x_val = x[perm[:k]], x[perm[k:]]
    data = torch.vstack([x_train, x_val])  # the circuit structure is fitted on all rows (upstream default)
    return dict(df_rows=len(df), pipe=pipe, types=types, symbolic=symbolic_circuit(data, types, units), batch=batch,
                lr=lr, units=units), x_train, x_val


def improved(old, new, threshold=1e-4):
    return old == float('inf') or (old - new) / abs(old) > threshold


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--table', required=True)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--work', default=None)
    p.add_argument('--units', type=int, default=None)
    p.add_argument('--count', action='store_true', help='print the number of parameters and stop')
    args = p.parse_args()
    device = common.device_of(args.gpu)
    compile_on, _ = common.speedups(device)
    t0 = time.time()
    state, x_train, x_val = setup(args.table, args.units)
    circuit = compile_circuit(state['symbolic']).to(device)
    n_params = sum(q.numel() for q in circuit.parameters())
    print(f"units {state['units']}, parameters {n_params}", flush=True)
    if args.count:
        raise SystemExit
    work = common.work_dir('tabpc', args.table, args.work)

    nll = lambda x: -circuit(x).sum()
    if x_train.isnan().any() or x_val.isnan().any():  # inflated values became NaN: integrate those cells out
        marginal = IntegrateQuery(circuit)
        nll = lambda x: -marginal(torch.nan_to_num(x, nan=0.0), integrate_vars=x.isnan()).sum()
    train = common.GPUBatches(x_train, state['batch'], device)
    val = common.GPUBatches(x_val, state['batch'], device, shuffle=False)
    optimizer = torch.optim.RAdam(circuit.parameters(), lr=state['lr'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=0, factor=0.85, min_lr=2e-4)
    step = optimizer.step
    if compile_on:  # the same RAdam update compiled (RAdam has no fused kernel); lr as a tensor for the scheduler
        for g in optimizer.param_groups:
            g['capturable'], g['lr'] = True, torch.tensor(float(g['lr']), device=device)
        step = torch.compile(optimizer.step)

    epochs = common.max_epochs(EPOCHS)
    best, since_best, trailing_nans = float('inf'), 0, 0
    for epoch in range(epochs):
        te = time.time()
        circuit.train()
        total = torch.zeros((), device=device)
        optimizer.zero_grad()
        for x in train:
            loss = nll(x)
            loss.backward()
            step()
            optimizer.zero_grad()
            total += loss.detach()
        with torch.no_grad():
            v = float(sum(nll(x) for x in val)) / len(x_val)
        tr = float(total) / len(x_train)
        if improved(best, v):
            best, since_best = v, 0
        since_best += 1
        trailing_nans = 0 if np.isfinite(v) else trailing_nans + 1
        scheduler.step(v)
        print(f"epoch {epoch + 1} lr {float(optimizer.param_groups[0]['lr']):.2e} train {tr:.4f} val {v:.4f} "
              f"({time.time() - te:.2f} s)", flush=True)
        if since_best > PATIENCE:
            print(f'early stop: no improvement for {since_best} epochs')
            break
        if trailing_nans >= PATIENCE:
            print(f'early stop: validation loss not finite for {trailing_nans} epochs')
            break

    torch.save(circuit.cpu().state_dict(), os.path.join(work, 'circuit.pt'))
    with open(os.path.join(work, 'model.pkl'), 'wb') as f:
        pickle.dump({k: state[k] for k in ('df_rows', 'pipe', 'types', 'symbolic', 'units')}, f)
    print(f'training: {(time.time() - t0) / 60:.2f} min')
