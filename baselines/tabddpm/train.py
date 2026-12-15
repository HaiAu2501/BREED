"""TabDDPM training with the setting TabSyn's repository ships for every table (configs/<table>.toml there, all the
same apart from the data fields): MLP denoiser 1024-2048-2048-1024 (dropout 0, time embedding 1024), 1000 cosine
timesteps, MSE Gaussian loss, AdamW lr 0.0018098 (weight decay 5e-4 on Adult, 0 elsewhere), batch 4096, 100,000
steps with linear learning-rate decay to 0, final weights kept (upstream's EMA copy is never updated and unused).
Preprocessing: quantile-normalised numbers, ordinal categories, target joined (common.load_table).

Speed changes (same procedure): rows on the GPU in the same shuffling loader, the loss step compiled (CUDA graphs),
fused AdamW, TF32, the network in bf16, losses read every 1000 steps instead of every step.

usage: python train.py --table magic [--gpu 0] [--work runs/tabddpm/magic]"""
import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
import common
from model import GaussianMultinomialDiffusion, MLPDiffusion

# LR is 3e-4 for every table (upstream: 0.001809824563637657). At the upstream rate most ReLU units of the
# 1024-2048-2048-1024 denoiser die early (1-18% of layers 2-4 stay active) and sampling diverges on wide tables (News);
# at 3e-4 they stay active and News, Beijing and Magic samples stay in the data range. 3e-4 lies inside the range
# TabDDPM's own per-dataset tuning searches (1e-5 to 3e-3).
D_LAYERS, LR, STEPS, BATCH, TIMESTEPS = [1024, 2048, 2048, 1024], 3e-4, 100000, 4096, 1000


def setup(table, device):
    """Preprocessed table, category sizes K ([0] without categories), numerical width and the denoiser."""
    D = common.load_table(table)
    K = np.array([] if D.X_cat is None else common.categories_of(D.X_cat['train']))
    K = K if len(K) else np.array([0])
    n_num = D.X_num['train'].shape[1] if D.X_num is not None else 0
    model = MLPDiffusion(int(np.sum(K) + n_num), D_LAYERS).to(device)
    return D, K, n_num, model


def batches(X, batch_size):
    """TabDDPM's FastTensorDataLoader, endlessly: each pass permutes the rows (CPU generator, as upstream) and yields
    contiguous batches."""
    while True:
        Xp = X[torch.randperm(X.shape[0])]
        for i in range(0, X.shape[0], batch_size):
            yield Xp[i:i + batch_size]


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--table', required=True)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--work', default=None)
    args = p.parse_args()
    work = common.work_dir('tabddpm', args.table, args.work)
    device = common.device_of(args.gpu)
    compile_on, bf16 = common.speedups(device)

    D, K, n_num, model = setup(args.table, device)
    print('denoiser parameters:', sum(p.numel() for p in model.parameters()))
    X = torch.from_numpy(np.concatenate([D.X_num['train'], D.X_cat['train']], axis=1)).float().to(device)
    loader = batches(X, BATCH)
    diffusion = GaussianMultinomialDiffusion(K, n_num, model, TIMESTEPS, device=device).to(device)
    diffusion.train()
    model.bf16 = bf16

    steps = common.max_epochs(STEPS)  # BREED_MAX_EPOCHS = training steps here
    lr0 = LR
    optimizer = torch.optim.AdamW(diffusion.parameters(), lr=lr0, weight_decay=5e-4 if common.base_table(args.table) == 'adult' else 0.0,
                                  fused=True)
    loss_fn = torch.compile(diffusion.mixed_loss, mode='reduce-overhead') if compile_on else diffusion.mixed_loss
    chunk, t0 = [], time.time()
    for step in range(steps):
        optimizer.zero_grad()
        loss_multi, loss_gauss = loss_fn(next(loader))
        (loss_multi + loss_gauss).backward()
        optimizer.step()
        for g in optimizer.param_groups:  # linear decay, applied after the step as upstream
            g['lr'] = lr0 * (1 - step / steps)
        chunk.append(torch.stack([loss_multi.detach(), loss_gauss.detach()]))
        if (step + 1) % 1000 == 0 or step + 1 == steps:
            m, g = torch.stack(chunk)[-1].tolist()
            chunk = []
            print(f'step {step + 1}/{steps} mloss {m:.4f} gloss {g:.4f} ({(time.time() - t0) / (step + 1) * 1000:.2f} ms/step)',
                  flush=True)
            if np.isnan(g):
                raise SystemExit('NaN loss')
        if (step + 1) % 10000 == 0:
            torch.save(model.state_dict(), os.path.join(work, 'model.pt'))
    torch.save(model.state_dict(), os.path.join(work, 'model.pt'))
    print(f'training: {(time.time() - t0) / 60:.2f} min')
