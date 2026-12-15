"""TabDiff training with the paper's configuration (upstream tabdiff_configs.toml): denoiser with 2 transformer layers,
d_token 4, one head, feed-forward factor 32, MLP width 1024; learnable per-column schedules (rho_init 7, offset 5;
k_init -6, offset 1; sigma 0.002-80, eps 1e-5 / 1e-3), 50 sampling steps; AdamW lr 1e-3, no weight decay, batch 4096,
8000 epochs, ReduceLROnPlateau on the epoch loss (factor 0.9, patience 50), continuous-loss weight annealed linearly
from 1 to 0, EMA 0.997 of the denoiser and the schedules. The checkpoint kept is the EMA model with the lowest
training loss after epoch 4000 (the EMA loss is measured on one pass over the training rows).

Speed changes (same procedure): rows on the GPU sliced from one permutation per epoch (instead of a 4-worker
DataLoader), the training loss compiled (CUDA graphs), the network in bf16, fused AdamW and EMA, TF32, losses summed
on the GPU. Upstream's logging-only work is not done: the EMA loss before epoch 4000 (it is not used before), the
sample evaluation every 2000 epochs and the non-EMA best checkpoint (never used for sampling).

usage: python train.py --table magic [--gpu 0] [--work runs/tabdiff/magic]"""
import argparse
import copy
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
import common
from model import Precond, TabDiff, UniModMLP

EPOCHS, LR, BATCH, EMA, BEST_AFTER, TIMESTEPS = 8000, 1e-3, 4096, 0.997, 4000, 50
SCHEDULE = dict(sigma_min=0.002, sigma_max=80, rho_init=7.0, rho_offset=5.0, eps_max=1e-3, eps_min=1e-5, k_init=-6.0,
                k_offset=1.0)


def setup(table, device):
    """Training rows (numbers then category codes, as floats), the preprocessed table and the diffusion model."""
    (Xn, _), (Xc, _), categories, d_num, num_inv, int_inv, cat_inv = common.preprocess(table, inverse=True,
                                                                                        dequant='none')
    X = torch.cat((torch.tensor(Xn).float(), torch.tensor(Xc)), dim=1)
    categories = np.array(categories)
    net = UniModMLP(d_num, (categories + 1).tolist())  # + 1: the mask class
    diffusion = TabDiff(categories, d_num, Precond(net), TIMESTEPS, SCHEDULE, device)
    return X, (num_inv, int_inv, cat_inv), diffusion


@torch.no_grad()
def loss_pass(loss_fn, loader):
    """Mean losses over one pass of the training rows (upstream's compute_loss, used for the EMA model)."""
    total, n = 0.0, 0
    for x in loader:
        d, c = loss_fn(x)
        total = total + torch.stack([d, c]) * len(x)
        n += len(x)
    return np.around(np.array(total.tolist()) / n, 4)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--table', required=True)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--work', default=None)
    args = p.parse_args()
    work = common.work_dir('tabdiff', args.table, args.work)
    device = common.device_of(args.gpu)
    compile_on, bf16 = common.speedups(device)

    X, _, diffusion = setup(args.table, device)
    diffusion._denoise_fn.denoise_fn_F.bf16 = bf16
    print('parameters:', sum(p.numel() for p in diffusion.parameters()))
    loader = common.GPUBatches(X, BATCH, device)
    ema = copy.deepcopy(diffusion)  # the EMA denoiser and schedules
    for q in ema.parameters():
        q.requires_grad_(False)

    epochs = common.max_epochs(EPOCHS)
    # BREED_BUDGET b < 1 (equal-compute experiment): the EMA horizon and the start of best-model selection keep the
    # same share of the shortened run (rate .997 per epoch over 8000 epochs -> .997 ** (1 / b) over 8000 b epochs);
    # b = 1 gives the official values
    ema_rate, best_after = EMA ** (1 / common.budget()), round(BEST_AFTER * common.budget())
    optimizer = torch.optim.AdamW(diffusion.parameters(), lr=LR, weight_decay=0, fused=True)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.9, patience=50)
    compile_fn = (lambda f: torch.compile(f, mode='reduce-overhead')) if compile_on else (lambda f: f)
    loss_fn, ema_loss_fn = compile_fn(diffusion.mixed_loss), compile_fn(ema.mixed_loss)

    best, best_ema, saved = None, np.inf, False
    path = os.path.join(work, 'model.pt')
    t0, t_print = time.time(), None
    for epoch in range(epochs):
        diffusion.train()
        c_weight = 1.0 * (1 - epoch / epochs)  # annealed continuous-loss weight
        lr = optimizer.param_groups[0]['lr']
        total, n = 0.0, 0
        for x in loader:
            optimizer.zero_grad()
            d_loss, c_loss = loss_fn(x)
            (d_loss + c_weight * c_loss).backward()
            optimizer.step()
            total = total + torch.stack([d_loss.detach(), c_loss.detach()]) * len(x)
            n += len(x)
        mloss, gloss = np.around(np.array(total.tolist()) / n, 4)
        if np.isnan(gloss):
            raise SystemExit(f'NaN loss at epoch {epoch + 1}')
        scheduler.step(mloss + gloss)
        common.update_ema(ema.parameters(), diffusion.parameters(), rate=ema_rate)

        if epoch + 1 > best_after:
            ema.eval()
            ema_m, ema_g = loss_pass(ema_loss_fn, loader)
            if ema_m + ema_g < best_ema:
                best_ema = ema_m + ema_g
                best = {k: v.detach().clone() for k, v in ema.state_dict().items()}
        if best is not None and ((epoch + 1) % 500 == 0 or epoch + 1 == epochs):
            torch.save(best, path)
            saved = True
        if (epoch + 1) % 100 == 0 or (epoch < 200 and (epoch + 1) % 25 == 0):
            speed = f' ({(time.time() - t_print[0]) / (epoch - t_print[1]):.4f} s/epoch)' if t_print else ''
            t_print = (time.time(), epoch)
            print(f'epoch {epoch + 1}/{epochs} lr={lr} dloss={mloss:.4f} closs={gloss:.4f} best_ema={best_ema:.4f}{speed}',
                  flush=True)
    if not saved:  # a run shorter than BEST_AFTER epochs (short test runs): keep the last EMA model
        torch.save(ema.state_dict(), path)
    print(f'training: {(time.time() - t0) / 60:.2f} min')
