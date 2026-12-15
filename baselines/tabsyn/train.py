"""TabSyn training (Zhang et al., ICLR 2024; github.com/amazon-science/tabsyn, cb5ac0f): the VAE, then the latent
diffusion model, with upstream's settings (VAE: 4000 epochs, batch 4096, Adam 1e-3, beta from 1e-2 decayed x0.7 down
to 1e-5 when the validation loss stalls for 10 epochs, best epoch by validation CE; diffusion: up to 10001 epochs,
batch 4096, Adam 1e-3, ReduceLROnPlateau(0.9, 20), early stop after 500 epochs without a better training loss).

Speed changes (same procedure): rows kept on the GPU (common.GPUBatches), compiled steps (CUDA graphs), fused Adam,
TF32, the denoiser in bf16, losses summed on the GPU (one synchronisation per epoch), best weights kept in memory and
written every 500 / 1000 epochs and at the end.

usage: python train.py --table magic [--gpu 0] [--work runs/tabsyn/magic]"""
import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import ReduceLROnPlateau

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common
from model import Decoder_model, Encoder_model, MLPDiffusion, Model, Model_VAE

D_TOKEN, N_HEAD, FACTOR, NUM_LAYERS = 4, 1, 32, 2


def vae_loss(X_num, X_cat, Recon_X_num, Recon_X_cat, mu_z, logvar_z):
    ce = nn.CrossEntropyLoss()
    mse_loss = (X_num - Recon_X_num).pow(2).mean()
    ce_loss, acc, total = 0, 0, 0
    for idx, x_cat in enumerate(Recon_X_cat):
        ce_loss += ce(x_cat, X_cat[:, idx])
        acc += (x_cat.argmax(dim=-1) == X_cat[:, idx]).float().sum()
        total += x_cat.shape[0]
    ce_loss /= (idx + 1)
    kld = -0.5 * torch.mean((1 + logvar_z - mu_z.pow(2) - logvar_z.exp()).mean(-1).mean())
    return mse_loss, ce_loss, kld, acc / total


def train_vae(args, device, compile_on):
    (X_train_num, X_test_num), (X_train_cat, X_test_cat), categories, d_numerical = common.preprocess(args.table)
    X_train_num, X_test_num = torch.tensor(X_train_num).float(), torch.tensor(X_test_num).float()
    X_train_cat, X_test_cat = torch.tensor(X_train_cat), torch.tensor(X_test_cat)
    # a category only the test split has gets code n_categories, out of range for the embedding (Diabetes)
    X_test_cat = torch.minimum(X_test_cat, torch.tensor(categories) - 1)
    X_test_num, X_test_cat = X_test_num.to(device), X_test_cat.to(device)
    loader = common.GPUBatches([X_train_num, X_train_cat], 4096, device)

    model = Model_VAE(NUM_LAYERS, d_numerical, categories, D_TOKEN, n_head=N_HEAD, factor=FACTOR, bias=True).to(device)
    pre_encoder = Encoder_model(NUM_LAYERS, d_numerical, categories, D_TOKEN, n_head=N_HEAD, factor=FACTOR).to(device).eval()
    pre_decoder = Decoder_model(NUM_LAYERS, d_numerical, categories, D_TOKEN, n_head=N_HEAD, factor=FACTOR).to(device).eval()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=0, fused=True)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.95, patience=10)

    def forward_loss(x_num, x_cat):
        return vae_loss(x_num, x_cat, *model(x_num, x_cat))
    if compile_on:
        forward_loss = torch.compile(forward_loss, mode='reduce-overhead')

    path = os.path.join(args.work, 'vae.pt')
    beta, best, patience, best_state, t0 = 1e-2, float('inf'), 0, None, time.time()
    for epoch in range(common.max_epochs(4000)):
        model.train()
        s_ce = s_mse = s_kl = 0.0
        count = 0
        for x_num, x_cat in loader:
            optimizer.zero_grad()
            mse, ce, kld, acc = forward_loss(x_num, x_cat)
            acc = acc.clone()  # graph outputs are overwritten by the next compiled call
            (mse + ce + beta * kld).backward()
            optimizer.step()
            n = x_num.shape[0]
            count += n
            s_ce, s_mse, s_kl = s_ce + ce.detach() * n, s_mse + mse.detach() * n, s_kl + kld.detach() * n
        model.eval()
        with torch.no_grad():
            v_mse, v_ce, v_kl, v_acc = forward_loss(X_test_num, X_test_cat)
            val = v_ce.item()
            scheduler.step(val)
            if val < best:
                best, patience = val, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                patience += 1
                if patience == 10 and beta > 1e-5:
                    beta *= 0.7
        if (epoch + 1) % 500 == 0:
            torch.save(best_state, path)
        if (epoch + 1) % 100 == 0 or (epoch < 200 and (epoch + 1) % 25 == 0):
            print(f'vae epoch {epoch + 1}: beta {beta:.6f} train mse {float(s_mse) / count:.4f} ce {float(s_ce) / count:.4f}'
                  f' kl {float(s_kl) / count:.4f}, val mse {v_mse.item():.4f} ce {val:.4f} acc {v_acc.item():.4f}'
                  f' ({(time.time() - t0) / (epoch + 1):.3f} s/epoch)', flush=True)
    torch.save(best_state, path)
    print(f'VAE: {(time.time() - t0) / 60:.2f} min')

    # the encoder of the best VAE embeds the training rows (the diffusion model's data)
    with torch.no_grad():
        pre_encoder.load_weights(model)
        pre_decoder.load_weights(model)
        torch.save(pre_encoder.state_dict(), os.path.join(args.work, 'encoder.pt'))
        torch.save(pre_decoder.state_dict(), os.path.join(args.work, 'decoder.pt'))
        train_z = pre_encoder(X_train_num.to(device), X_train_cat.to(device)).detach().cpu().numpy()
        np.save(os.path.join(args.work, 'train_z.npy'), train_z)


def train_diffusion(args, device, compile_on, bf16):
    train_z = torch.tensor(np.load(os.path.join(args.work, 'train_z.npy'))).float()[:, 1:, :]
    train_z = train_z.reshape(train_z.shape[0], -1)
    mean = train_z.mean(0)
    loader = common.GPUBatches(((train_z - mean) / 2).float(), 4096, device)

    denoise_fn = MLPDiffusion(train_z.shape[1], 1024).to(device)
    print('denoiser parameters:', sum(p.numel() for p in denoise_fn.parameters()))
    model = Model(denoise_fn).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=0, fused=True)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.9, patience=20)
    model.train()
    if compile_on:
        model.compile(mode='reduce-overhead')  # in place: state_dict keys unchanged
    denoise_fn.bf16 = bf16

    path = os.path.join(args.work, 'model.pt')
    best, patience, best_state, t0 = float('inf'), 0, None, time.time()
    for epoch in range(common.max_epochs(10001)):
        total, n = 0.0, 0
        for x in loader:
            loss = model(x)
            total += loss.detach() * len(x)
            n += len(x)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        loss = float(total) / n
        scheduler.step(loss)
        if loss < best:
            best, patience = loss, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience == 500:
                print('Early stopping')
                break
        if epoch % 1000 == 0:
            torch.save(best_state, path)
        if (epoch + 1) % 100 == 0:
            print(f'diffusion epoch {epoch + 1}: loss {loss:.4f} best {best:.4f}'
                  f' ({(time.time() - t0) / (epoch + 1):.4f} s/epoch)', flush=True)
    torch.save(best_state, path)
    print(f'diffusion: {(time.time() - t0) / 60:.2f} min')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--table', required=True)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--work', default=None)
    p.add_argument('--stage', default='all', choices=['all', 'vae', 'diffusion'])
    args = p.parse_args()
    args.work = common.work_dir('tabsyn', args.table, args.work)
    device = common.device_of(args.gpu)
    compile_on, bf16 = common.speedups(device)
    if args.stage in ('all', 'vae'):
        train_vae(args, device, compile_on)
    if args.stage in ('all', 'diffusion'):
        train_diffusion(args, device, compile_on, bf16)
