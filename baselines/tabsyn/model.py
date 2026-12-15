"""TabSyn networks (github.com/amazon-science/tabsyn, cb5ac0f, Apache-2.0): the column-token VAE and the MLP denoiser of
the latent EDM diffusion, with EDM's loss and second-order sampler. Same layers, initialisation and order of creation
as upstream; unused classes are left out."""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as nn_init
from torch import Tensor


# ---------------------------------------------------------------------------------------------------------- VAE
class Tokenizer(nn.Module):
    def __init__(self, d_numerical, categories, d_token, bias):
        super().__init__()
        if categories is None:
            d_bias = d_numerical
            self.category_offsets = None
            self.category_embeddings = None
        else:
            d_bias = d_numerical + len(categories)
            self.register_buffer('category_offsets', torch.tensor([0] + categories[:-1]).cumsum(0))
            self.category_embeddings = nn.Embedding(sum(categories), d_token)
            nn_init.kaiming_uniform_(self.category_embeddings.weight, a=math.sqrt(5))
        self.weight = nn.Parameter(Tensor(d_numerical + 1, d_token))  # + [CLS]
        self.bias = nn.Parameter(Tensor(d_bias, d_token)) if bias else None
        nn_init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            nn_init.kaiming_uniform_(self.bias, a=math.sqrt(5))

    def forward(self, x_num, x_cat):
        x_some = x_num if x_cat is None else x_cat
        x_num = torch.cat([torch.ones(len(x_some), 1, device=x_some.device)] + ([] if x_num is None else [x_num]), dim=1)
        x = self.weight[None] * x_num[:, :, None]
        if x_cat is not None:
            x = torch.cat([x, self.category_embeddings(x_cat + self.category_offsets[None])], dim=1)
        if self.bias is not None:
            x = x + torch.cat([torch.zeros(1, self.bias.shape[1], device=x.device), self.bias])[None]
        return x


class MultiheadAttention(nn.Module):
    def __init__(self, d, n_heads, dropout):
        super().__init__()
        self.W_q, self.W_k, self.W_v = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        self.W_out = nn.Linear(d, d) if n_heads > 1 else None
        self.n_heads = n_heads
        self.dropout = nn.Dropout(dropout) if dropout else None
        for m in [self.W_q, self.W_k, self.W_v]:
            nn_init.zeros_(m.bias)
        if self.W_out is not None:
            nn_init.zeros_(self.W_out.bias)

    def _reshape(self, x):
        b, n, d = x.shape
        return x.reshape(b, n, self.n_heads, d // self.n_heads).transpose(1, 2).reshape(b * self.n_heads, n, d // self.n_heads)

    def forward(self, x_q, x_kv):
        q, k, v = self.W_q(x_q), self.W_k(x_kv), self.W_v(x_kv)
        b, n = len(q), q.shape[1]
        d_head_key, d_head_value = k.shape[-1] // self.n_heads, v.shape[-1] // self.n_heads
        attention = F.softmax(self._reshape(q) @ self._reshape(k).transpose(1, 2) / math.sqrt(d_head_key), dim=-1)
        if self.dropout is not None:
            attention = self.dropout(attention)
        x = attention @ self._reshape(v)
        x = x.reshape(b, self.n_heads, n, d_head_value).transpose(1, 2).reshape(b, n, self.n_heads * d_head_value)
        return x if self.W_out is None else self.W_out(x)


class Transformer(nn.Module):
    """Pre-norm transformer over the column tokens (ReLU FFN). `head` is created as upstream (it draws from the
    random generator and sits in the state dict) but not used."""

    def __init__(self, n_layers, d_token, n_heads, d_out, d_ffn_factor):
        super().__init__()
        d_hidden = int(d_token * d_ffn_factor)
        self.layers = nn.ModuleList([])
        for i in range(n_layers):
            layer = nn.ModuleDict({'attention': MultiheadAttention(d_token, n_heads, 0.0),
                                   'linear0': nn.Linear(d_token, d_hidden), 'linear1': nn.Linear(d_hidden, d_token),
                                   'norm1': nn.LayerNorm(d_token)})
            if i:
                layer['norm0'] = nn.LayerNorm(d_token)
            self.layers.append(layer)
        self.activation = nn.ReLU()
        self.last_activation = nn.ReLU()
        self.last_normalization = nn.LayerNorm(d_token)
        self.head = nn.Linear(d_token, d_out)

    def forward(self, x):
        for layer in self.layers:
            r = layer['norm0'](x) if 'norm0' in layer else x
            x = x + layer['attention'](r, r)
            r = layer['norm1'](x)
            x = x + layer['linear1'](self.activation(layer['linear0'](r)))
        return x


class VAE(nn.Module):
    def __init__(self, d_numerical, categories, num_layers, hid_dim, n_head=1, factor=4, bias=True):
        super().__init__()
        self.Tokenizer = Tokenizer(d_numerical, categories, hid_dim, bias=bias)
        self.encoder_mu = Transformer(num_layers, hid_dim, n_head, hid_dim, factor)
        self.encoder_logvar = Transformer(num_layers, hid_dim, n_head, hid_dim, factor)
        self.decoder = Transformer(num_layers, hid_dim, n_head, hid_dim, factor)

    def forward(self, x_num, x_cat):
        x = self.Tokenizer(x_num, x_cat)
        mu_z, std_z = self.encoder_mu(x), self.encoder_logvar(x)
        std = torch.exp(0.5 * std_z)
        z = mu_z + torch.randn_like(std) * std
        return self.decoder(z[:, 1:]), mu_z, std_z


class Reconstructor(nn.Module):
    def __init__(self, d_numerical, categories, d_token):
        super().__init__()
        self.d_numerical = d_numerical
        self.weight = nn.Parameter(Tensor(d_numerical, d_token))
        nn.init.xavier_uniform_(self.weight, gain=1 / math.sqrt(2))
        self.cat_recons = nn.ModuleList()
        for d in categories:
            recon = nn.Linear(d_token, d)
            nn.init.xavier_uniform_(recon.weight, gain=1 / math.sqrt(2))
            self.cat_recons.append(recon)

    def forward(self, h):
        h_num, h_cat = h[:, :self.d_numerical], h[:, self.d_numerical:]
        return (h_num * self.weight.unsqueeze(0)).sum(-1), [r(h_cat[:, i]) for i, r in enumerate(self.cat_recons)]


class Model_VAE(nn.Module):
    def __init__(self, num_layers, d_numerical, categories, d_token, n_head=1, factor=4, bias=True):
        super().__init__()
        self.VAE = VAE(d_numerical, categories, num_layers, d_token, n_head=n_head, factor=factor, bias=bias)
        self.Reconstructor = Reconstructor(d_numerical, categories, d_token)

    def forward(self, x_num, x_cat):
        h, mu_z, std_z = self.VAE(x_num, x_cat)
        return (*self.Reconstructor(h), mu_z, std_z)


class Encoder_model(nn.Module):
    def __init__(self, num_layers, d_numerical, categories, d_token, n_head, factor, bias=True):
        super().__init__()
        self.Tokenizer = Tokenizer(d_numerical, categories, d_token, bias)
        self.VAE_Encoder = Transformer(num_layers, d_token, n_head, d_token, factor)

    def load_weights(self, vae):
        self.Tokenizer.load_state_dict(vae.VAE.Tokenizer.state_dict())
        self.VAE_Encoder.load_state_dict(vae.VAE.encoder_mu.state_dict())

    def forward(self, x_num, x_cat):
        return self.VAE_Encoder(self.Tokenizer(x_num, x_cat))


class Decoder_model(nn.Module):
    def __init__(self, num_layers, d_numerical, categories, d_token, n_head, factor, bias=True):
        super().__init__()
        self.VAE_Decoder = Transformer(num_layers, d_token, n_head, d_token, factor)
        self.Detokenizer = Reconstructor(d_numerical, categories, d_token)

    def load_weights(self, vae):
        self.VAE_Decoder.load_state_dict(vae.VAE.decoder.state_dict())
        self.Detokenizer.load_state_dict(vae.Reconstructor.state_dict())

    def forward(self, z):
        return self.Detokenizer(self.VAE_Decoder(z))


# ---------------------------------------------------------------------------------------------- latent diffusion
class PositionalEmbedding(nn.Module):
    def __init__(self, num_channels, max_positions=10000):
        super().__init__()
        self.num_channels, self.max_positions = num_channels, max_positions

    def forward(self, x):
        freqs = torch.arange(start=0, end=self.num_channels // 2, dtype=torch.float32, device=x.device)
        freqs = (1 / self.max_positions) ** (freqs / (self.num_channels // 2))
        x = x.ger(freqs.to(x.dtype))
        return torch.cat([x.cos(), x.sin()], dim=1)


class MLPDiffusion(nn.Module):
    def __init__(self, d_in, dim_t=512):
        super().__init__()
        self.proj = nn.Linear(d_in, dim_t)
        self.mlp = nn.Sequential(nn.Linear(dim_t, dim_t * 2), nn.SiLU(), nn.Linear(dim_t * 2, dim_t * 2), nn.SiLU(),
                                 nn.Linear(dim_t * 2, dim_t), nn.SiLU(), nn.Linear(dim_t, d_in))
        self.map_noise = PositionalEmbedding(num_channels=dim_t)
        self.time_embed = nn.Sequential(nn.Linear(dim_t, dim_t), nn.SiLU(), nn.Linear(dim_t, dim_t))
        self.bf16 = False  # the network in bf16 on a GPU (noising and losses stay float32)

    def forward(self, x, noise_labels):
        emb = self.map_noise(noise_labels)
        emb = self.time_embed(emb.reshape(emb.shape[0], 2, -1).flip(1).reshape(*emb.shape))  # swap sin/cos
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=self.bf16):
            out = self.mlp(self.proj(x) + emb)
        return out.float()


class Precond(nn.Module):
    def __init__(self, denoise_fn, sigma_data=0.5):
        super().__init__()
        self.sigma_min, self.sigma_max, self.sigma_data = 0, float('inf'), sigma_data
        self.denoise_fn_F = denoise_fn

    def forward(self, x, sigma):
        x, sigma = x.to(torch.float32), sigma.to(torch.float32).reshape(-1, 1)
        s = self.sigma_data
        c_skip = s ** 2 / (sigma ** 2 + s ** 2)
        c_out = sigma * s / (sigma ** 2 + s ** 2).sqrt()
        c_in = 1 / (s ** 2 + sigma ** 2).sqrt()
        F_x = self.denoise_fn_F(c_in * x, (sigma.log() / 4).flatten())
        return c_skip * x + c_out * F_x.to(torch.float32)


class Model(nn.Module):
    """EDM loss (P_mean -1.2, P_std 1.2, sigma_data 0.5)."""

    def __init__(self, denoise_fn, P_mean=-1.2, P_std=1.2, sigma_data=0.5):
        super().__init__()
        self.denoise_fn_D = Precond(denoise_fn)
        self.P_mean, self.P_std, self.sigma_data = P_mean, P_std, sigma_data

    def forward(self, x):
        sigma = (torch.randn(x.shape[0], device=x.device) * self.P_std + self.P_mean).exp()
        weight = (sigma ** 2 + self.sigma_data ** 2) / (sigma * self.sigma_data) ** 2
        D_yn = self.denoise_fn_D(x + torch.randn_like(x) * sigma.unsqueeze(1), sigma)
        return (weight.unsqueeze(1) * (D_yn - x) ** 2).mean(-1).mean()


SIGMA_MIN, SIGMA_MAX, RHO, S_CHURN = 0.002, 80, 7, 1


@torch.no_grad()
def sample(net, num_samples, dim, num_steps=50, device='cuda'):
    """EDM's stochastic second-order sampler (S_churn 1, S_noise 1)."""
    latents = torch.randn([num_samples, dim], device=device)
    i = torch.arange(num_steps, dtype=torch.float32, device=device)
    smin, smax = max(SIGMA_MIN, net.sigma_min), min(SIGMA_MAX, net.sigma_max)
    t_steps = (smax ** (1 / RHO) + i / (num_steps - 1) * (smin ** (1 / RHO) - smax ** (1 / RHO))) ** RHO
    t_steps = torch.cat([torch.as_tensor(t_steps), torch.zeros_like(t_steps[:1])])
    x_next = latents.to(torch.float32) * t_steps[0]
    for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])):
        gamma = min(S_CHURN / num_steps, np.sqrt(2) - 1)
        t_hat = torch.as_tensor(t_cur + gamma * t_cur)
        x_hat = x_next + (t_hat ** 2 - t_cur ** 2).sqrt() * torch.randn_like(x_next)
        d_cur = (x_hat - net(x_hat, t_hat).to(torch.float32)) / t_hat
        x_next = x_hat + (t_next - t_hat) * d_cur
        if i < num_steps - 1:
            d_prime = (x_next - net(x_next, t_next).to(torch.float32)) / t_next
            x_next = x_hat + (t_next - t_hat) * (0.5 * d_cur + 0.5 * d_prime)
    return x_next
