"""TabDiff (Shi et al., ICLR 2025; github.com/MinkaiXu/TabDiff, commit 5ecdb33, MIT): the denoiser (tokenizer,
transformer encoder, MLP, transformer decoder, detokenizer; EDM preconditioning), the learnable per-column noise
schedules and the mixed continuous / masked diffusion with its stochastic second-order sampler.

Only the setting of the paper's main results is kept: learnable schedules (power-mean per numerical column, log-linear
per categorical column), t ~ U(0, 1), sigma conditioning, no classifier-free guidance or imputation. Computations are
upstream's; this version rewrote the loops and indexed assignments that made the CPU wait for the GPU as tensor ops that
give the same numbers (tokenizer, categorical noising, masked log-softmax, one-hot), and the network can run in bf16."""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as nn_init

S_CHURN, S_MIN, S_MAX, S_NOISE = 1, 0, float('inf'), 1
NEG_INF = -1000000.0


# ----------------------------------------------------------------------------------------------- noise schedules
class PowerMeanNoisePerColumn(nn.Module):
    """sigma_j(t) = (sigma_min^(1/rho_j) + t (sigma_max^(1/rho_j) - sigma_min^(1/rho_j)))^rho_j, rho_j learnable."""

    def __init__(self, num_numerical, sigma_min=0.002, sigma_max=80, rho_init=7.0, rho_offset=5.0):
        super().__init__()
        self.sigma_min, self.sigma_max, self.rho_offset = sigma_min, sigma_max, rho_offset
        self.rho_raw = nn.Parameter(torch.tensor([rho_init] * num_numerical, dtype=torch.float32))

    def rho(self):
        return F.softplus(self.rho_raw) + self.rho_offset

    def total_noise(self, t):
        rho = self.rho()
        lo, hi = self.sigma_min ** (1 / rho), self.sigma_max ** (1 / rho)
        return (lo + t * (hi - lo)).pow(rho)

    def inverse_to_t(self, sigma):
        rho = self.rho()
        lo, hi = self.sigma_min ** (1 / rho), self.sigma_max ** (1 / rho)
        return (sigma.pow(1 / rho) - lo) / (hi - lo)


class LogLinearNoisePerColumn(nn.Module):
    """sigma_j(t) = -log(1 - ((1 - eps_max - eps_min) t^k_j + eps_min)), k_j learnable."""

    def __init__(self, num_categories, eps_max=1e-3, eps_min=1e-5, k_init=-6.0, k_offset=1.0):
        super().__init__()
        self.eps_max, self.eps_min, self.k_offset = eps_max, eps_min, k_offset
        self.k_raw = nn.Parameter(torch.tensor([k_init] * num_categories, dtype=torch.float32))

    def k(self):
        return F.softplus(self.k_raw) + self.k_offset

    def rate_noise(self, t):
        k = self.k()
        a = 1 - self.eps_max - self.eps_min
        return a * k * t.pow(k - 1) / (1 - (a * t.pow(k) + self.eps_min))

    def total_noise(self, t):
        return -torch.log1p(-((1 - self.eps_max - self.eps_min) * t.pow(self.k()) + self.eps_min))


# ----------------------------------------------------------------------------------------------------- network
class Tokenizer(nn.Module):
    """[CLS] + one d_token vector per numerical value (scaled weight) and per categorical one-hot (embedding)."""

    def __init__(self, d_numerical, categories, d_token):
        super().__init__()
        self.cat_weight = nn.Parameter(torch.empty(sum(categories), d_token))
        nn_init.kaiming_uniform_(self.cat_weight, a=math.sqrt(5))
        ends = np.cumsum(categories).tolist()
        self.cat_ranges = [(e - k, e) for e, k in zip(ends, categories)]
        self.weight = nn.Parameter(torch.empty(d_numerical + 1, d_token))
        self.bias = nn.Parameter(torch.empty(d_numerical + len(categories), d_token))
        nn_init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        nn_init.kaiming_uniform_(self.bias, a=math.sqrt(5))

    def forward(self, x_num, x_cat):
        x_num = torch.cat([torch.ones(len(x_cat), 1, device=x_cat.device), x_num], dim=1)
        x = [self.weight[None] * x_num[:, :, None]]
        x += [x_cat[:, a:b].unsqueeze(1) @ self.cat_weight[a:b][None] for a, b in self.cat_ranges]
        bias = torch.cat([torch.zeros(1, self.bias.shape[1], device=x_num.device), self.bias])
        return torch.cat(x, dim=1) + bias[None]


class Attention(nn.Module):
    """One head (TabDiff's setting), kaiming-initialised projections with zero biases."""

    def __init__(self, d):
        super().__init__()
        self.W_q, self.W_k, self.W_v = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        for m in [self.W_q, self.W_k, self.W_v]:
            nn_init.zeros_(m.bias)

    def forward(self, x):
        q, k, v = self.W_q(x), self.W_k(x), self.W_v(x)
        a = F.softmax(q @ k.transpose(1, 2) / math.sqrt(k.shape[-1]), dim=-1)
        return a @ v


class Transformer(nn.Module):
    """Pre-norm blocks (no norm before the first attention), ReLU feed-forward of width d_token * factor.
    last_normalization and head are built but never used, as upstream (they keep its parameter initialisation)."""

    def __init__(self, n_layers, d_token, factor):
        super().__init__()
        self.layers = nn.ModuleList()
        for i in range(n_layers):
            layer = nn.ModuleDict({'attention': Attention(d_token),
                                   'linear0': nn.Linear(d_token, d_token * factor),
                                   'linear1': nn.Linear(d_token * factor, d_token),
                                   'norm1': nn.LayerNorm(d_token)})
            if i:
                layer['norm0'] = nn.LayerNorm(d_token)
            self.layers.append(layer)
        self.last_normalization = nn.LayerNorm(d_token)
        self.head = nn.Linear(d_token, d_token)

    def forward(self, x):
        for layer in self.layers:
            r = layer['norm0'](x) if 'norm0' in layer else x
            x = x + layer['attention'](r)
            x = x + layer['linear1'](F.relu(layer['linear0'](layer['norm1'](x))))
        return x


class Reconstructor(nn.Module):
    def __init__(self, d_numerical, categories, d_token):
        super().__init__()
        self.d_numerical = d_numerical
        self.weight = nn.Parameter(torch.empty(d_numerical, d_token))
        nn.init.xavier_uniform_(self.weight, gain=1 / math.sqrt(2))
        self.cat_recons = nn.ModuleList()
        for d in categories:
            recon = nn.Linear(d_token, d)
            nn.init.xavier_uniform_(recon.weight, gain=1 / math.sqrt(2))
            self.cat_recons.append(recon)

    def forward(self, h):
        x_num = (h[:, :self.d_numerical] * self.weight[None]).sum(-1)
        h_cat = h[:, self.d_numerical:]
        return x_num, [recon(h_cat[:, i]) for i, recon in enumerate(self.cat_recons)]


class PositionalEmbedding(nn.Module):
    def __init__(self, num_channels, max_positions=10000):
        super().__init__()
        self.num_channels, self.max_positions = num_channels, max_positions

    def forward(self, x):
        freqs = torch.arange(self.num_channels // 2, dtype=torch.float32, device=x.device) / (self.num_channels // 2)
        x = x.ger(((1 / self.max_positions) ** freqs).to(x.dtype))
        return torch.cat([x.cos(), x.sin()], dim=1)


class MLPDiffusion(nn.Module):
    def __init__(self, d_in, dim_t=1024):
        super().__init__()
        self.proj = nn.Linear(d_in, dim_t)
        self.mlp = nn.Sequential(nn.Linear(dim_t, dim_t * 2), nn.SiLU(), nn.Linear(dim_t * 2, dim_t * 2), nn.SiLU(),
                                 nn.Linear(dim_t * 2, dim_t), nn.SiLU(), nn.Linear(dim_t, d_in))
        self.map_noise = PositionalEmbedding(dim_t)
        self.time_embed = nn.Sequential(nn.Linear(dim_t, dim_t), nn.SiLU(), nn.Linear(dim_t, dim_t))

    def forward(self, x, timesteps):
        emb = self.map_noise(timesteps)
        emb = emb.reshape(emb.shape[0], 2, -1).flip(1).reshape(*emb.shape)  # swap sin/cos
        return self.mlp(self.proj(x) + self.time_embed(emb))


class UniModMLP(nn.Module):
    """x_num [b, d_numerical], x_cat one-hot [b, sum(categories)] -> predicted numbers, unnormalised logits."""

    def __init__(self, d_numerical, categories, num_layers=2, d_token=4, factor=32, dim_t=1024):
        super().__init__()
        self.tokenizer = Tokenizer(d_numerical, categories, d_token)
        self.encoder = Transformer(num_layers, d_token, factor)
        self.mlp = MLPDiffusion(d_token * (d_numerical + len(categories)), dim_t)
        self.decoder = Transformer(num_layers, d_token, factor)
        self.detokenizer = Reconstructor(d_numerical, categories, d_token)
        self.bf16 = False  # the network in bf16 on a GPU; noising, preconditioning and losses stay float32

    def forward(self, x_num, x_cat, timesteps):
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=self.bf16):
            y = self.encoder(self.tokenizer(x_num, x_cat)[:, 1:])  # the [CLS] token is dropped
            pred = self.decoder(self.mlp(y.reshape(y.shape[0], -1), timesteps).reshape(*y.shape))
            x_num_pred, x_cat_pred = self.detokenizer(pred)
            x_cat_pred = torch.cat(x_cat_pred, dim=-1) if x_cat_pred else torch.zeros_like(x_cat)
        return x_num_pred.float(), x_cat_pred.float()


class Precond(nn.Module):
    """EDM preconditioning (sigma_data = 1); the network is conditioned on the sigma of the default rho = 7 schedule
    at time t, because the learned schedules differ per column."""

    def __init__(self, net, sigma_data=1.0):
        super().__init__()
        self.sigma_data = sigma_data
        self.denoise_fn_F = net

    def forward(self, x_num, x_cat, t, sigma):
        sd = self.sigma_data
        sigma_cond = (0.002 ** (1 / 7) + t * (80 ** (1 / 7) - 0.002 ** (1 / 7))).pow(7)
        c_skip = sd ** 2 / (sigma ** 2 + sd ** 2)
        c_out = sigma * sd / (sigma ** 2 + sd ** 2).sqrt()
        c_in = 1 / (sd ** 2 + sigma ** 2).sqrt()
        F_x, x_cat_pred = self.denoise_fn_F(c_in * x_num, x_cat, (sigma_cond.log() / 4).flatten())
        return c_skip * x_num + c_out * F_x, x_cat_pred


# ----------------------------------------------------------------------------------------------------- diffusion
class TabDiff(nn.Module):
    def __init__(self, categories, d_numerical, denoise_fn, num_timesteps=50, schedule=None, device='cpu'):
        """categories: sizes K_j without the mask class; the denoiser sees K_j + 1 (mask last)."""
        super().__init__()
        schedule = schedule or {}
        k = [int(v) for v in categories]
        self.d_numerical, self.K = d_numerical, k
        self.has_cat = len(k) > 0
        self.num_timesteps = num_timesteps
        # without numerical columns upstream turns the stochastic sampler and the 2nd-order correction off
        self.stochastic = self.second_order = d_numerical > 0
        width = max(k) + 1 if k else 0
        starts = [sum(k[:i]) + i for i in range(len(k))]  # first one-hot slot of each column, mask slots included
        self.n_onehot = sum(k) + len(k)
        self.register_buffer('mask_index', torch.tensor(k, dtype=torch.long), persistent=False)
        self.register_buffer('starts', torch.tensor(starts, dtype=torch.long), persistent=False)
        self.register_buffer('mask_slots', torch.tensor([s + n for s, n in zip(starts, k)], dtype=torch.long),
                             persistent=False)
        self.register_buffer('mask_bias', torch.tensor([[NEG_INF if i == n else 0.0 for i in range(width)] for n in k]),
                             persistent=False)
        self.register_buffer('dummy_mask', torch.tensor([[1 if i <= n else 0 for i in range(width)] for n in k]),
                             persistent=False)
        self._denoise_fn = denoise_fn
        self.num_schedule = PowerMeanNoisePerColumn(d_numerical, **{n: schedule[n] for n in (
            'sigma_min', 'sigma_max', 'rho_init', 'rho_offset') if n in schedule})
        self.cat_schedule = LogLinearNoisePerColumn(len(k), **{n: schedule[n] for n in (
            'eps_max', 'eps_min', 'k_init', 'k_offset') if n in schedule})
        self.to(device)

    # --------------------------------------------------------------------------------------- categorical helpers
    def to_one_hot(self, x_cat):
        return torch.zeros(x_cat.shape[0], self.n_onehot, device=x_cat.device).scatter_(1, x_cat + self.starts, 1.0)

    def q_xt_soft(self, x, move_chance):
        """Training noising: per column a straight-through Gumbel-softmax coin (tau 0.01) between keep and mask, so
        the learnable schedule gets gradients."""
        b = x.shape[0]
        p = move_chance.expand(b, len(self.K))
        draw = F.gumbel_softmax(torch.log(torch.stack((1 - p, p), dim=-1)), tau=0.01, hard=True)  # (b, K, 2)
        xt_soft = torch.zeros(b, self.n_onehot, device=x.device)
        xt_soft = xt_soft.scatter(1, x + self.starts, draw[..., 0])
        xt_soft = xt_soft.scatter(1, self.mask_slots.expand(b, -1), draw[..., 1])
        return torch.where(draw[..., 1] > draw[..., 0], self.mask_index, x), xt_soft

    def q_xt_hard(self, x, move_chance):
        return torch.where(torch.rand(*x.shape, device=x.device) < move_chance, self.mask_index, x)

    def pad(self, x, value):
        """[b, sum(K_j + 1)] -> [b, n_cat, max_j(K_j + 1)], padded with value."""
        sizes = [n + 1 for n in self.K]
        width = max(sizes)
        return torch.stack([F.pad(s, (0, width - s.shape[-1]), value=value) for s in torch.split(x, sizes, dim=-1)],
                           dim=-2)

    def subs_parameterization(self, raw, xt):
        """Log-probabilities with the mask class at -inf; unmasked entries are carried over (log p = 0 on them)."""
        logits = self.pad(raw, NEG_INF) + self.mask_bias
        logits = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
        unmasked = (xt != self.mask_index)[..., None]
        seen = F.one_hot(xt, logits.shape[-1]).bool() & unmasked
        return logits.masked_fill(unmasked, NEG_INF).masked_fill(seen, 0)

    # ------------------------------------------------------------------------------------------------- training
    def mixed_loss(self, x):
        b, d = x.shape[0], self.d_numerical
        x_num, x_cat = x[:, :d], x[:, d:].long()
        t = torch.rand(b, device=x.device, dtype=x_num.dtype)[:, None]
        sigma_num = self.num_schedule.total_noise(t)
        sigma_cat = self.cat_schedule.total_noise(t)
        dsigma_cat = self.cat_schedule.rate_noise(t)
        move_chance = -torch.expm1(-sigma_cat)

        x_num_t = x_num + torch.randn_like(x_num) * sigma_num if d > 0 else x_num
        x_cat_t, x_cat_t_soft = self.q_xt_soft(x_cat, move_chance) if self.has_cat else (x_cat, x_cat)
        out_num, out_cat = self._denoise_fn(x_num_t, x_cat_t_soft, t.squeeze(), sigma_num)

        d_loss = c_loss = x.new_zeros(())
        if d > 0:  # EDM loss, sigma_data = 1
            c_loss = ((sigma_num ** 2 + 1) / sigma_num ** 2 * (out_num - x_num) ** 2).mean()
        if self.has_cat:  # masked-diffusion ELBO with the per-column rate
            log_p = torch.gather(self.subs_parameterization(out_cat, x_cat_t), -1, x_cat[:, :, None]).squeeze(-1)
            d_loss = (-dsigma_cat / torch.expm1(sigma_cat) * log_p).mean()
        return d_loss, c_loss

    # ------------------------------------------------------------------------------------------------- sampling
    @torch.no_grad()
    def sample(self, b):
        device = self.mask_index.device
        T = self.num_timesteps
        t = torch.linspace(0, 1, T, device=device)[:, None]
        s_num = self.num_schedule.total_noise(t)
        s_cat = self.cat_schedule.total_noise(t)
        s_num_next, s_cat_next = torch.zeros_like(s_num), torch.zeros_like(s_cat)
        s_num_next[1:], s_cat_next[1:] = s_num[:-1], s_cat[:-1]
        if self.stochastic:
            gamma = min(S_CHURN / T, np.sqrt(2) - 1) * (S_MIN <= s_num) * (s_num <= S_MAX)
            s_num_hat = s_num + gamma * s_num
            t_hat = torch.min(self.num_schedule.inverse_to_t(s_num_hat), dim=-1, keepdim=True).values
            zero_gamma = (gamma == 0).any()
            t_hat[zero_gamma] = t[zero_gamma]
            out = (t_hat > 1).squeeze()
            s_num_hat[out] = s_num[out]
            t_hat[out] = t[out]
            s_cat_hat = self.cat_schedule.total_noise(t_hat)
        else:
            t_hat, s_num_hat, s_cat_hat = t, s_num, s_cat

        z_num = torch.randn((b, self.d_numerical), device=device) * s_num[-1]
        z_cat = self.mask_index[None, :] * torch.ones(b, len(self.K), dtype=torch.long, device=device)
        for i in reversed(range(T)):
            z_num, z_cat = self.step(z_num, z_cat, i, t[i - 1] if i > 0 else None, t_hat[i], s_num[i], s_num_next[i],
                                     s_num_hat[i], s_cat[i], s_cat_next[i], s_cat_hat[i])
        assert torch.all(z_cat < self.mask_index)
        return torch.cat([z_num, z_cat], dim=1).cpu()

    def step(self, x_num, x_cat, i, t_next, t_hat, s_num, s_num_next, s_num_hat, s_cat, s_cat_next, s_cat_hat):
        b = x_num.shape[0]
        x_num_hat = x_num + (s_num_hat ** 2 - s_num ** 2).sqrt() * S_NOISE * torch.randn_like(x_num)
        x_cat_hat = self.q_xt_hard(x_cat, -torch.expm1(s_cat - s_cat_hat)) if self.has_cat else x_cat
        x_cat_oh = self.to_one_hot(x_cat_hat) if self.has_cat else x_cat_hat.float()
        denoised, raw = self._denoise_fn(x_num_hat, x_cat_oh, t_hat.squeeze().repeat(b), s_num_hat[None].repeat(b, 1))
        d_cur = (x_num_hat - denoised) / s_num_hat
        x_num_next = x_num_hat + (s_num_next - s_num_hat) * d_cur  # Euler step

        x_cat_next = x_cat
        if self.has_cat:  # MDLM unmasking
            log_p = self.subs_parameterization(raw, x_cat_hat)
            mc_t = (1 - torch.exp(-s_cat_hat))[None, :, None]
            mc_s = (1 - torch.exp(-s_cat_next))[None, :, None]
            q = log_p.exp() * (mc_t - mc_s)
            q[:, range(q.shape[1]), self.mask_index] = mc_s[:, :, 0].expand(b, -1)
            q = q * self.dummy_mask
            new = (q / (1e-10 - (torch.rand_like(q) + 1e-10).log())).argmax(dim=-1)
            keep = (x_cat_hat != self.mask_index).to(x_cat_hat.dtype)
            x_cat_next = keep * x_cat_hat + (1 - keep) * new

        if self.second_order and i > 0:
            denoised, _ = self._denoise_fn(x_num_next, x_cat_oh, t_next.squeeze().repeat(b),
                                           s_num_next[None].repeat(b, 1))
            d_prime = (x_num_next - denoised) / s_num_next
            x_num_next = x_num_hat + (s_num_next - s_num_hat) * (0.5 * d_cur + 0.5 * d_prime)
        return x_num_next, x_cat_next

    def sample_all(self, n, batch_size):
        """Upstream draws whole batches of batch_size rows until n are reached and keeps the first n."""
        parts, done = [], 0
        while done < n:
            parts.append(self.sample(batch_size))
            done += parts[-1].shape[0]
        return torch.cat(parts, dim=0)[:n]
