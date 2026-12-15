"""TabDDPM (Kotelnikov et al., ICML 2023), as shipped in TabSyn's repository (github.com/amazon-science/tabsyn, cb5ac0f,
Apache-2.0, baselines/tabddpm): the MLP denoiser and the Gaussian (numbers, eps-prediction, MSE) + multinomial
(categories, x0-parametrisation, vb_stochastic loss) diffusion with the cosine schedule. Same layers, schedule, losses
and 1000-step ancestral sampler as upstream; unused options (DDIM, KL Gaussian loss, importance sampling of t, class
conditioning) are left out.

Speed changes: column blocks indexed by Python slices and precomputed offsets (no host synchronisation), the time
embedding built on the device, the network in bf16 on a GPU (noising, posteriors and losses float32), and the
sampling step compiled.

Fix: upstream feeds the LOG one-hot of x_t (entries 0 and log 1e-30 = -69) to the MLP next to
the standardised numbers. Inputs of -69 drive most ReLU units of the first layers to zero at the default learning
rate, so on tables with categorical columns training often stalls (numerical loss ~1.0 for 100k steps; the authors'
code with the same initial weights stalls on the same seeds) and sampling diverges. The network now receives x_t as
a one-hot vector, as in multinomial diffusion (Hoogeboom et al., 2021); everything else is unchanged, and the
change is the same for every table."""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------------------------------------------------ network
def timestep_embedding(timesteps, dim, max_period=10000):
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(0, half, dtype=torch.float32, device=timesteps.device) / half)
    args = timesteps[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding


class MLP(nn.Module):
    """rtdl's baseline MLP: (Linear -> ReLU -> Dropout) blocks, then a linear head."""

    class Block(nn.Module):
        def __init__(self, d_in, d_out, dropout):
            super().__init__()
            self.linear = nn.Linear(d_in, d_out, True)
            self.activation = nn.ReLU()
            self.dropout = nn.Dropout(dropout)

        def forward(self, x):
            return self.dropout(self.activation(self.linear(x)))

    def __init__(self, d_in, d_layers, dropout, d_out):
        super().__init__()
        self.blocks = nn.ModuleList([MLP.Block(d_layers[i - 1] if i else d_in, d, dropout)
                                     for i, d in enumerate(d_layers)])
        self.head = nn.Linear(d_layers[-1] if d_layers else d_in, d_out)

    def forward(self, x):
        x = x.float()
        for block in self.blocks:
            x = block(x)
        return self.head(x)


class MLPDiffusion(nn.Module):
    def __init__(self, d_in, d_layers, dropout=0.0, dim_t=1024):
        super().__init__()
        self.dim_t = dim_t
        self.mlp = MLP(dim_t, d_layers, dropout, d_in)
        self.proj = nn.Linear(d_in, dim_t)
        self.time_embed = nn.Sequential(nn.Linear(dim_t, dim_t), nn.SiLU(), nn.Linear(dim_t, dim_t))
        self.bf16 = False

    def forward(self, x, timesteps):
        emb = self.time_embed(timestep_embedding(timesteps, self.dim_t))
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=self.bf16):
            out = self.mlp(self.proj(x) + emb)
        return out.float()


# ----------------------------------------------------------------------------------------------------- helpers
def cosine_betas(n, max_beta=0.999):
    alpha_bar = lambda t: math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2
    return np.array([min(1 - alpha_bar((i + 1) / n) / alpha_bar(i / n), max_beta) for i in range(n)])


def extract(a, t, x_shape):
    out = a.gather(-1, t.to(a.device))
    while len(out.shape) < len(x_shape):
        out = out[..., None]
    return out.expand(x_shape)


def log_1_min_a(a):
    return torch.log(1 - a.exp() + 1e-40)


def log_add_exp(a, b):
    m = torch.max(a, b)
    return m + torch.log(torch.exp(a - m) + torch.exp(b - m))


def index_to_log_onehot(x, num_classes):
    onehot = torch.cat([F.one_hot(x[:, i], num_classes[i]) for i in range(len(num_classes))], dim=1)
    return torch.log(onehot.float().clamp(min=1e-30))


def sum_except_batch(x):
    return x.reshape(x.shape[0], -1).sum(-1)


def mean_flat(x):
    return x.mean(dim=list(range(1, len(x.shape))))


# ---------------------------------------------------------------------------------------------------- diffusion
class GaussianMultinomialDiffusion(nn.Module):
    def __init__(self, num_classes, num_numerical_features, denoise_fn, num_timesteps=1000, device='cpu'):
        super().__init__()
        self.num_numerical_features = num_numerical_features
        self.num_classes = num_classes  # [K1, ..., Km]; [0] when there are no categories
        self._K = [int(k) for k in num_classes]
        self.num_classes_expanded = torch.from_numpy(
            np.concatenate([num_classes[i].repeat(num_classes[i]) for i in range(len(num_classes))])).to(device)
        ends = np.cumsum(num_classes)
        self.slices_for_classes = [slice(int(e - k), int(e)) for e, k in zip(ends, num_classes)]
        offsets = torch.from_numpy(np.append([0], ends)).to(device)
        sizes = offsets[1:] - offsets[:-1]
        self._seg = torch.repeat_interleave(torch.arange(len(sizes), device=device), sizes)  # column of each entry
        self._blocks = len(sizes)
        self._denoise_fn = denoise_fn
        self.num_timesteps = num_timesteps

        alphas = torch.tensor((1. - cosine_betas(num_timesteps)).astype('float64'))
        betas = 1. - alphas
        log_alpha = np.log(alphas)
        log_cumprod_alpha = np.cumsum(log_alpha)
        log_1_min_alpha = log_1_min_a(log_alpha)
        log_1_min_cumprod_alpha = log_1_min_a(log_cumprod_alpha)
        alphas_cumprod = np.cumprod(alphas, axis=0)
        alphas_cumprod_prev = torch.tensor(np.append(1.0, alphas_cumprod[:-1]))
        self.posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        self.posterior_mean_coef1 = (betas * np.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod)).float().to(device)
        self.posterior_mean_coef2 = ((1.0 - alphas_cumprod_prev) * np.sqrt(alphas.numpy())
                                     / (1.0 - alphas_cumprod)).float().to(device)
        for name, v in [('alphas', alphas), ('log_alpha', log_alpha), ('log_1_min_alpha', log_1_min_alpha),
                        ('log_1_min_cumprod_alpha', log_1_min_cumprod_alpha), ('log_cumprod_alpha', log_cumprod_alpha),
                        ('sqrt_alphas_cumprod', np.sqrt(alphas_cumprod)),
                        ('sqrt_one_minus_alphas_cumprod', np.sqrt(1.0 - alphas_cumprod)),
                        ('sqrt_recip_alphas_cumprod', np.sqrt(1.0 / alphas_cumprod)),
                        ('sqrt_recipm1_alphas_cumprod', np.sqrt(1.0 / alphas_cumprod - 1))]:
            self.register_buffer(name, v.float().to(device))

    # Gaussian part (eps-prediction)
    def gaussian_q_sample(self, x_start, t, noise):
        return (extract(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
                + extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise)

    def gaussian_p_sample(self, model_out, x, t):
        model_variance = torch.cat([self.posterior_variance[1].unsqueeze(0).to(x.device), (1. - self.alphas)[1:]], dim=0)
        model_log_variance = extract(torch.log(model_variance), t, x.shape)
        pred_xstart = (extract(self.sqrt_recip_alphas_cumprod, t, x.shape) * x
                       - extract(self.sqrt_recipm1_alphas_cumprod, t, x.shape) * model_out)
        mean = (extract(self.posterior_mean_coef1, t, x.shape) * pred_xstart
                + extract(self.posterior_mean_coef2, t, x.shape) * x)
        noise = torch.randn_like(x)
        nonzero = (t != 0).float().view(-1, *([1] * (len(x.shape) - 1)))
        return mean + nonzero * torch.exp(0.5 * model_log_variance) * noise

    # Multinomial part (x0-parametrisation)
    def q_pred_one_timestep(self, log_x_t, t):
        return log_add_exp(log_x_t + extract(self.log_alpha, t, log_x_t.shape),
                           extract(self.log_1_min_alpha, t, log_x_t.shape) - torch.log(self.num_classes_expanded))

    def q_pred(self, log_x_start, t):
        return log_add_exp(log_x_start + extract(self.log_cumprod_alpha, t, log_x_start.shape),
                           extract(self.log_1_min_cumprod_alpha, t, log_x_start.shape)
                           - torch.log(self.num_classes_expanded))

    def predict_start(self, model_out):
        log_pred = torch.empty_like(model_out)
        for ix in self.slices_for_classes:
            log_pred[:, ix] = F.log_softmax(model_out[:, ix], dim=1)
        return log_pred

    def q_posterior(self, log_x_start, log_x_t, t):
        t_minus_1 = torch.where(t - 1 < 0, torch.zeros_like(t), t - 1)
        log_EV = self.q_pred(log_x_start, t_minus_1)
        t_b = t.to(log_x_start.device).view(-1, *((1,) * (len(log_x_start.size()) - 1))) * torch.ones_like(log_x_start)
        log_EV = torch.where(t_b == 0, log_x_start, log_EV.to(torch.float32))
        unnormed = log_EV + self.q_pred_one_timestep(log_x_t, t)
        return unnormed - self.block_logsumexp(unnormed)

    def block_logsumexp(self, x):
        """logsumexp within each column's block, broadcast back to its entries. Upstream's sliced_logsumexp
        takes differences of one cumulative logsumexp over all blocks (log_sub_exp), which cancels catastrophically
        when a block's mass is tiny next to the blocks before it (Diabetes: columns with ~700 values) and gives NaN;
        this is the same quantity computed per block."""
        if self._blocks == 1:  # one categorical column (Dry Bean): the compiled scatter path gave NaN there
            return torch.logsumexp(x, dim=1, keepdim=True).expand_as(x)
        seg = self._seg.expand(x.shape[0], -1)
        m = torch.full((x.shape[0], self._blocks), -float('inf'), device=x.device, dtype=x.dtype)
        m = m.scatter_reduce(1, seg, x, 'amax').detach()
        s = torch.zeros_like(m).scatter_add(1, seg, (x - m.gather(1, seg)).exp())
        return (s.log() + m).gather(1, seg)

    def p_pred(self, model_out, log_x, t):
        return self.q_posterior(self.predict_start(model_out), log_x, t)

    def log_sample_categorical(self, logits):
        full = []
        for i in range(len(self.num_classes)):
            one = logits[:, self.slices_for_classes[i]]
            gumbel = -torch.log(-torch.log(torch.rand_like(one) + 1e-30) + 1e-30)
            full.append((gumbel + one).argmax(dim=1).unsqueeze(1))
        return index_to_log_onehot(torch.cat(full, dim=1), self._K)

    def compute_Lt(self, model_out, log_x_start, log_x_t, t):
        log_true = self.q_posterior(log_x_start, log_x_t, t)
        log_model = self.p_pred(model_out, log_x_t, t)
        kl = sum_except_batch((log_true.exp() * (log_true - log_model)).sum(dim=1))
        decoder_nll = sum_except_batch(-(log_x_start.exp() * log_model).sum(dim=1))
        mask = (t == torch.zeros_like(t)).float()
        return mask * decoder_nll + (1. - mask) * kl

    def kl_prior(self, log_x_start):
        ones = torch.ones(log_x_start.size(0), device=log_x_start.device).long()
        log_qxT = self.q_pred(log_x_start, t=(self.num_timesteps - 1) * ones)
        log_half = -torch.log(self.num_classes_expanded * torch.ones_like(log_qxT))
        return sum_except_batch((log_qxT.exp() * (log_qxT - log_half)).sum(dim=1))

    def mixed_loss(self, x):
        b = x.shape[0]
        t = torch.randint(0, self.num_timesteps, (b,), device=x.device).long()
        pt = torch.ones_like(t).float() / self.num_timesteps
        x_num, x_cat = x[:, :self.num_numerical_features], x[:, self.num_numerical_features:]
        x_num_t, log_x_cat_t = x_num, x_cat
        if x_num.shape[1] > 0:
            noise = torch.randn_like(x_num)
            x_num_t = self.gaussian_q_sample(x_num, t, noise)
        if x_cat.shape[1] > 0:
            log_x_cat = index_to_log_onehot(x_cat.long(), self._K)
            log_x_cat_t = self.log_sample_categorical(self.q_pred(log_x_cat, t))
        model_out = self._denoise_fn(torch.cat([x_num_t, log_x_cat_t.exp()], dim=1), t)  # one-hot in, see top
        out_num, out_cat = model_out[:, :self.num_numerical_features], model_out[:, self.num_numerical_features:]
        loss_multi = torch.zeros((1,), device=x.device).float()
        loss_gauss = torch.zeros((1,), device=x.device).float()
        if x_cat.shape[1] > 0:
            vb = self.compute_Lt(out_cat, log_x_cat, log_x_cat_t, t) / pt + self.kl_prior(log_x_cat)
            loss_multi = vb / len(self.num_classes)
        if x_num.shape[1] > 0:
            loss_gauss = mean_flat((noise - out_num) ** 2)
        return loss_multi.mean(), loss_gauss.mean()

    def sample_step(self, z_norm, log_z, t):
        model_out = self._denoise_fn(torch.cat([z_norm, log_z.exp()], dim=1).float(), t)  # one-hot in
        z_norm = self.gaussian_p_sample(model_out[:, :self.num_numerical_features], z_norm, t)
        if self.num_classes[0] != 0:
            log_z = self.log_sample_categorical(self.p_pred(model_out[:, self.num_numerical_features:], log_z, t))
        return z_norm, log_z

    @torch.no_grad()
    def sample(self, b, step):
        device = self.log_alpha.device
        z_norm = torch.randn((b, self.num_numerical_features), device=device)
        has_cat = self.num_classes[0] != 0
        log_z = torch.zeros((b, 0), device=device).float()
        if has_cat:
            log_z = self.log_sample_categorical(torch.zeros((b, len(self.num_classes_expanded)), device=device))
        for i in reversed(range(0, self.num_timesteps)):
            z_norm, log_z = step(z_norm, log_z, torch.full((b,), i, device=device, dtype=torch.long))
        z_cat = log_z
        if has_cat:
            z_ohe = torch.exp(log_z).round()
            idx = np.cumsum([0] + self._K)
            z_cat = torch.stack([z_ohe[:, idx[i]:idx[i + 1]].argmax(dim=1) for i in range(len(self._K))], dim=1)
        return torch.cat([z_norm, z_cat], dim=1).cpu()
