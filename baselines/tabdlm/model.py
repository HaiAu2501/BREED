"""TabDLM (Cai et al., arXiv:2602.22586; github.com/ilikevegetable/TabDLM, commit f9bffb5, MIT) in the form used
here: the TabDLM-170M model family (MDLM's DiT backbone for the categorical values, an EDM diffusion for the
numerical values read through a frozen number autoencoder, trained jointly), with a backbone trained from scratch at
about the size of the other generators and one token per table cell.

Algorithm change. Upstream writes a row as GPT-2 text: a prompt
("Generate one ... row.", plus a schema of 91-514 tokens), the values joined by "|", padding to answer_len. Here a row
is its d cells: a numerical cell is one position holding the number autoencoder's features (upstream's <NUM>
placeholder), a categorical cell is one token of a per-table vocabulary (one id per value of each column, plus
[MASK]), a learned column embedding says which column a position is, and the output layer only scores the values of
the cell's column (every sampled row is valid). For a backbone trained from scratch the GPT-2 tokens carry no
pretrained meaning, so this only removes the prompt, separators and padding (66-84% of every sequence). Losses,
optimiser, epochs, batch, learning rate, numerical sampler and random remasking are upstream's; the number of reverse
steps is no longer tied to the sequence length (50).

Pieces kept from upstream: tabdlm/models/mdlm_backbone.py (DiT, without pretrained loading), models/hFloatEmb.py
(number autoencoder; weights floatenc-512.pt / floatdec-512.pt, frozen), continuous_diffusion/ (EDM numerical
diffusion, learnable per-column power-mean schedule), models/model.py (sampler initialisation, Gumbel noise)."""
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.realpath(__file__))
AE_DIM = 512
S_CHURN, S_MIN, S_MAX, S_NOISE = 1, 0, float('inf'), 1
SCHEDULE = dict(sigma_min=0.002, sigma_max=80, rho_init=7.0, rho_offset=5.0)  # continuous_diffusion/configs.toml
NUM_TIMESTEPS = 64  # configs.toml; the cell sampler sets its own number of steps


# ---------------------------------------------------------------------------------------------- DiT backbone
def modulate(x, shift, scale):
    return x * (1 + scale) + shift


def residual(x, gate, skip, p, training):
    return skip + gate * F.dropout(x, p=p, training=training)


class LayerNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones([dim]))
        self.dim = dim

    def forward(self, x):
        return F.layer_norm(x.float(), [self.dim]) * self.weight[None, None, :]


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(frequency_embedding_size, hidden_size), nn.SiLU(),
                                 nn.Linear(hidden_size, hidden_size))
        self.dim = frequency_embedding_size

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32) / half).to(t.device)
        args = t[:, None].float() * freqs[None]
        return self.mlp(torch.cat([torch.cos(args), torch.sin(args)], dim=-1))


def rotary(seq_len, head_dim, device):
    inv_freq = 1.0 / (10_000 ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    freqs = torch.outer(torch.arange(seq_len, device=device).float(), inv_freq)
    return freqs.cos(), freqs.sin()


def apply_rotary(x, cos, sin):
    """GPT-NeoX-style (non-interleaved) rotary; x (b, s, h, d), cos / sin (s, d / 2)."""
    cos, sin = cos.to(x.dtype)[None, :, None, :], sin.to(x.dtype)[None, :, None, :]
    d2 = x.shape[-1] // 2
    x1, x2 = x[..., :d2], x[..., d2:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class Block(nn.Module):
    def __init__(self, dim, n_heads, cond_dim, mlp_ratio=4, dropout=0.1):
        super().__init__()
        self.n_heads, self.dropout = n_heads, dropout
        self.norm1 = LayerNorm(dim)
        self.attn_qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.attn_out = nn.Linear(dim, dim, bias=False)
        self.norm2 = LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, mlp_ratio * dim), nn.GELU(approximate='tanh'),
                                 nn.Linear(mlp_ratio * dim, dim))
        self.adaLN_modulation = nn.Linear(cond_dim, 6 * dim)
        self.adaLN_modulation.weight.data.zero_()
        self.adaLN_modulation.bias.data.zero_()

    def forward(self, x, cos, sin, c):
        b, s = x.shape[0], x.shape[1]
        shift1, scale1, gate1, shift2, scale2, gate2 = self.adaLN_modulation(c)[:, None].chunk(6, dim=2)
        q, k, v = self.attn_qkv(modulate(self.norm1(x), shift1, scale1)).view(b, s, 3, self.n_heads, -1).unbind(dim=2)
        q, k = apply_rotary(q, cos, sin), apply_rotary(k, cos, sin)
        a = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        x = residual(self.attn_out(a.transpose(1, 2).reshape(b, s, -1)), gate1, x, self.dropout, self.training)
        return residual(self.mlp(modulate(self.norm2(x), shift2, scale2)), gate2, x, self.dropout, self.training)


class FinalLayer(nn.Module):
    def __init__(self, hidden, out, cond_dim):
        super().__init__()
        self.norm_final = LayerNorm(hidden)
        self.linear = nn.Linear(hidden, out)
        self.linear.weight.data.zero_()
        self.linear.bias.data.zero_()
        self.adaLN_modulation = nn.Linear(cond_dim, 2 * hidden)
        self.adaLN_modulation.weight.data.zero_()
        self.adaLN_modulation.bias.data.zero_()


class DiT(nn.Module):
    """MDLM's DiT without time conditioning (sigma = 0, so the conditioning vector c is a learned constant)."""

    def __init__(self, vocab_size, hidden, cond_dim, n_blocks, n_heads, dropout=0.1):
        super().__init__()
        self.n_heads = n_heads
        self.embedding = nn.Parameter(torch.empty((vocab_size, hidden)))
        nn.init.kaiming_uniform_(self.embedding, a=math.sqrt(5))
        self.sigma_map = TimestepEmbedder(cond_dim)
        self.blocks = nn.ModuleList([Block(hidden, n_heads, cond_dim, dropout=dropout) for _ in range(n_blocks)])
        self.output_layer = FinalLayer(hidden, vocab_size, cond_dim)
        self.bf16 = False  # blocks and output layer in bf16 on a GPU (as the upstream fast path)

    def cond(self, b, device):
        return F.silu(self.sigma_map(torch.zeros(b, device=device)))

    def forward(self, x):
        """Input embeddings (b, s, hidden) -> last-block states, conditioning vector."""
        c = self.cond(x.shape[0], x.device)
        cos, sin = rotary(x.shape[1], x.shape[-1] // self.n_heads, x.device)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=self.bf16):
            for block in self.blocks:
                x = block(x, cos, sin, c)
        return x, c

    def head(self, x, c):
        """Logits of the output layer at the given positions x (..., hidden); c is the same for every row."""
        layer = self.output_layer
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=self.bf16):
            shift, scale = layer.adaLN_modulation(c[:1])[:, None].chunk(2, dim=2)
            ndim = x.ndim
            x = modulate(layer.norm_final(x), shift, scale)
            return layer.linear(x.reshape(x.shape[-ndim:]))


# ------------------------------------------------------------------------------------- numerical diffusion
def float_encoder():
    mid = int(AE_DIM ** 0.5 + 0.1)
    enc = nn.Sequential(nn.Linear(1, mid), nn.LayerNorm(mid, elementwise_affine=False), nn.SiLU(inplace=True),
                        nn.Linear(mid, mid), nn.LayerNorm(mid, elementwise_affine=False), nn.SiLU(inplace=True),
                        nn.Linear(mid, AE_DIM), nn.LayerNorm(AE_DIM, elementwise_affine=False), nn.SiLU(inplace=True))
    return frozen(enc, 'floatenc-512.pt')


def float_decoder():
    return frozen(nn.Sequential(nn.LayerNorm(AE_DIM, elementwise_affine=False), nn.Linear(AE_DIM, 1, bias=False)),
                  'floatdec-512.pt')


def frozen(net, name):
    """Upstream's pretrained number autoencoder (an autoencoder of N(0, 1) values), never trained here."""
    net.load_state_dict(torch.load(os.path.join(HERE, name), map_location='cpu', weights_only=True))
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


class PowerMeanNoisePerColumn(nn.Module):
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


class PositionalEmbedding(nn.Module):
    def __init__(self, num_channels, max_positions=10000):
        super().__init__()
        self.num_channels, self.max_positions = num_channels, max_positions

    def forward(self, x):
        freqs = torch.arange(self.num_channels // 2, dtype=torch.float32, device=x.device) / (self.num_channels // 2)
        x = x.ger(((1 / self.max_positions) ** freqs).to(x.dtype))
        return torch.cat([x.cos(), x.sin()], dim=1)


class NumericalDiffusion(nn.Module):
    """EDM preconditioning (sigma_data 1, sigma conditioning); x_in -> number features + time embedding ->
    projector -> rescaled to the RMS of the token embeddings (the positions of the numerical cells)."""

    def __init__(self, output_dim, tgt_rms, num_numerical, dropout=0.2):
        super().__init__()
        self.map_noise = PositionalEmbedding(AE_DIM)
        self.floatenc, self.floatdec = float_encoder(), float_decoder()
        self.time_embed = nn.Sequential(nn.Linear(AE_DIM, AE_DIM), nn.SiLU(), nn.Linear(AE_DIM, AE_DIM))
        self.projector = nn.Sequential(nn.LayerNorm(AE_DIM, eps=1e-6), nn.Linear(AE_DIM, 1024), nn.SiLU(),
                                       nn.Dropout(dropout), nn.Linear(1024, output_dim),
                                       nn.LayerNorm(output_dim, eps=1e-6))
        self.out_projector = nn.Sequential(nn.LayerNorm(output_dim, eps=1e-6), nn.Linear(output_dim, 1024), nn.SiLU(),
                                           nn.Dropout(dropout), nn.Linear(1024, AE_DIM))
        self.register_buffer('tgt_embed_rms', torch.tensor(tgt_rms, dtype=torch.float32))
        self.num_schedule = PowerMeanNoisePerColumn(num_numerical, **SCHEDULE)
        self.output_dim = output_dim

    def forward(self, x_num, sigma, noise=True):
        """-> c_skip, x_t, c_out, features (b, d_num, output_dim). noise: add sigma * N(0, 1) first (training)."""
        if x_num.shape[1] == 0:  # a table without numerical columns
            empty = x_num.new_zeros((x_num.shape[0], 0))
            return empty, empty, empty, x_num.new_zeros((x_num.shape[0], 0, self.output_dim))
        x_t = x_num + torch.randn_like(x_num) * sigma if noise else x_num
        x_t, sigma = x_t.float(), sigma.float()
        c_skip = 1 / (sigma ** 2 + 1)
        c_out = sigma / (sigma ** 2 + 1).sqrt()
        c_in = 1 / (1 + sigma ** 2).sqrt()
        emb = self.map_noise((sigma.log() / 4).flatten())
        emb = self.time_embed(emb.reshape(emb.shape[0], 2, -1).flip(1).reshape(*emb.shape))  # swap sin / cos
        f = self.floatenc((c_in * x_t).unsqueeze(-1))
        f = f + emb.reshape(f.size(0), f.size(1), -1)
        f = self.projector(f)
        f = f * (self.tgt_embed_rms / f.float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8))
        return c_skip, x_t, c_out, f

    def back_projection(self, c_skip, x_t, c_out, features):
        F_x = self.floatdec(self.out_projector(features)).reshape(x_t.size(0), x_t.size(1))
        return c_skip * x_t + c_out * F_x.float()

    @staticmethod
    def edm_loss(pred, y, sigma):
        return (sigma ** 2 + 1) / sigma ** 2 * (pred - y) ** 2


# --------------------------------------------------------------------------------------------- the cell model
class CellDLM(nn.Module):
    """Positions: the numerical cells first, then the categorical cells (TabDLM's column order).
    vocab: per categorical column its list of values; ids are offsets into one shared vocabulary, [MASK] last."""

    def __init__(self, n_num, vocab, blocks=12, hidden=256, heads=4, cond=128):
        super().__init__()
        self.n_num, self.n_cat = n_num, len(vocab)
        offset = np.cumsum([0] + [len(v) for v in vocab])
        self.n_values = int(offset[-1])
        self.mask_id = self.n_values
        self.stochastic = n_num > 0  # upstream turns the stochastic sampler off without numerical columns
        self.dlm = DiT(self.n_values + 1, hidden, cond, blocks, heads)
        self.column = nn.Parameter(torch.randn(n_num + self.n_cat, hidden) * 0.02)
        self.num = NumericalDiffusion(hidden, self.dlm.embedding.detach().pow(2).mean().sqrt().item(), n_num)
        allowed = torch.zeros(self.n_cat, self.n_values + 1, dtype=torch.bool)
        for j, (o, values) in enumerate(zip(offset[:-1], vocab)):
            allowed[j, o:o + len(values)] = True
        self.register_buffer('allowed', allowed, persistent=False)
        self.register_buffer('offset', torch.tensor(offset[:-1], dtype=torch.long), persistent=False)

    def hidden(self, features, cat):
        """Numerical-cell features (b, d_num, hidden) and categorical ids (b, d_cat) -> last-block states."""
        x = self.dlm.embedding[cat]
        return self.dlm(torch.cat([features.to(x.dtype), x], 1) + self.column)

    def loss(self, x_num, cat, eps=1e-3):
        """Upstream's joint loss: masked-token cross-entropy averaged over the masked cells of each row (mask rate
        (1 - eps) t + eps), EDM loss of the numerical cells at noise sigma(t). Fixed shapes, so it compiles whole."""
        b = cat.shape[0]
        t = torch.rand(b, device=cat.device)
        masked = torch.rand(cat.shape, device=cat.device) < ((1 - eps) * t + eps)[:, None]
        with torch.autocast('cuda', enabled=False):
            sigma = self.num.num_schedule.total_noise(t[:, None])
            c_skip, x_t, c_out, features = self.num(x_num, sigma)
        h, c = self.hidden(features, torch.where(masked, self.mask_id, cat))
        num_loss = h.new_zeros((), dtype=torch.float32)
        if self.n_num:
            with torch.autocast('cuda', enabled=False):
                pred = self.num.back_projection(c_skip, x_t, c_out, h[:, :self.n_num].float())
                num_loss = self.num.edm_loss(pred, x_num, sigma).mean()
        cat_loss = h.new_zeros((), dtype=torch.float32)
        if self.n_cat:
            logits = self.dlm.head(h[:, self.n_num:], c).float().masked_fill(~self.allowed, float('-inf'))
            ce = -F.log_softmax(logits, -1).gather(2, cat[..., None]).squeeze(-1)
            cat_loss = (torch.where(masked, ce, 0.0).sum(1) / masked.sum(1).clamp_min(1)).mean()
        return cat_loss, num_loss

    def schedule(self, steps):
        """Upstream's num_diffusion_init without the prior draw: times, stochastic times and sigma chains."""
        t = torch.linspace(0, 1, steps, device=self.column.device)[:, None]
        s_cur = self.num.num_schedule.total_noise(t)
        s_next = torch.zeros_like(s_cur)
        s_next[1:] = s_cur[:-1]
        if self.stochastic:
            gamma = min(S_CHURN / steps, np.sqrt(2) - 1) * (S_MIN <= s_cur) * (s_cur <= S_MAX)
            s_hat = s_cur + gamma * s_cur
            t_hat = torch.min(self.num.num_schedule.inverse_to_t(s_hat), dim=-1, keepdim=True).values
            zero_gamma = (gamma == 0).any()
            t_hat[zero_gamma] = t[zero_gamma]
            out = (t_hat > 1).squeeze()
            s_hat[out] = s_cur[out]
            t_hat[out] = t[out]
        else:
            t_hat, s_hat = t, s_cur
        return s_cur, s_next, s_hat

    @torch.no_grad()
    def sample(self, b, steps, temperature=1.0):
        """Joint reverse process: one Euler step of the numerical cells per step (stochastic churn, no 2nd order),
        and the categorical cells unmasked in a random order, spread evenly over the steps, each drawn by Gumbel-max
        among the values of its column."""
        device = self.column.device
        s_cur, s_next, s_hat = self.schedule(steps)
        x_num = torch.randn((b, self.n_num), device=device) * s_cur[-1]
        cat = torch.full((b, self.n_cat), self.mask_id, dtype=torch.long, device=device)
        order = torch.rand(b, self.n_cat, device=device).argsort(1)
        for k, i in enumerate(reversed(range(steps))):
            x_hat = x_num + (s_hat[i] ** 2 - s_cur[i] ** 2).sqrt() * S_NOISE * torch.randn_like(x_num)
            with torch.autocast('cuda', enabled=False):
                c_skip, x_t, c_out, features = self.num(x_hat.float(), s_hat[i].unsqueeze(0).repeat(b, 1), noise=False)
            h, c = self.hidden(features, cat)
            if self.n_num:
                with torch.autocast('cuda', enabled=False):
                    pred = self.num.back_projection(c_skip, x_t, c_out, h[:, :self.n_num].float())
                x_num = x_hat + (s_next[i] - s_hat[i]) * (x_hat - pred) / s_hat[i]
            lo, hi = k * self.n_cat // steps, (k + 1) * self.n_cat // steps
            if hi > lo:  # only the cells committed at this step go through the output layer
                chosen = order[:, lo:hi]
                picked = h[:, self.n_num:].gather(1, chosen[..., None].expand(-1, -1, h.size(-1)))
                logits = self.dlm.head(picked, c).float().masked_fill(~self.allowed[chosen], float('-inf'))
                logits = logits.double() / temperature - torch.log(-torch.log(torch.rand_like(logits, dtype=torch.float64)))
                cat = cat.scatter(1, chosen, logits.argmax(-1))
        return x_num, cat - self.offset
