"""TabPC's circuit (upstream src/models/probabilistic_circuit.py and src/circuits/hetero_tabular_data_api.py): one
input layer per column (categorical for categorical codes, discretised logistic for integers, Gaussian otherwise), a
Chow-Liu tree region graph on the data binned in 15 bins, CP sum-product layers, softmax sum weights initialised from
a normal, compiled by cirkit (github.com/dylanponsford/cirkit at cc02ed2, GPL-3.0, pip-installed) for the torch
backend in the log-sum-exp semiring with folding."""
import torch
from cirkit.pipeline import PipelineContext, compile
from cirkit.templates import utils
from cirkit.templates.data_modalities import tabular_data
from cirkit.templates.region_graph.algorithms import chow_liu


def mutual_info_by_row(data, alpha=0.01, num_categories=None, chunk_size=None):
    """cirkit's _categorical_mutual_info one feature row at a time (same formula and result; the
    features^2 x categories^2 table of Diabetes needs more than 16 GB at once)."""
    n, f = data.shape
    k = int(data.max().item()) + 1 if num_categories is None else num_categories
    cols = data.t()
    diag = torch.zeros(f, k, dtype=torch.long, device=data.device).scatter_add_(-1, cols, torch.ones_like(cols))
    marginals = (diag + k * alpha) / (n + k ** 2 * alpha)
    mi = torch.zeros(f, f, device=data.device)
    for i in range(f):
        values = cols[i] * k + cols
        joint = torch.zeros(f, k * k, dtype=torch.long, device=data.device).scatter_add_(-1, values, torch.ones_like(values))
        joint = (joint.view(f, k, k) + alpha) / (n + k ** 2 * alpha)
        joint[i] = torch.diag_embed(marginals[i])
        outer = marginals[i].view(1, k, 1) * marginals.view(f, 1, k)
        mi[i] = (joint * (joint.log() - outer.log())).sum(dim=(1, 2))
    return mi.fill_diagonal_(0)


chow_liu._categorical_mutual_info = mutual_info_by_row


def input_layers(x, types):
    layers = []
    for j, t in enumerate(types.values()):
        col = x[:, j]
        if 'cat' in t:  # at least 2 categories (cirkit needs 2; a constant column has 1)
            layers.append({'name': 'categorical', 'args': {'num_categories': max(2, len(torch.unique(col)))}})
        elif 'int' in t:
            layers.append({'name': 'discretized_logistic',
                           'args': {'marginal_mean': col.float().mean().item(), 'marginal_stddev': col.float().std().item()}})
        else:
            layers.append({'name': 'gaussian', 'args': {}})
    return layers


def symbolic_circuit(x, types, units):
    return tabular_data(region_graph='chow-liu-tree' if x.shape[1] > 2 else 'random-binary-tree', bin_for_mi=15,
                        num_features=x.shape[1], data=torch.nan_to_num(x, nan=0.0),
                        input_layers=input_layers(x, types), num_input_units=units, sum_product_layer='cp',
                        num_sum_units=units,
                        sum_weight_param=utils.Parameterization(activation='softmax', initialization='normal'))


def compile_circuit(symbolic):
    return compile(symbolic, ctx=PipelineContext(backend='torch', semiring='lse-sum', fold=True, optimize=False))
