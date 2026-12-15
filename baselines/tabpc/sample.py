"""TabPC sampling: as many rows as the training table, drawn from the circuit (cirkit's backward sampling query) in
batches of 10,000 and mapped back through the preprocessing pipeline to the original columns and types.

usage: python sample.py --table magic --out s0.csv [--gpu 0] [--work runs/tabpc/magic] [--seed k]
       python sample.py --table magic --out samples/ --draws 20 [--first i --stride n]   (draw k uses seed k)"""
import os
import pickle
import sys
import time

import torch
from cirkit.backend.torch.queries import SamplingQuery

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
import common
from model import compile_circuit

if __name__ == '__main__':
    p = common.sample_parser()
    p.add_argument('--batch', type=int, default=10000)
    args = p.parse_args()
    work = common.work_dir('tabpc', args.table, args.work)
    device = common.device_of(args.gpu)
    common.speedups(device)
    with open(os.path.join(work, 'model.pkl'), 'rb') as f:
        state = pickle.load(f)
    circuit = compile_circuit(state['symbolic'])
    circuit.load_state_dict(torch.load(os.path.join(work, 'circuit.pt')))
    circuit.to(device).eval()

    for seed, path in common.draws(args):
        common.seed_all(seed)
        t0 = time.time()
        query = SamplingQuery(circuit, backward=True)
        n = common.sample_size(args.table)
        with torch.no_grad():
            x = torch.cat([query(num_samples=min(args.batch, n - i))[0].cpu() for i in range(0, n, args.batch)])
        state['pipe'].reverse(x).to_csv(path, index=False)
        print(f'{n} rows in {time.time() - t0:.1f} s -> {path}')
