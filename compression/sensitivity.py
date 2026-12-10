"""Sensitivity scan: how much does Recall@1 drop when ONE layer is pruned?

For each conv layer (except the first):
    1. remember its weights
    2. prune it by some ratio (10%, 20%, ...)
    3. measure Recall@1 on Pitts30k-test
    4. put the weights back, so the next layer starts from the untouched model

Fragile layers show a big drop; robust ones barely move. The results are
saved to JSON and later turned into per-layer ratio lists.

This file does the FINE-GRAINED scan (single weights, used by 1b and 1c).
The channel scan (1a) comes next.

Quick test on 2 layers, 2 ratios:
    python -m compression.sensitivity --max-layers 2 --ratios 0.3 0.5
Full scan (submit as a SLURM job):
    python -m compression.sensitivity
"""
import argparse
import json
import time

import torch

from compression.evaluate import evaluate, load_pitts30k_val
from compression.models import load_resnet50_baseline, load_mobilenetv2_baseline


def scannable_convs(model):
    """Every conv in the backbone except the first one (which we never prune)."""
    convs = [(name, m) for name, m in model.backbone.named_modules()
             if isinstance(m, torch.nn.Conv2d)]
    return convs[1:]


@torch.no_grad()
def prune_fine_grained_(conv, ratio):
    """Zero the `ratio` fraction of this conv's weights with the smallest |w|, in place."""
    w = conv.weight
    k = int(ratio * w.numel())        # how many weights to remove
    if k == 0:
        return

    # TODO 1: find the k-th smallest absolute value, then set every weight
    #         at or below it to zero.
    #   hint: w.abs().flatten().kthvalue(k).values gives the k-th smallest |w|
    #         then w[w.abs() <= threshold] = 0
    val, idx = w.abs().flatten().kthvalue(k)
    w[w.abs() <= val] = 0


@torch.no_grad()      # we only test, never train, so no gradients anywhere in here
def scan(model, ds, ratios, max_layers=None):
    layers = scannable_convs(model)[:max_layers]
    baseline = evaluate(model, ds)[1]
    print(f'baseline R@1 = {baseline:.2f}   ({len(layers)} layers x {len(ratios)} ratios)')

    results = {'baseline_r1': baseline, 'ratios': ratios, 'layers': {}}
    for i, (name, conv) in enumerate(layers):
        # TODO 2: save a copy of this layer's weights so you can put them back.
        #         Why must it be a copy (.clone()) and not just `original = conv.weight`?
        original = conv.weight.clone()

        results['layers'][name] = {}
        for r in ratios:
            t = time.time()
            prune_fine_grained_(conv, r)
            r1 = evaluate(model, ds)[1]
            results['layers'][name][r] = r1
            print(f'[{i+1}/{len(layers)}] {name:40s} ratio {r:.0%}: '
                  f'R@1 {r1:.2f} (drop {baseline - r1:+.2f})  {time.time() - t:.0f}s')

            # TODO 3: put the original weights back before the next ratio.
            #   hint: conv.weight.copy_(original)
            conv.weight.copy_(original)

    return results


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--ratios', type=float, nargs='+', default=[0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9])
    p.add_argument('--max-layers', type=int, default=None, help='scan only the first N layers (for testing)')
    p.add_argument('--out', default=None)
    p.add_argument('--model', choices=['resnet50', 'mobilenetv2'], default='resnet50')
    args = p.parse_args()
    if args.out is None:
        args.out = f'logs/sensitivity_{args.model}_finegrained_val.json'
    
    loaders = {'resnet50': load_resnet50_baseline, 'mobilenetv2': load_mobilenetv2_baseline}
    model = loaders[args.model]().to('cuda')
    results = scan(model, load_pitts30k_val(), args.ratios, args.max_layers)

    with open(args.out, 'w') as f:
        json.dump(results, f, indent=2)
    print('saved', args.out)
