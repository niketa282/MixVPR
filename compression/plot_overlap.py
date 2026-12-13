"""Line chart: how many of the same weights do P->Q and Q->P remove?

Solid lines: measured overlap at every sparsity target.
Dashed lines: the overlap two random picks would have (same per-layer ratios).
No GPU and no evaluation needed, it only prunes and counts zeros.

    python -m compression.plot_overlap
"""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch

from compression.models import load_mobilenetv2_baseline, load_resnet50_baseline
from compression.order import measure_overlap
from compression.sensitivity import scannable_convs

OUT_FILE = 'results/exp1b_overlap.png'
# key in the file names -> (label, colour, loader)
MODELS = {'mobilenetv2': ('MobileNetV2', '#f47230', load_mobilenetv2_baseline),
          'resnet50': ('ResNet50', '#257de0', load_resnet50_baseline)}


def random_overlap(sizes, layer_ratios):
    'expected overlap if both orders removed weights at random, layer by layer'
    both = sum(sizes[n] * layer_ratios[n] ** 2 for n in sizes)
    removed = sum(sizes[n] * layer_ratios[n] for n in sizes)
    return both / removed


if __name__ == '__main__':
    fig, ax = plt.subplots(figsize=(7, 4.4))
    for key, (label, colour, load_model) in MODELS.items():
        with open(f'results/ratios_{key}_finegrained.json') as f:
            all_ratios = json.load(f)
        sizes = {n: c.weight.numel() for n, c in scannable_convs(load_model())}

        x, measured, chance = [], [], []
        for target in all_ratios:
            torch.manual_seed(0)
            x.append(100 * float(target))
            measured.append(100 * measure_overlap(load_model, all_ratios[target]))
            chance.append(100 * random_overlap(sizes, all_ratios[target]))
            print(label, target, f'overlap {measured[-1]:.1f}%  random {chance[-1]:.1f}%')

        ax.plot(x, measured, color=colour, linewidth=2, marker='o', markersize=7, label=label)
        ax.plot(x, chance, color=colour, linewidth=1.5, linestyle='--', alpha=0.7,
                label=f'{label}, if picked at random')
        offset, va = (2.5, 'bottom') if key == 'mobilenetv2' else (-3, 'top')
        for xi, m in zip(x, measured):
            ax.text(xi, m + offset, f'{m:.0f}%', ha='center', va=va, fontsize=9, color='#333333')

    ax.set_xticks(x)
    ax.set_xticklabels([f'{v:.0f}%' for v in x])
    ax.set_ylim(0, 108)
    ax.set_yticks(range(0, 101, 20))
    ax.set_yticklabels([f'{v}%' for v in range(0, 101, 20)])
    ax.set_xlabel('Overall sparsity of the prunable backbone weights')
    ax.set_ylabel('Overlap (% of removed weights)')
    ax.set_title('Weights removed by both P→Q and Q→P (fine-grained pruning)', fontsize=11)
    ax.yaxis.grid(True, color='#e5e5e5', linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=9)

    fig.tight_layout()
    fig.savefig(OUT_FILE, dpi=200)
    print('saved', OUT_FILE)
