"""Horizontal bar chart of the prune-only results (fine-grained, no fine-tuning, no INT8).

Shows how far R@1 falls below each model's own baseline at every sparsity target.
Saves a white version (thesis) and a dark version (slides).

    python -m compression.plot_prune_only
"""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

IN_FILE = 'results/exp1b_prune_only_test.json'
MODELS = {'mobilenetv2': 'MobileNetV2', 'resnet50': 'ResNet50'}
GAP = 0.6       # extra space between the two models

# output file -> colours
STYLES = {
    'results/exp1b_prune_only_test.png':
        {'back': '#ffffff', 'text': '#191919', 'bar': '#257de0', 'negative': '#ec4647'},
    'results/exp1b_prune_only_test_dark.png':
        {'back': '#191919', 'text': '#efefef', 'bar': '#6aabf1', 'negative': '#eb6263'},
}


def load_rows():
    'one (label, drop, y position) per bar, top to bottom'
    with open(IN_FILE) as f:
        results = json.load(f)
    rows = []
    y = 0
    for key, name in MODELS.items():
        baseline = results[key]['baseline']['1']
        for target in results[key]:
            if target == 'baseline':
                continue
            drop = baseline - results[key][target]['recalls']['1']
            rows.append((f'{name} {float(target):.0%}', drop, y))
            y += 1
        y += GAP
    return rows


def plot(rows, out_file, style):
    labels, drops, ys = zip(*rows)
    colours = [style['negative'] if d < 0 else style['bar'] for d in drops]

    fig, ax = plt.subplots(figsize=(8, 4), facecolor=style['back'])
    ax.set_facecolor(style['back'])
    # the thin edge keeps near-zero bars visible as a hairline
    ax.barh(ys, drops, height=0.68, color=colours, edgecolor=colours, linewidth=0.8)

    # the numbers sit in one right-aligned column
    right = max(drops) * 1.16
    for y, d in zip(ys, drops):
        ax.text(right, y, f'{d:.2f}', ha='right', va='center',
                color=style['text'], fontweight='bold')

    ax.set_yticks(ys)
    ax.set_yticklabels(labels, color=style['text'])
    ax.invert_yaxis()
    ax.set_xlim(-0.5, right)
    ax.set_xticks([])
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)

    fig.suptitle('Drop in R@1 after fine-grained pruning\n'
                 '(percentage points, Pitts30k-test, no fine-tuning)',
                 x=0.02, ha='left', fontsize=11, fontweight='bold', color=style['text'])
    fig.tight_layout()
    fig.savefig(out_file, dpi=200, facecolor=style['back'])
    plt.close(fig)
    print('saved', out_file)


if __name__ == '__main__':
    plt.rcParams['font.family'] = 'monospace'
    rows = load_rows()
    for out_file, style in STYLES.items():
        plot(rows, out_file, style)
