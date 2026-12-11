"""Heatmap of a sensitivity scan: R@1 drop per layer (rows) and pruning ratio (columns).

One panel per stage of the backbone (grouped by feature-map size), one shared colour bar.
Red = R@1 went down, blue = R@1 went up (noise), white = no change.

Several result files (e.g. the 10-50% and 70-90% runs) are joined into one set of columns.

    python -m compression.plot_sensitivity --model resnet50 \
        --files results/sensitivity_resnet50_finegrained_low.json \
                results/sensitivity_resnet50_finegrained_high.json
"""
import argparse
import json

import matplotlib.pyplot as plt
import numpy as np

COLOUR_CAP = 10 


def load_results(filename):
    with open(filename) as f:
        results = json.load(f)
    return results


def build_drop_matrix(results):
    ratios = results['ratios']
    layer_names = list(results['layers'].keys())
    baseline = results['baseline_r1']
    drops = []
    for name in layer_names:
        row = []
        for r in ratios:
            r1 = results['layers'][name][str(r)]
            row.append(baseline - r1)
        drops.append(row)
    return drops, ratios, layer_names


def join_results(filenames):
    """Join several scans of the same model side by side: same layers, more ratio columns."""
    drops, ratios, layer_names = build_drop_matrix(load_results(filenames[0]))
    for filename in filenames[1:]:
        more_drops, more_ratios, more_names = build_drop_matrix(load_results(filename))
        assert more_names == layer_names, f'{filename} has different layers'
        for i in range(len(drops)):
            drops[i] = drops[i] + more_drops[i]
        ratios = ratios + more_ratios
    return drops, ratios, layer_names


# ---- how to group and label each model's layers -------------------------------------

# Panel titles give the size of the feature map each stage outputs, at 320 px input
RESNET50_STAGES = {'layer1': 'layer1 (80×80)', 'layer2': 'layer2 (40×40)', 'layer3': 'layer3 (20×20)'}


def resnet50_stage(name):
    # 'model.layer2.0.conv1' -> 'layer2 (40×40)'
    return RESNET50_STAGES[name.split('.')[1]]


def resnet50_short(name):
    # 'model.layer2.0.conv1' -> '2.0.conv1', 'model.layer2.0.downsample.0' -> '2.0.ds'
    return name.replace('model.layer', '').replace('downsample.0', 'ds')


def mobilenetv2_stage(name):
    # MobileNetV2 has no stage names, so its blocks are grouped by output size
    block = int(name.split('.')[1])          # 'features.4.conv.1.0' -> 4
    if block == 1:
        return 'Block 1 (160×160)'
    if block <= 3:
        return 'Blocks 2–3 (80×80)'
    if block <= 6:
        return 'Blocks 4–6 (40×40)'
    return 'Blocks 7–13 (20×20)'


def mobilenetv2_short(name):
    # block 1 has no expand conv: conv.0 = depthwise, conv.1 = project
    # blocks 2+:                   conv.0 = expand, conv.1 = depthwise, conv.2 = project
    parts = name.split('.')
    block, idx = int(parts[1]), int(parts[3])
    roles = ['dw', 'project'] if block == 1 else ['expand', 'dw', 'project']
    return f'{block}.{roles[idx]}'


MODELS = {
    'resnet50': {'title': 'ResNet50', 'stage': resnet50_stage, 'short': resnet50_short},
    'mobilenetv2': {'title': 'MobileNetV2', 'stage': mobilenetv2_stage, 'short': mobilenetv2_short},
}


# ---- drawing -------------------------------------------------------------------------

def draw_panel(ax, drops, ratios, short_names, m):
    """One heatmap panel. m = biggest |drop| overall, so every panel uses the same colours."""
    im = ax.imshow(drops, cmap='RdBu_r', aspect='equal', vmin=-m, vmax=m)

    # numbers in cells: row i = layer, column j = ratio; ax.text wants (x, y) = (j, i)
    for i in range(len(short_names)):
        for j in range(len(ratios)):
            value = drops[i][j]
            if abs(value) > 0.6 * m:
                colour = 'white'
            else:
                colour = 'black'
            ax.text(j, i, f'{value:.2f}', ha='center', va='center', fontsize=7, color=colour)

    ratio_labels = []
    for r in ratios:
        ratio_labels.append(f'{r:.0%}')
    ax.set_xticks(range(len(ratios)))
    ax.set_xticklabels(ratio_labels, fontsize=8)
    ax.set_yticks(range(len(short_names)))
    ax.set_yticklabels(short_names, fontsize=8)
    ax.set_anchor('N')     # panels have different heights: line them up at the top
    return im


def plot_heatmap(drops, ratios, layer_names, model, png_path):
    info = MODELS[model]

    # split the layers into stages, keeping their order
    stages = {}
    for i, name in enumerate(layer_names):
        stages.setdefault(info['stage'](name), []).append(i)

    m =  COLOUR_CAP

    # Fixed layout in inches, so every cell in every panel is the same square size.
    cell = 0.42                    # size of one cell
    label_w = 0.85                 # room for the layer names left of each panel
    gap = 0.15                     # space between panels
    top, bottom = 0.65, 0.75       # room for titles above and ratio labels below
    cbar_w = 0.9                   # room for the colour bar on the right
    max_rows = max(len(rows) for rows in stages.values())
    fig_w = len(stages) * (label_w + len(ratios) * cell + gap) + cbar_w
    fig_h = top + max_rows * cell + bottom
    fig = plt.figure(figsize=(fig_w, fig_h))

    x = 0.0
    for stage, rows in stages.items():
        x += label_w
        w, h = len(ratios) * cell, len(rows) * cell
        # [left, bottom, width, height] as fractions of the figure; panels hang from the top
        ax = fig.add_axes([x / fig_w, (fig_h - top - h) / fig_h, w / fig_w, h / fig_h])
        stage_drops = [drops[i] for i in rows]
        stage_names = [info['short'](layer_names[i]) for i in rows]
        im = draw_panel(ax, stage_drops, ratios, stage_names, m)
        ax.set_title(stage, fontsize=10)
        x += w + gap

    cax = fig.add_axes([(x + 0.1) / fig_w, bottom / fig_h, 0.15 / fig_w, max_rows * cell / fig_h])
    fig.colorbar(im, cax=cax, label='R@1 drop (percentage points, capped at 10)',  extend='max')
    fig.text(0.5 * x / fig_w, 0.25 / fig_h, 'Fraction of layer weights pruned', ha='center', fontsize=10)
    fig.suptitle(f'Fine-grained sensitivity scan of {info["title"]}', y=1 - 0.15 / fig_h)
    fig.savefig(png_path, bbox_inches='tight', dpi=200)
    print('saved', png_path)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model', choices=list(MODELS), default='resnet50')
    p.add_argument('--files', nargs='+', default=['results/sensitivity_resnet50_finegrained_low.json'])
    p.add_argument('--out', default=None)
    args = p.parse_args()
    if args.out is None:
        args.out = f'results/sensitivity_{args.model}_finegrained.png'

    drops, ratios, layer_names = join_results(args.files)
    plot_heatmap(drops, ratios, layer_names, args.model, args.out)
