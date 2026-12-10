import json
import matplotlib.pyplot as plt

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
    
def plot_heatmap(drops, ratios, layer_names, png_path, title):
    fig, ax = plt.subplots(figsize=(6, 12))
    im = ax.imshow(drops, cmap='Reds', aspect='auto', vmin=0)
    fig.colorbar(im, ax=ax, label='R@1 drop (percentage points)')
    ax.set_xticks(range(len(ratios))) 
    ratio_labels = []
    for r in ratios:
        ratio_labels.append(f'{r:.0%}') 
    ax.set_xticklabels(ratio_labels)
    ax.set_yticks(range(len(layer_names)))
    ax.set_yticklabels(layer_names)
    ax.set_xlabel('Fraction of layer weights pruned')
    ax.set_ylabel('Conv layer')
    ax.set_title(title)
    fig.savefig(png_path, bbox_inches='tight', dpi=150)    
        
        
if __name__ == '__main__':
    results = load_results('logs/sensitivity_resnet50_finegrained_low.json')
    drops, ratios, layer_names = build_drop_matrix(results)
    plot_heatmap(drops, ratios, layer_names,'logs/sensitivity_test_ResNet50.png','Fine-grained sensitivity scan of ResNet50')
