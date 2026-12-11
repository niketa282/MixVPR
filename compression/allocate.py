from compression.plot_sensitivity import load_results, build_drop_matrix
from compression.models import load_mobilenetv2_baseline, load_resnet50_baseline
from compression.sensitivity import scannable_convs
import json

def find_tolerance(drops, ratios, limit=0.5):
    tolerance = 0
    for r, drop in zip(ratios, drops):
        if drop > limit:
            break
        tolerance = r
    return tolerance

def overall_sparsity(layer_ratios, sizes):
    'if I prune each layer by these ratios, how much of the whole backbone is gone'
    removed = 0
    for ratio, size in zip(layer_ratios, sizes):
        removed += ratio * size
    return (removed / sum(sizes))

def scale_to_target(tolerances, sizes, target, cap=0.9):
    knob = target / overall_sparsity(tolerances, sizes)
    new_ratios = [min(t * knob, cap) for t in tolerances]
    while overall_sparsity(new_ratios, sizes) < target - 0.0001:
        knob += 0.001
        new_ratios = [min(t * knob, cap) for t in tolerances]
    return new_ratios

def make_ratios(scan_file, model, out_file):
    results = load_results(scan_file)
    drops, ratios, layer_names = build_drop_matrix(results)
    tolerances = []
    for name, row in zip(layer_names, drops):
        tolerances.append(find_tolerance(row, ratios))

    sizes = []
    for name, conv in scannable_convs(model):
        sizes.append(conv.weight.numel())
    print(len(tolerances), len(sizes), sum(sizes))
    print(overall_sparsity(tolerances, sizes))

    all_ratios = {}
    for target in [0.1, 0.2, 0.3, 0.5, 0.7]:
        new_ratios = scale_to_target(tolerances, sizes, target)
        print(target, max(new_ratios), overall_sparsity(new_ratios, sizes))
        all_ratios[str(target)] = dict(zip(layer_names, new_ratios))

    with open(out_file, 'w') as f:
        json.dump(all_ratios, f, indent=2)


if __name__ == '__main__':
    make_ratios('results/sensitivity_mobilenetv2_finegrained_val.json',
                load_mobilenetv2_baseline(),
                'results/ratios_mobilenetv2_finegrained.json')
    make_ratios('results/sensitivity_resnet50_finegrained_val.json',
                load_resnet50_baseline(),
                'results/ratios_resnet50_finegrained.json')