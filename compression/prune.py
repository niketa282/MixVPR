import json

from compression.models import load_mobilenetv2_baseline, load_resnet50_baseline
from compression.sensitivity import scannable_convs, prune_fine_grained_
from compression.evaluate import evaluate, load_pitts30k_test

def prune_model_(model, layer_ratios):
    'prune every layer by its own ratio, in place'
    for name, conv in scannable_convs(model):
        # TODO 1: look up this layer's ratio in layer_ratios
        ratio = layer_ratios[name]
        # TODO 2: prune this layer by that ratio
        prune_fine_grained_(conv, ratio)


def measure_sparsity(model):
    'what fraction of the weights are really zero?'
    zeros = 0
    total = 0
    for name, conv in scannable_convs(model):
        zeros += (conv.weight == 0).sum().item()
        total += conv.weight.numel()
    return zeros / total


if __name__ == '__main__':
    loaders = {'mobilenetv2': load_mobilenetv2_baseline,
               'resnet50': load_resnet50_baseline}
    ds = load_pitts30k_test()
    results = {}

    for model_name, load_model in loaders.items():
        with open(f'results/ratios_{model_name}_finegrained.json') as f:
            all_ratios = json.load(f)

        baseline = evaluate(load_model().to('cuda'), ds)
        print(model_name, 'baseline R@1:', baseline[1])
        results[model_name] = {'baseline': baseline}

        for target in all_ratios:
            # TODO 1: load a fresh model and put it on the GPU
            model = load_model().to('cuda')
            # TODO 2: prune it with this target's ratios
            prune_model_(model, all_ratios[target])
            sparsity = measure_sparsity(model)
            r = evaluate(model, ds)
            print(model_name, target, 'sparsity:', round(sparsity, 4),
                  'R@1:', r[1], 'drop:', round(baseline[1] - r[1], 2))
            results[model_name][target] = {'sparsity': sparsity, 'recalls': r}

    with open('results/exp1b_prune_only_test.json', 'w') as f:
        json.dump(results, f, indent=2)