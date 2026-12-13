import json
import torch
from compression.models import load_mobilenetv2_baseline, load_resnet50_baseline
from compression.prune import prune_model_, measure_sparsity
from compression.quantize import (load_calibration_batches, calibrate,
                                  quantize_model_, round_activations_)
from compression.quantize import quantize_weights
from compression.evaluate import evaluate, load_pitts30k_test
from compression.sensitivity import scannable_convs


def prune_then_quantize_(model, layer_ratios, batches):
    'P→Q: prune first, then calibrate and quantize the pruned model'
    prune_model_(model, layer_ratios)
    biggest = calibrate(model, batches)
    quantize_model_(model)
    round_activations_(model, biggest)
    
# rank the fine grained pruning by the int8 numbers rather than real numbers
@torch.no_grad()
def prune_by_int8_(conv, ratio):
    'remove the weights with the smallest INT8 numbers'
    # TODO 1: get q for this layer (you don't need w_new here)
    q, _ = quantize_weights(conv.weight)
    # TODO 2: k = how many weights to remove
    k = int(ratio * q.numel())        # how many weights to remove
    if k == 0:
        return
    rank = q.abs() + 0.5 * torch.rand_like(q)    # break ties at random
    smallest = rank.flatten().argsort()[:k]      # positions of the k smallest
    conv.weight.view(-1)[smallest] = 0
    
    
def quantize_then_prune_(model, layer_ratios, batches):
    'Q→P: quantize first, prune by the INT8 numbers, then re-calibrate'
    # TODO 1: round the weights to INT8
    quantize_model_(model)
    for name, conv in scannable_convs(model):
        # TODO 2: prune this layer with prune_by_int8_, using its own ratio
        prune_by_int8_(conv, layer_ratios[name])
    # TODO 3: calibrate, save the result as biggest
    biggest = calibrate(model, batches)
    # TODO 4: round the activations
    round_activations_(model, biggest)
    
def measure_overlap(load_model, layer_ratios):
    'of the weights P→Q removes, what fraction does Q→P remove too?'
    a = load_model()      # will be pruned by real values   (P→Q)
    b = load_model()      # will be pruned by INT8 numbers  (Q→P)
    prune_model_(a, layer_ratios)
    for name, conv in scannable_convs(b):
        prune_by_int8_(conv, layer_ratios[name])

    both = 0
    removed = 0
    for (_, conv_a), (_, conv_b) in zip(scannable_convs(a), scannable_convs(b)):
        zero_a = conv_a.weight == 0
        zero_b = conv_b.weight == 0
        both += (zero_a & zero_b).sum().item()
        # TODO 1: add the number of weights P→Q removed to `removed`
        removed += zero_a.sum().item()
    # TODO 2: return the overlap
    return both/removed

if __name__ == '__main__':
    loaders = {'mobilenetv2': load_mobilenetv2_baseline,
               'resnet50': load_resnet50_baseline}
    orders = {'PQ': prune_then_quantize_, 'QP': quantize_then_prune_}
    batches = [b.to('cuda') for b in load_calibration_batches()]
    test = load_pitts30k_test()
    results = {}

    for model_name, load_model in loaders.items():
        with open(f'results/ratios_{model_name}_finegrained.json') as f:
            all_ratios = json.load(f)

        # INT8 only, no pruning
        model = load_model().to('cuda')
        biggest = calibrate(model, batches)
        quantize_model_(model)
        round_activations_(model, biggest)
        results[model_name] = {'int8_only': evaluate(model, test)}
        print(model_name, 'INT8 only', results[model_name]['int8_only'])

        for target in all_ratios:
            torch.manual_seed(0)
            overlap = measure_overlap(load_model, all_ratios[target])
            results[model_name][target] = {'overlap': overlap}

            for order_name, compress_ in orders.items():
                torch.manual_seed(0)
                model = load_model().to('cuda')
                # TODO 1: compress the model, using this target's ratios
                compress_(model, all_ratios[target], batches)
                # TODO 2: evaluate it on test, save the result as r
                r = evaluate(model, test)
                results[model_name][target][order_name] = {
                    'sparsity': measure_sparsity(model), 'recalls': r}
                print(model_name, target, order_name, r, 'overlap', round(overlap, 3))

            # save after every target, so a crash doesn't lose everything
            with open('results/exp1b_orders_test.json', 'w') as f:
                json.dump(results, f, indent=2)