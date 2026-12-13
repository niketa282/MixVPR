import json
import torch
from compression.models import load_mobilenetv2_baseline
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

if __name__ == '__main__':
    '''
    with open('results/ratios_mobilenetv2_finegrained.json') as f:
        all_ratios = json.load(f)
    batches = [b.to('cuda') for b in load_calibration_batches()]

    model = load_mobilenetv2_baseline().to('cuda')
    prune_then_quantize_(model, all_ratios['0.3'], batches)
    print('sparsity:', measure_sparsity(model)) # measure sparsity counts the zeros in the model, INT8 come after prunning and it can make a few more zeros.
    print(evaluate(model, load_pitts30k_test()))
    '''
    conv = torch.nn.Conv2d(2, 2, 1, bias=False)
    conv.weight.data = torch.tensor([[1.27, 0.10], [0.05, 0.02]]).view(2, 2, 1, 1)
    prune_by_int8_(conv, 0.5)
    print(conv.weight.flatten())