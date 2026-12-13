import json

from compression.models import load_mobilenetv2_baseline
from compression.prune import prune_model_, measure_sparsity
from compression.quantize import (load_calibration_batches, calibrate,
                                  quantize_model_, round_activations_)
from compression.evaluate import evaluate, load_pitts30k_test


def prune_then_quantize_(model, layer_ratios, batches):
    'P→Q: prune first, then calibrate and quantize the pruned model'
    prune_model_(model, layer_ratios)
    biggest = calibrate(model, batches)
    quantize_model_(model)
    round_activations_(model, biggest)

if __name__ == '__main__':
    with open('results/ratios_mobilenetv2_finegrained.json') as f:
        all_ratios = json.load(f)
    batches = [b.to('cuda') for b in load_calibration_batches()]

    model = load_mobilenetv2_baseline().to('cuda')
    prune_then_quantize_(model, all_ratios['0.3'], batches)
    print('sparsity:', measure_sparsity(model)) # measure sparsity counts the zeros in the model, INT8 come after prunning and it can make a few more zeros.
    print(evaluate(model, load_pitts30k_test()))