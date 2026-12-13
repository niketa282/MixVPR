import torch

from compression.models import load_mobilenetv2_baseline, load_resnet50_baseline
from compression.sensitivity import scannable_convs
from compression.evaluate import evaluate, load_pitts30k_test

def quantize_weights(w):
    'round weights to INT8 and back, so we can see the effect of the rounding'
    # TODO 1: scale = biggest weight (ignoring the minus sign) / 127
    scale = (w.abs().amax(dim=(1, 2, 3), keepdim=True)) / 127
    # TODO 2: divide w by the scale and round it, save it as q
    q = torch.round(w / scale)
    # TODO 3: multiply q by the scale to get the final values, save it as w_new
    w_new = q * scale 
    return q, w_new

def quantize_activations(x, scale):
    q = torch.round(x / scale)
    q = torch.clamp(q, -127, 127)
    return q * scale

@torch.no_grad()
def quantize_model_(model):
    'round every layer\'s weights to INT8 and back, in place'
    for name, conv in scannable_convs(model):
        # TODO 1: get q and w_new for this layer's weights
        q, w_new = quantize_weights(conv.weight)
        # TODO 2: put the new weights into the layer
        conv.weight.copy_(w_new)


if __name__ == '__main__':
    model = load_resnet50_baseline().to('cuda')
    quantize_model_(model)
    r = evaluate(model, load_pitts30k_test())
    print('R@1:', r[1], ' R@5:', r[5])
    print('drop in R@1:', round(91.64 - r[1], 2))
    
    x = torch.tensor([0.50, 1.01, 2.54, 3.00])
    print(quantize_activations(x, 0.02))