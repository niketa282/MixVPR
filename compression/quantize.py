import torch

from compression.models import load_mobilenetv2_baseline
from compression.sensitivity import scannable_convs

def quantize_weights(w):
    'round weights to INT8 and back, so we can see the effect of the rounding'
    # TODO 1: scale = biggest weight (ignoring the minus sign) / 127
    scale = (w.abs().amax(dim=(1, 2, 3), keepdim=True)) / 127
    # TODO 2: divide w by the scale and round it, save it as q
    q = torch.round(w / scale)
    # TODO 3: multiply q by the scale to get the final values, save it as w_new
    w_new = q * scale 
    return q, w_new


if __name__ == '__main__':
    model = load_mobilenetv2_baseline()
    name, conv = scannable_convs(model)[0]
    w = conv.weight.detach()
    q, w_new = quantize_weights(w)

    print(name, w.shape)
    print('fraction that became zero:', (q == 0).float().mean())
    print('biggest weight in channel 0:', w[0].abs().max())
    print('biggest weight in each channel:', w.abs().amax(dim=(1, 2, 3)))