import torch

def quantize_weights(w):
    'round weights to INT8 and back, so we can see the effect of the rounding'
    # TODO 1: scale = biggest weight (ignoring the minus sign) / 127
    scale =(w.abs().max()) / 127
    # TODO 2: divide w by the scale and round it, save it as q
    q = torch.round(w / scale)
    # TODO 3: multiply q by the scale to get the final values, save it as w_new
    w_new = q * scale 
    return q, w_new


if __name__ == '__main__':
    w = torch.tensor([1.27, -0.64, 0.253, 0.004, 0.338, -0.017])
    q, w_new = quantize_weights(w)
    print('INT8 numbers:', q)
    print('final values:', w_new)
    print('biggest error:', (w - w_new).abs().max())