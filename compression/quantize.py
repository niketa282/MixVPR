import torch
import numpy as np
from dataloaders.GSVCitiesDataloader import TRAIN_CITIES
from dataloaders.GSVCitiesDataset import GSVCitiesDataset
from compression.models import load_mobilenetv2_baseline, load_resnet50_baseline
from compression.sensitivity import scannable_convs
from compression.evaluate import evaluate, load_pitts30k_test, load_pitts30k_val, get_transform

def quantize_weights(w):
    'round weights to INT8 and back, so we can see the effect of the rounding'
    # TODO 1: scale = biggest weight (ignoring the minus sign) / 127
    scale = (w.abs().amax(dim=(1, 2, 3), keepdim=True)) / 127
    scale = scale.clamp(min=1e-12)    # a fully pruned channel would give a scale of 0
    # TODO 2: divide w by the scale and round it, save it as q
    q = torch.round(w / scale)
    # TODO 3: multiply q by the scale to get the final values, save it as w_new
    w_new = q * scale 
    return q, w_new

def quantize_activations(x, scale):
    q = torch.round(x / scale)
    q = torch.clamp(q, -127, 127)
    return q * scale

# Round the weights
@torch.no_grad()
def quantize_model_(model):
    'round every layer\'s weights to INT8 and back, in place'
    for name, conv in scannable_convs(model):
        # TODO 1: get q and w_new for this layer's weights
        q, w_new = quantize_weights(conv.weight)
        # TODO 2: put the new weights into the layer
        conv.weight.copy_(w_new)

def load_calibration_batches(n=500, batch_size=50, seed=0):
    '500 training images from 23 cities, one per place, in batches of 50'
    np.random.seed(seed)      # same images every time
    ds = GSVCitiesDataset(cities=TRAIN_CITIES,
                          img_per_place=1, transform=get_transform())
    step = len(ds) // n       # spread the 500 evenly across all the places
    images = torch.stack([ds[i * step][0][0] for i in range(n)])
    return images.split(batch_size)

# Find each layer's biggest number
@torch.no_grad()
def calibrate(model, batches):
    'run images through the model and note the biggest value going into each layer'
    biggest = {}

    def make_guard(name):
        def guard(module, inputs):
            new = inputs[0].abs().max().item()    # biggest value in this batch
            old = biggest.get(name, 0)            # biggest so far (0 if none yet)
            biggest[name] = max(new, old) 
        return guard
     # put a guard on every layer
    hooks = [conv.register_forward_pre_hook(make_guard(name))
             for name, conv in scannable_convs(model)]
    model.eval()
    for images in batches:
        model(images)
    for h in hooks:      # send the guards home
        h.remove()
    return biggest

# rounds the activations, using the numbers from calibrate
def round_activations_(model, biggest):
    'from now on, round everything going into each layer to INT8'
    def make_rounder(scale):
        def rounder(module, inputs):
            return quantize_activations(inputs[0], scale)
        return rounder

    for name, conv in scannable_convs(model):
        # TODO: work out this layer's scale from biggest
        scale = biggest[name] / 127
        conv.register_forward_pre_hook(make_rounder(scale))

if __name__ == '__main__':
    batches = [b.to('cuda') for b in load_calibration_batches()]
    test = load_pitts30k_test()
    for load_model, baseline in [(load_mobilenetv2_baseline, 88.57),
                                 (load_resnet50_baseline, 91.64)]:
        model = load_model().to('cuda')
        # TODO 1: calibrate the model on batches, save the result as biggest
        biggest = calibrate(model, batches)
        # TODO 2: round the weights
        quantize_model_(model)
        # TODO 3: round the activations
        round_activations_(model, biggest)
        r = evaluate(model, test)
        print(load_model.__name__, r, 'drop in R@1:', round(baseline - r[1], 2))