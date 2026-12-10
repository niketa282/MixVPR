"""Recall@K on Pitts30k-test for any model.

Every experiment calls this: the sensitivity scan, P->Q, Q->P. So it must
work for any model you hand it (FP32, pruned, quantized) and must not change
that model.

Usage:
    ds = load_pitts30k_test()            # load once, reuse for many models
    r = evaluate(model, ds)              # -> {1: 91.64, 5: 95.55, 10: 96.35}

Check it reproduces the baseline:
    python -m compression.evaluate
"""
import torch
import torchvision.transforms as T
from torch.utils.data import DataLoader

from dataloaders import PittsburgDataset
import utils

IMAGE_SIZE = (320, 320)
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def get_transform(image_size=IMAGE_SIZE):
    return T.Compose([
        T.Resize(image_size, interpolation=T.InterpolationMode.BILINEAR),
        T.ToTensor(),
        T.Normalize(mean=MEAN, std=STD),
    ])


def load_pitts30k_test(image_size=IMAGE_SIZE):
    """Load the dataset once; pass it to evaluate() as many times as you like."""
    return PittsburgDataset.get_whole_test_set(input_transform=get_transform(image_size))

def load_pitts30k_val(image_size=IMAGE_SIZE):
    """Load the val dataset once; pass it to evaluate() as many times as you like."""
    return PittsburgDataset.get_whole_val_set(input_transform=get_transform(image_size))

@torch.no_grad()
def compute_descriptors(model, loader):
    """Run every image through the model; return one (N, D) tensor on the CPU."""
    # TODO 1: the model could be on the GPU or the CPU, and we must not move it
    #         (that would change the caller's model). Find out where it lives.
    #   hint: next(model.parameters()).device
    device = next(model.parameters()).device

    # TODO 2: switch the model to testing mode. Why does this matter for a
    #         model you are about to calibrate or fine-tune later?
    model.eval()
    all_desc = []
    for images, _ in loader:
        all_desc.append(model(images.to(device)).cpu())
    return torch.cat(all_desc)


def evaluate(model, ds, k_values=(1, 5, 10), batch_size=64, num_workers=4,
             print_results=False, name='pitts30k_test'):
    """Recall@K on Pitts30k-test, as percentages: {1: 91.64, 5: 95.55, 10: 96.35}."""
    loader = DataLoader(ds, batch_size=batch_size, num_workers=num_workers, shuffle=False)
    all_desc = compute_descriptors(model, loader)

    # TODO 3: split into database and queries (same as in eval_baseline.py)
    num_db = ds.dbStruct.numDb
    db_desc = all_desc[:num_db]
    q_desc  = all_desc[num_db:]

    recalls = utils.get_validation_recalls(r_list=db_desc, q_list=q_desc,
                                           k_values=list(k_values),
                                           gt=ds.getPositives(),
                                           print_results=print_results,
                                           dataset_name=name)

    # TODO 4: get_validation_recalls returns fractions, e.g. {1: 0.9164, ...}.
    #         Return the same dict but as percentages rounded to 2 decimals,
    #         e.g. {1: 91.64, ...}, so results tables can use them directly.
    #   hint: a dict comprehension: {k: ... for k, v in recalls.items()}
    return {k: round(float(v) * 100, 2) for k, v in recalls.items()}


if __name__ == '__main__':
    from compression.models import load_resnet50_baseline, load_mobilenetv2_baseline
    
    ds = load_pitts30k_test()
    model = load_resnet50_baseline().to('cuda')
    r = evaluate(model, ds, print_results=True,
                 name='pitts30k_test (ResNet50 baseline)')
    print(r)
    assert abs(r[1] - 91.64) < 0.01 and abs(r[5] - 95.55) < 0.01, \
        'does not match the baseline (91.64 / 95.55)'
    print('OK: matches the ResNet50 baseline')
    
    model = load_mobilenetv2_baseline().to('cuda')
    r = evaluate(model, ds, print_results=True,
                 name='pitts30k_test (MobileNetV2 baseline)')
    print(r)
    assert abs(r[1] - 88.57) < 0.01 and abs(r[5] - 94.47) < 0.01, \
        'does not match the baseline (88.57 / 94.47)'
    print('OK: matches the MobileNetV2 baseline')

