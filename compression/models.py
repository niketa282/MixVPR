"""Build the baseline models used in the compression experiments."""
import torch

from main import VPRModel

RESNET50_CKPT = 'LOGS/resnet50_MixVPR_4096_channels(1024)_rows(4).ckpt'


def load_resnet50_baseline(ckpt=RESNET50_CKPT):
    """The authors' released ResNet50 + MixVPR (4096-d), in eval mode, on the CPU."""
    model = VPRModel(
        backbone_arch='resnet50',
        layers_to_crop=[4],
        agg_arch='MixVPR',
        agg_config={'in_channels': 1024, 'in_h': 20, 'in_w': 20,
                    'out_channels': 1024, 'mix_depth': 4,
                    'mlp_ratio': 1, 'out_rows': 4},
    )
    model.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True))
    return model.eval()
