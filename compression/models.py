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


# Best epoch on Pitts30k-val (R@1 90.88), chosen by the training run.
MOBILENETV2_CKPT = ('LOGS/mobilenet_v2/lightning_logs/version_2548156/checkpoints/'
                    'mobilenet_v2_epoch(40)_step(21361)_R1[0.9088]_R5[0.9727].ckpt')


def load_mobilenetv2_baseline(ckpt=MOBILENETV2_CKPT):
    """Our MobileNetV2 + MixVPR (4096-d), trained on GSV-Cities, in eval mode, on the CPU."""
    # TODO 1: build the model with the SAME settings used for training.
    #   hint: copy them from the VPRModel(...) call in main.py: backbone_arch,
    #         layers_to_freeze and the MixVPR agg_config (in_channels is 96, not 1024).
    #         No layers_to_crop here: mobilenet.py already cuts the network itself.
    model = VPRModel(
            backbone_arch='mobilenet_v2',
            pretrained=True,
            layers_to_freeze=4,
            agg_arch='MixVPR',
            agg_config={'in_channels': 96, 'in_h': 20, 'in_w': 20,
                        'out_channels': 1024, 'mix_depth': 4,
                        'mlp_ratio': 1, 'out_rows': 4},
        )

    # TODO 2: load the weights. This file is DIFFERENT from the ResNet50 one:
    #   - the authors' ResNet50 file holds only the weights
    #   - a Lightning checkpoint is a dict: {'epoch', 'global_step', 'state_dict', 'loops', ...}
    #     and the weights live under the 'state_dict' key.
    #   Also: weights_only=True refuses this file (it stores training settings too).
    #   That is safe to switch off here because WE made this file.
    #   hint: ckpt_dict = torch.load(ckpt, map_location='cpu', weights_only=False)
    #         then load_state_dict on the right key
    ckpt_dict = torch.load(ckpt, map_location='cpu', weights_only=False)
    model.load_state_dict(ckpt_dict['state_dict'])
    return model.eval()
