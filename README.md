# Data augmentation for appearance-robust VPR (MixVPR fork)

This branch (`augmentation-experiments`) extends [MixVPR](https://github.com/amaralibey/MixVPR) to study how training-time data augmentation affects visual place recognition under appearance change (night, season, weather, long time gaps), and what it costs to train with.

The model and training recipe are MixVPR's. What this branch adds:

- a choice of augmentation policy at training time (`--geo_aug`), from single transforms up to RandAugment, TrivialAugment, AugMix and new variants of them;
- training and testing on RGB or grayscale input (`--input`);
- a ResNet-18 backbone option (`--backbone`);
- an evaluation script for 15 test sets, plus Tokyo 24/7 split by time of day;
- fixed seeds, one log folder per run, and Slurm scripts for the Iridis cluster;
- a script that times the CPU cost of each policy.

## Setup

| | |
|---|---|
| Model | ImageNet-pretrained ResNet-50 (cropped after layer3; stem, layer1 and layer2 frozen) + MixVPR, 4096-d descriptor |
| Training data | GSV-Cities, 320 × 320 images |
| Training | 50 epochs, validated on Pitts30k-val; the best checkpoint is used for testing |
| Seeds | 190223, 1, 2 |
| Input | RGB, or grayscale (converted after augmentation and copied to 3 channels) |

## Augmentation policies

All policies are defined in `GEO_AUGS` in [dataloaders/GSVCitiesDataloader.py](dataloaders/GSVCitiesDataloader.py) and applied after resizing. Choose one with `--geo_aug <name>`.

**Baseline**

| Name | Description |
|---|---|
| `none` | no augmentation |

**Single transforms and strength sweeps**

| Name | Description |
|---|---|
| `crop`, `perspective`, `rotate`, `translate`, `shear` | one geometric transform |
| `brightness`, `contrast`, `autocontrast`, `blur` | one photometric transform |
| `perspective_*`, `contrast_*`, `shear_*`, `brightness_*` | the same transform at other strengths |

**Random combinations of the single transforms**

| Name | Description |
|---|---|
| `geo_k1` … `geo_k3` | k of the 5 geometric transforms per image, random order |
| `phot_k1` … `phot_k3` | k of the 4 photometric transforms per image, random order |
| `all_k3` | 3 of all 9 transforms per image |

**Existing policies (torchvision)**

| Name | Description |
|---|---|
| `randaugment` | RandAugment, 3 ops, magnitude 9 (MixVPR's default) |
| `randaugment_1op` | RandAugment, 1 op, magnitude 9 |
| `trivialaugment` | TrivialAugmentWide: 1 op, random magnitude, wider ranges |
| `augmix` | AugMix (augmentation only, no consistency loss) |

**Variants of RandAugment (this branch)**

All of these use RandAugment's 14 operations and ranges. "Random strength" means a magnitude drawn uniformly from 0–18 (mean 9, the RandAugment default) for each image.

| Name | Class | Description |
|---|---|---|
| `trivialaugment_bounded` | `TrivialAugmentBounded` | 1 op, random strength |
| `randaugment_random_strength` | `TrivialAugmentBounded(num_ops=3)` | 3 ops, random strength |
| `randaugment_no_colour` | `RandAugmentDropOps` | 3 ops, magnitude 9, without Color, Equalize, Solarize and Posterize |
| `randaugment_no_tone` | `RandAugmentDropOps` | 3 ops, magnitude 9, without Equalize, Solarize and Posterize |
| `trivialaugment_weighted` | `TrivialAugmentWeighted` | 1 op, random strength; a colour/tone op (Color, Equalize, Solarize, Posterize) is picked with probability 0.64 |
| `colour_plus_one` | `ColourPlusOneAugment` | 2 ops: 1 colour/tone op + 1 of the other 10, random order, each with its own random strength |

The 0.64 in `trivialaugment_weighted` is the chance that RandAugment's 3 ops include at least one of the 4 colour/tone ops: 1 − (10/14)³ ≈ 0.64.

## Usage

Train one model:

```bash
python main.py --geo_aug randaugment --seed 190223 --input rgb --backbone resnet50
```

Checkpoints are written to `LOGS/<input>_<geo_aug>_s<seed>/` (ResNet-50) or `LOGS/<backbone>_<input>_<geo_aug>_s<seed>/` (other backbones).

Evaluate the best checkpoint on the test sets:

```bash
python eval.py --conditions randaugment --seed 190223 --input rgb
python eval.py --conditions randaugment --seed 190223 --input rgb \
    --datasets tokyo247_day tokyo247_sunset tokyo247_night \
    --out results/seed190223/test_results_tokyo_split.csv
```

Test sets: Pitts30k-test, Pitts250k-test, MSLS-val, SF-XL small, Tokyo 24/7 (and its day, sunset and night queries), AmsterTime, St Lucia, Eynsham, Nordland, and SVOX (all queries, plus overcast, rain, snow, sun and night). They are read in the [VPR-datasets-downloader](https://github.com/gmberton/VPR-datasets-downloader) format; dataset paths are set at the top of [eval.py](eval.py). R@1/5/10 are appended to `results/seed<seed>/test_results[_gray].csv`.

On Slurm, training and its evaluations can be chained:

```bash
t=$(sbatch --parsable train.slurm <geo_aug> <seed> <rgb|gray>)
sbatch --dependency=afterok:$t eval.slurm --conditions <geo_aug> --seed <seed> --input <rgb|gray>
```

Augmentation cost per image (CPU, one thread, same image for every policy):

```bash
python results/time_augmentations.py
```

The `none` row is the cost of ToTensor + Normalize alone; subtract it to get the cost of the augmentation.

## Original MixVPR

This work builds on:

> Amar Ali-bey, Brahim Chaib-draa, Philippe Giguère. **MixVPR: Feature Mixing for Visual Place Recognition.** WACV 2023. [[Paper](https://openaccess.thecvf.com/content/WACV2023/html/Ali-bey_MixVPR_Feature_Mixing_for_Visual_Place_Recognition_WACV_2023_paper.html)] [[arXiv](https://arxiv.org/abs/2303.02190)] [[Code](https://github.com/amaralibey/MixVPR)]

Pretrained MixVPR weights are available from the original repository.

```bibtex
@inproceedings{ali2023mixvpr,
  title={{MixVPR}: Feature Mixing for Visual Place Recognition},
  author={Ali-bey, Amar and Chaib-draa, Brahim and Gigu{\`e}re, Philippe},
  booktitle={Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision},
  pages={2998--3007},
  year={2023}
}
```

The augmentation policies come from:

- RandAugment: Cubuk et al., *RandAugment: Practical automated data augmentation with a reduced search space*, CVPR Workshops 2020.
- TrivialAugment: Müller and Hutter, *TrivialAugment: Tuning-free yet state-of-the-art data augmentation*, ICCV 2021.
- AugMix: Hendrycks et al., *AugMix: A simple data processing technique to improve robustness and uncertainty*, ICLR 2020.
