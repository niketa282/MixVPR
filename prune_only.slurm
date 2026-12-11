#!/bin/bash
#SBATCH --job-name=prune_only
#SBATCH --partition=a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out

# Pruning script for MobileNetV2 and ResNet50 for different ratios
# Submit from the MixVPR folder: sbatch prune_only.slurm

source ~/.bashrc
conda activate mixvprTesting
cd /iridisfs/home/ng3n18/pruningQuantization/MixVPR

nvidia-smi
srun python -u -m compression.prune
