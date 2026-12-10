#!/bin/bash
#SBATCH --job-name=sens_r50
#SBATCH --partition=a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=09:00:00
#SBATCH --output=logs/%x_%j.out

# Fine-grained sensitivity scan on the 42 conv layers of ResNet50, ratios 10-90%, on Pitts30k-val
# Submit from the MixVPR folder:  sbatch sensitivity_resnet50.slurm

source ~/.bashrc
conda activate mixvprTesting
cd /iridisfs/home/ng3n18/pruningQuantization/MixVPR

nvidia-smi
srun python -u -m compression.sensitivity --model resnet50
