#!/bin/bash
#SBATCH --job-name=sens_r50
#SBATCH --partition=a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out

# Run sensitivity scan on the 42 layers of ResNet-50
# Submit from the MixVPR folder:  sbatch sensitivity_resnet50.slurm

source ~/.bashrc
conda activate mixvprTesting
cd /iridisfs/home/ng3n18/pruningQuantization/MixVPR

nvidia-smi
srun python -u -m compression.sensitivity
