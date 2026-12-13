#!/bin/bash
#SBATCH --job-name=orders_1b
#SBATCH --partition=a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out

# running both the orders for mobile and resnet on all sparsities from 0.1 to 0.7 and checking recall
# Submit from the MixVPR folder: sbatch orders_1b.slurm

source ~/.bashrc
conda activate mixvprTesting
cd /iridisfs/home/ng3n18/pruningQuantization/MixVPR

nvidia-smi
srun python -u -m compression.order
