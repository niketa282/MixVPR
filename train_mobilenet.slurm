#!/bin/bash
#SBATCH --job-name=mixvpr_mnv2
#SBATCH --partition=a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=2-12:00:00
#SBATCH --output=logs/%x_%j.out

# Train the MobileNetV2 + MixVPR baseline on GSV-Cities.
# Submit from the MixVPR folder:  sbatch train_mobilenet.slurm

source ~/.bashrc
conda activate mixvprTesting
cd /iridisfs/home/ng3n18/pruningQuantization/MixVPR

nvidia-smi
srun python main.py
