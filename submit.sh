#!/bin/bash
#
#SBATCH --job-name=inr
#SBATCH --output=logs/inr_%j.log
#SBATCH --error=logs/inr_%j.log
#
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=10
#SBATCH --gres=gpu:1
#SBATCH --qos=qos_gpu-dev
#SBATCH --time=00:20:00
#SBATCH --account=lzs@v100
#SBATCH --partition=gpu_p13

module load pytorch-gpu
srun python compress_3d.py