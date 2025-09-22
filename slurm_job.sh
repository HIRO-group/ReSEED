#!/bin/bash
#SBATCH --partition=aa100
#SBATCH --qos=normal
#SBATCH --time=23:59:00
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=5
#SBATCH --mem=24G

# Activate conda environment
source /curc/sw/anaconda3/latest
conda activate rs

# Set environment variables if desired
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:<todo_path>
export HF_HOME=<todo_path>

python -m reseed.main --base-dir <todo_path> "$@"


# 
