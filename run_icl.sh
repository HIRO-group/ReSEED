#!/bin/bash
#SBATCH --time=0-08:00:00
#SBATCH --gres=gpu
#SBATCH --ntasks=4
#SBATCH --mem=16G


# Activate conda environment
source /curc/sw/anaconda3/latest
conda activate rs
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:<todo_path>
export HF_HOME=<todo_path>

python -m contrastive_concepts.icl_prompting --base-dir <todo_path> "$@"
