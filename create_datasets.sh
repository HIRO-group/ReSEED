#!/bin/bash
#SBATCH --qos=blanca-kann
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --mem=16G
#SBATCH --output=zblanca.%j.out
source /curc/sw/anaconda3/latest
conda activate cc
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/projects/star7023/software/anaconda/envs/cc/lib
export HF_HOME=/projects/star7023/cc
#export TOKENIZERS_PARALLELISM=true
python -m text_traj_datasets.create_datasets --base-dir /scratch/slurm_job/star7023/cc "$@"
