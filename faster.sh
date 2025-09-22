#!/bin/bash
#SBATCH --job-name=CC 
#SBATCH --partition=gpu
#SBATCH --time=23:59:00
#SBATCH --ntasks=4
#SBATCH --mem=16G
#SBATCH --output=zfaster.%j.out
#SBATCH --gres=gpu:a100:1

module load Anaconda3
module load GCC/12.3.0 OpenMPI/4.1.5 PyTorch/2.1.2-CUDA-12.1.1

source activate cc

export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/scratch/user/u.sa256317/.conda/envs/cc/lib/
export HF_HOME=/scratch/user/u.sa256317/cc

python -m contrastive_concepts.main --base-dir /scratch/user/u.sa256317/cc/ "$@"


# 
