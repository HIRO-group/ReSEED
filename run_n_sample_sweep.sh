#!/bin/bash

# Check if the dataset and seed argument is provided
if [ -z "$1" ] || [ -z "$2" ]; then
    echo "Usage: $0 <dataset> <seed>"
    echo "Available datasets: house, cubes, abcds"
    exit 1
fi

# Assign the dataset argument to a variable
dataset=$1
seed=$2

# Define the array of sample sizes
#sample_sizes=(1024 4096 16384 65536 262144) # 131072)
sample_sizes=(1024 4096 16384 65536) # 131072)

# Iterate over each sample size
for n_samples in "${sample_sizes[@]}"
do
    echo "Evaluating on ${dataset} with ${n_samples} samples"
    # Normal setting model name
    sbatch slurm_job.sh --dataset $dataset --n-samples $n_samples --seed $seed --freeze-position-ids

    # cont flag setting model name
    sbatch slurm_job.sh --dataset $dataset --n-samples $n_samples --seed $seed --freeze-position-ids --rce --cont --mse --cls-method refeed 
done

echo "Evaluation jobs for dataset '$dataset' submitted."
