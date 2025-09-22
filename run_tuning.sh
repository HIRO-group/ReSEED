#!/bin/bash

# Check if the dataset argument is provided
if [ -z "$1" ]; then
    echo "Usage: $0 <dataset>"
    echo "Available datasets: house, cubes, abcds"
    exit 1
fi

# Assign the dataset argument to a variable
dataset=$1

# Define the arrays of hyperparameters
learning_rates=(1e-4 3e-5 1e-5)
batch_sizes=(32 64 128)

# Number of samples (constant)
n_samples=1024


# Iterate over each combination of learning rate and batch size
for lr in "${learning_rates[@]}"
do
    for batch_size in "${batch_sizes[@]}"
    do
        # Submit the job
        sbatch slurm_job.sh --lr $lr --batch-size $batch_size --dataset $dataset --n-samples $n_samples --tuning --cont
    done
done

echo "Grid search jobs for dataset '$dataset' submitted."
