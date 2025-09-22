#!/bin/bash

# Check if the dataset argument is provided
if [ -z "$1" ]; then
    echo "Usage: $0 <dataset>"
    echo "Available datasets: house, cubes, abcds"
    exit 1
fi

# Assign the dataset argument to a variable
dataset=$1

# Check if the n_samples argument is provided
if [ -z "$2" ]; then
    echo "Usage: $0 <dataset> <n_samples>"
    exit 1
fi

# Assign the n_samples argument to a variable 
n_samples=$2

sbatch blanca.sh --dataset $dataset --n-samples $n_samples --model none --cont --refeed-cls --traj-type ae --traj-loss ld
sbatch blanca.sh --dataset $dataset --n-samples $n_samples --model none --cont --refeed-cls --traj-type ae --traj-loss ae
sbatch blanca.sh --dataset $dataset --n-samples $n_samples --model none --cont --refeed-cls --traj-type ae --traj-loss aeld 
sbatch blanca.sh --dataset $dataset --n-samples $n_samples --model none --cont --refeed-cls --traj-type ae --traj-loss aeld

sbatch blanca.sh --dataset $dataset --n-samples $n_samples --model none --cont --refeed-cls --traj-type states_actions --traj-loss all_states
sbatch blanca.sh --dataset $dataset --n-samples $n_samples --model none --cont --refeed-cls --traj-type states_actions --traj-loss all_actions
sbatch blanca.sh --dataset $dataset --n-samples $n_samples --model none --cont --refeed-cls --traj-type states_actions --traj-loss iid

