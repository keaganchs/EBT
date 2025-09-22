#!/bin/bash

# Training script for EBT actor on MT10 task
# This script runs the EBT-based actor training on the MT10 benchmark

set -e

# Navigate to the EBT directory
cd /home/keagan/projects/thesis/EBT/job_scripts/rl

eval "$(~/miniconda3/bin/conda shell.bash hook)"
conda activate ebtmalg

# Set Python path to include necessary modules
# export PYTHONPATH="/home/keagan/projects/thesis/metaworld-algorithms:/home/keagan/projects/thesis/EBT/job_scripts/rl:$PYTHONPATH"

# Default parameters
SEED=${SEED:-1}
MCMC_STEPS=${MCMC_STEPS:-3}
MCMC_STEP_SIZE=${MCMC_STEP_SIZE:-0.01}
EMBEDDING_DIM=${EMBEDDING_DIM:-256}
VOCAB_SIZE=${VOCAB_SIZE:-512}
NUM_TRANSFORMER_LAYERS=${NUM_TRANSFORMER_LAYERS:-4}
NUM_ATTENTION_HEADS=${NUM_ATTENTION_HEADS:-8}
TOTAL_STEPS=${TOTAL_STEPS:-2000000}
BATCH_SIZE=${BATCH_SIZE:-256}
BUFFER_SIZE=${BUFFER_SIZE:-1000000}

# WandB parameters (optional)
TRACK=${TRACK:-false}
WANDB_PROJECT=${WANDB_PROJECT:-"ebt-mt10"}
WANDB_ENTITY=${WANDB_ENTITY:-""}

echo "Starting EBT Actor Training on MT10"
echo "=================================="
echo "Seed: $SEED"
echo "MCMC Steps: $MCMC_STEPS"
echo "MCMC Step Size: $MCMC_STEP_SIZE"
echo "Embedding Dim: $EMBEDDING_DIM"
echo "Vocab Size: $VOCAB_SIZE"
echo "Transformer Layers: $NUM_TRANSFORMER_LAYERS"
echo "Attention Heads: $NUM_ATTENTION_HEADS"
echo "Total Steps: $TOTAL_STEPS"
echo "Batch Size: $BATCH_SIZE"
echo "Buffer Size: $BUFFER_SIZE"
echo "Track with WandB: $TRACK"
echo "=================================="

# Build the command
CMD="python train_mt10.py"
CMD="$CMD --seed $SEED"
CMD="$CMD --mcmc-steps $MCMC_STEPS"
CMD="$CMD --mcmc-step-size $MCMC_STEP_SIZE"
CMD="$CMD --embedding-dim $EMBEDDING_DIM"
CMD="$CMD --vocab-size $VOCAB_SIZE"
CMD="$CMD --num-transformer-layers $NUM_TRANSFORMER_LAYERS"
CMD="$CMD --num-attention-heads $NUM_ATTENTION_HEADS"
CMD="$CMD --total-steps $TOTAL_STEPS"
CMD="$CMD --batch-size $BATCH_SIZE"
CMD="$CMD --buffer-size $BUFFER_SIZE"

if [ "$TRACK" = "true" ]; then
    CMD="$CMD --track"
    if [ ! -z "$WANDB_PROJECT" ]; then
        CMD="$CMD --wandb-project $WANDB_PROJECT"
    fi
    if [ ! -z "$WANDB_ENTITY" ]; then
        CMD="$CMD --wandb-entity $WANDB_ENTITY"
    fi
fi

echo "Running command: $CMD"
echo "=================================="

# Execute the training
eval $CMD
