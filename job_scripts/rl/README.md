# EBT Actor Training on MT10

This directory contains the implementation for training Energy Based Transformers (EBTs) as actors in multi-task reinforcement learning, specifically benchmarked on the MT10 task from MetaWorld.

## Overview

The implementation integrates EBT models with the metaworld-algorithms framework to create an EBT-based actor that learns to perform multiple manipulation tasks simultaneously. The key innovation is using iterative energy minimization (via gradient descent) to generate action distributions rather than direct neural network outputs.

## Files

- `train_mt10.py`: Main training script that implements the EBT actor
- `ebt_networks.py`: Core EBT network implementations
- `run_ebt_mt10.sh`: Shell script to run training with configurable parameters
- `README.md`: This documentation file

## How EBT Works for RL

1. **Initial Prediction**: Random action predictions are generated
2. **Energy Computation**: The EBT transformer computes energy for observation-action pairs
3. **MCMC Optimization**: Gradient descent iteratively refines predictions to minimize energy
4. **Action Distribution**: Final low-energy predictions are converted to continuous action distributions

## Key Components

### EBTPolicy
The core EBT implementation that:
- Encodes observations into embedding space
- Runs MCMC optimization to find low-energy action predictions
- Converts discrete action tokens to continuous action distributions

### EBTMTSACConfig
Configuration class that extends MTSACConfig with EBT-specific parameters:
- `mcmc_num_steps`: Number of MCMC optimization steps (default: 3)
- `mcmc_step_size`: Learning rate for MCMC updates (default: 0.01)
- `embedding_dim`: Transformer embedding dimension (default: 256)
- `vocab_size`: Size of discrete action vocabulary (default: 512)

## Usage

### Basic Usage

```bash
# Run with default parameters
./run_ebt_mt10.sh

# Run with custom MCMC parameters
MCMC_STEPS=5 MCMC_STEP_SIZE=0.005 ./run_ebt_mt10.sh

# Run with WandB tracking
TRACK=true WANDB_PROJECT="my-ebt-project" ./run_ebt_mt10.sh
```

### Direct Python Usage

```bash
cd /home/keagan/projects/thesis/EBT/job_scripts/rl
export PYTHONPATH="/home/keagan/projects/thesis/metaworld-algorithms:/home/keagan/projects/thesis/EBT/job_scripts/rl:$PYTHONPATH"

python train_mt10.py \
    --seed 1 \
    --mcmc-steps 3 \
    --mcmc-step-size 0.01 \
    --embedding-dim 256 \
    --vocab-size 512 \
    --total-steps 2000000 \
    --batch-size 256
```

## Configuration Parameters

### EBT-Specific Parameters
- `--mcmc-steps`: Number of MCMC optimization steps
- `--mcmc-step-size`: Step size for gradient descent in MCMC
- `--embedding-dim`: Transformer embedding dimension
- `--vocab-size`: Size of discrete action vocabulary
- `--num-transformer-layers`: Number of transformer layers
- `--num-attention-heads`: Number of attention heads

### Training Parameters
- `--total-steps`: Total number of training steps
- `--batch-size`: Batch size for training
- `--buffer-size`: Replay buffer size
- `--seed`: Random seed for reproducibility

### Environment Parameters
- `--terminate-on-success`: Whether to terminate episodes on task success

### Tracking Parameters
- `--track`: Enable WandB tracking
- `--wandb-project`: WandB project name
- `--wandb-entity`: WandB entity name

## Environment Variables

The shell script supports the following environment variables:

```bash
SEED=1                          # Random seed
MCMC_STEPS=3                    # Number of MCMC steps
MCMC_STEP_SIZE=0.01            # MCMC step size
EMBEDDING_DIM=256              # Embedding dimension
VOCAB_SIZE=512                 # Vocabulary size
NUM_TRANSFORMER_LAYERS=4       # Number of transformer layers
NUM_ATTENTION_HEADS=8          # Number of attention heads
TOTAL_STEPS=2000000           # Total training steps
BATCH_SIZE=256                # Batch size
BUFFER_SIZE=1000000           # Buffer size
TRACK=false                   # WandB tracking
WANDB_PROJECT="ebt-mt10"      # WandB project
WANDB_ENTITY=""               # WandB entity
```

## Expected Results

The EBT actor should learn to:
1. Perform all 10 MT10 manipulation tasks
2. Transfer knowledge between related tasks
3. Achieve competitive performance with standard SAC baselines
4. Demonstrate improved sample efficiency due to the energy-based optimization

## Implementation Details

### Architecture
- Transformer-based energy function with multi-head attention
- Discrete action vocabulary that gets converted to continuous actions
- Pre-layer normalization for training stability
- Residual connections throughout the transformer

### Training Process
1. Sample observations from the environment
2. Run MCMC to optimize action predictions
3. Convert discrete predictions to continuous action distributions
4. Train critic networks on state-action values
5. Update actor parameters via policy gradient
6. Update temperature parameters for exploration

### Key Design Decisions
- **Discrete Vocabulary**: Actions are discretized for the EBT energy computation but converted back to continuous for environment interaction
- **MCMC Steps**: Typically 3-5 steps provide good balance between performance and computational cost
- **Energy Function**: Transformer predicts scalar energy values that guide the optimization
- **Action Reconstruction**: Final discrete predictions are converted to continuous Gaussian distributions

## Troubleshooting

### Common Issues
1. **Import Errors**: Ensure PYTHONPATH includes both metaworld-algorithms and EBT directories
2. **Memory Issues**: Reduce batch size or vocab size if running out of memory
3. **Training Instability**: Try reducing MCMC step size or increasing number of steps
4. **Poor Performance**: Experiment with different embedding dimensions or transformer architectures

### Performance Tips
- Start with smaller models (embedding_dim=128, fewer layers) for faster iteration
- Use smaller vocab_size (256-512) to reduce computational overhead
- Monitor energy convergence during MCMC steps
- Tune MCMC step size based on energy landscape smoothness

## References

- [EBT Paper](link-to-ebt-paper)
- [MetaWorld Benchmark](https://meta-world.github.io/)
- [metaworld-algorithms Framework](link-to-metaworld-algorithms)

This implementation provides a starting point for experimenting with EBT actors in multi-task RL settings and can be extended for other continuous control domains.
