"""
Training script for Energy Based Transformers (EBTs) as actors in multi-task RL on MT10.

This script provides a simplified approach to integrating EBT actors with the 
metaworld-algorithms framework. It modifies the MTSAC algorithm to use EBT-based
policies while maintaining compatibility with the existing infrastructure.
"""

from dataclasses import dataclass
from pathlib import Path
import sys
import os

# Add paths
sys.path.append("/home/keagan/projects/thesis/metaworld-algorithms")
sys.path.append("/home/keagan/projects/thesis/EBT/job_scripts/rl")

import tyro
import jax
import jax.numpy as jnp
import flax.linen as nn
import distrax
import numpy as np
from typing import override
from functools import partial

from metaworld_algorithms.config.networks import (
    ContinuousActionPolicyConfig,
    QValueFunctionConfig,
)
from metaworld_algorithms.config.nn import VanillaNetworkConfig
from metaworld_algorithms.config.optim import OptimizerConfig
from metaworld_algorithms.config.rl import OffPolicyTrainingConfig
from metaworld_algorithms.envs import MetaworldConfig
from metaworld_algorithms.rl.algorithms import MTSACConfig, MTSAC
from metaworld_algorithms.run import Run
from metaworld_algorithms.nn.distributions import TanhMultivariateNormalDiag
from metaworld_algorithms.rl.networks import ContinuousActionPolicy

# Import our EBT implementation
from ebt_networks import EBTContinuousActionPolicy, EBTContinuousActionPolicyConfig


@dataclass(frozen=True)
class Args:
    seed: int = 1
    track: bool = False
    wandb_project: str | None = None
    wandb_entity: str | None = None
    data_dir: Path = Path("./run_results")
    resume: bool = False
    
    # EBT-specific parameters
    mcmc_steps: int = 3
    mcmc_step_size: float = 0.01
    embedding_dim: int = 256
    vocab_size: int = 512
    num_transformer_layers: int = 4
    num_attention_heads: int = 8
    
    # Training parameters
    total_steps: int = int(2e6)
    batch_size: int = 256
    buffer_size: int = int(1e6)
    
    # Environment parameters
    terminate_on_success: bool = False


def main() -> None:
    args = tyro.cli(Args)
    
    # Monkey patch the MTSAC.initialize method to handle EBT actors
    original_initialize = MTSAC.initialize
    
    @staticmethod
    def ebt_initialize(config: MTSACConfig, env_config, seed: int = 1) -> "MTSAC":
        """Modified MTSAC initialize that handles EBT actor configs."""
        import gymnasium as gym
        from metaworld_algorithms.rl.algorithms.mtsac import (
            MultiTaskTemperature, CriticTrainState
        )
        from metaworld_algorithms.rl.networks import QValueFunction, Ensemble
        from metaworld_algorithms.rl.algorithms.utils import TrainState
        
        assert isinstance(env_config.action_space, gym.spaces.Box), (
            "Non-box spaces currently not supported."
        )
        assert isinstance(env_config.observation_space, gym.spaces.Box), (
            "Non-box spaces currently not supported."
        )

        master_key = jax.random.PRNGKey(seed)
        algorithm_key, actor_init_key, critic_init_key, alpha_init_key = (
            jax.random.split(master_key, 4)
        )

        # Check if we have an EBT actor config
        if isinstance(config.actor_config, EBTContinuousActionPolicyConfig):
            # Use EBT actor
            actor_net = EBTContinuousActionPolicy(
                int(np.prod(env_config.action_space.shape)), 
                config=config.actor_config
            )
        else:
            # Use standard actor
            actor_net = ContinuousActionPolicy(
                int(np.prod(env_config.action_space.shape)), 
                config=config.actor_config
            )
            
        dummy_obs = jnp.array(
            [env_config.observation_space.sample() for _ in range(config.num_tasks)]
        )
        actor = TrainState.create(
            apply_fn=actor_net.apply,
            params=actor_net.init(actor_init_key, dummy_obs),
            tx=config.actor_config.network_config.optimizer.spawn(),
        )

        # Standard critic and alpha initialization (unchanged)
        critic_cls = partial(QValueFunction, config=config.critic_config)
        critic_net = Ensemble(critic_cls, num=config.num_critics)
        dummy_action = jnp.array(
            [env_config.action_space.sample() for _ in range(config.num_tasks)]
        )
        critic_init_params = critic_net.init(critic_init_key, dummy_obs, dummy_action)
        critic = CriticTrainState.create(
            apply_fn=critic_net.apply,
            params=critic_init_params,
            target_params=critic_init_params,
            tx=config.critic_config.network_config.optimizer.spawn(),
        )

        alpha_net = MultiTaskTemperature(config.num_tasks, config.initial_temperature)
        dummy_task_ids = jnp.array(
            [np.ones((config.num_tasks,)) for _ in range(config.num_tasks)]
        )
        alpha = TrainState.create(
            apply_fn=alpha_net.apply,
            params=alpha_net.init(alpha_init_key, dummy_task_ids),
            tx=config.temperature_optimizer_config.spawn(),
        )

        target_entropy = -np.prod(env_config.action_space.shape).item()

        return MTSAC(
            num_tasks=config.num_tasks,
            actor=actor,
            critic=critic,
            alpha=alpha,
            key=algorithm_key,
            gamma=config.gamma,
            tau=config.tau,
            target_entropy=target_entropy,
            use_task_weights=config.use_task_weights,
            num_critics=config.num_critics,
            split_actor_losses=config.actor_config.network_config.optimizer.requires_split_task_losses,
            split_critic_losses=config.critic_config.network_config.optimizer.requires_split_task_losses,
            max_q_value=config.max_q_value,
        )
    
    # Apply the monkey patch
    MTSAC.initialize = ebt_initialize
    
    # Create EBT actor config manually
    ebt_actor_config = EBTContinuousActionPolicyConfig(
        network_config=VanillaNetworkConfig(
            optimizer=OptimizerConfig(max_grad_norm=1.0)
        ),
        mcmc_num_steps=args.mcmc_steps,
        mcmc_step_size=args.mcmc_step_size,
        embedding_dim=args.embedding_dim,
        vocab_size=args.vocab_size,
        num_transformer_layers=args.num_transformer_layers,
        num_attention_heads=args.num_attention_heads,
    )
    
    # Use standard MTSACConfig but with our custom actor config
    algorithm_config = MTSACConfig(
        num_tasks=10,
        gamma=0.99,
        actor_config=ebt_actor_config,
        critic_config=QValueFunctionConfig(
            network_config=VanillaNetworkConfig(
                optimizer=OptimizerConfig(max_grad_norm=1.0),
            )
        ),
        num_critics=2,
    )
    
    # Create run with EBT MTSAC
    run = Run(
        run_name=f"mt10_ebt_mcmc{args.mcmc_steps}_alpha{args.mcmc_step_size}",
        seed=args.seed,
        data_dir=args.data_dir,
        env=MetaworldConfig(
            env_id="MT10",
            terminate_on_success=args.terminate_on_success,
        ),
        algorithm=algorithm_config,
        training_config=OffPolicyTrainingConfig(
            total_steps=args.total_steps,
            buffer_size=args.buffer_size,
            batch_size=args.batch_size,
        ),
        checkpoint=True,
        resume=args.resume,
    )

    if args.track:
        assert args.wandb_project is not None and args.wandb_entity is not None
        run.enable_wandb(
            project=args.wandb_project,
            entity=args.wandb_entity,
            config=run,
            resume="allow",
        )
    
    print("=" * 80)
    print("EBT Actor Training on MT10 Multi-Task Benchmark")
    print("=" * 80)
    print(f"Seed: {args.seed}")
    print(f"MCMC steps: {args.mcmc_steps}")
    print(f"MCMC step size: {args.mcmc_step_size}")
    print(f"Embedding dimension: {args.embedding_dim}")
    print(f"Vocab size: {args.vocab_size}")
    print(f"Transformer layers: {args.num_transformer_layers}")
    print(f"Attention heads: {args.num_attention_heads}")
    print(f"Total training steps: {args.total_steps:,}")
    print(f"Batch size: {args.batch_size}")
    print(f"Buffer size: {args.buffer_size:,}")
    print(f"Terminate on success: {args.terminate_on_success}")
    print(f"Tracking: {args.track}")
    print("=" * 80)
    
    run.start()


if __name__ == "__main__":
    main()