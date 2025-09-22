"""
EBT-based network implementations for metaworld-algorithms.

This module provides EBT (Energy Based Transformer) implementations that are compatible
with the metaworld-algorithms framework.
"""

import jax
import jax.numpy as jnp
import flax.linen as nn
import distrax
from typing import Any
from dataclasses import dataclass

# We'll assume these imports work when running in the proper environment
try:
    from metaworld_algorithms.config.networks import ContinuousActionPolicyConfig
    from metaworld_algorithms.nn.distributions import TanhMultivariateNormalDiag
except ImportError:
    # Fallback for development/linting
    ContinuousActionPolicyConfig = Any
    TanhMultivariateNormalDiag = Any


@dataclass(frozen=True)
class EBTContinuousActionPolicyConfig(ContinuousActionPolicyConfig):
    """Configuration for EBT-based continuous action policy."""
    # EBT-specific parameters
    mcmc_num_steps: int = 3
    mcmc_step_size: float = 0.01
    embedding_dim: int = 256
    vocab_size: int = 512
    num_transformer_layers: int = 4
    num_attention_heads: int = 8


class EBTPolicy(nn.Module):
    """Energy-Based Transformer Policy for continuous action spaces."""
    
    action_dim: int
    config: EBTContinuousActionPolicyConfig
    
    def setup(self):
        # EBT hyperparameters from config
        self.mcmc_num_steps = self.config.mcmc_num_steps
        self.mcmc_step_size = self.config.mcmc_step_size
        self.embedding_dim = self.config.embedding_dim
        self.vocab_size = self.config.vocab_size
        self.num_layers = self.config.num_transformer_layers
        self.num_heads = self.config.num_attention_heads
        
        # Observation processing
        self.obs_encoder = nn.Dense(
            self.embedding_dim,
            kernel_init=nn.initializers.xavier_uniform(),
        )
        
        # Action embedding for discretized actions
        self.action_embeddings = nn.Embed(
            self.vocab_size, 
            self.embedding_dim,
            embedding_init=nn.initializers.normal(stddev=0.02),
        )
        
        # Transformer layers
        self.attention_layers = [
            nn.MultiHeadDotProductAttention(
                num_heads=self.num_heads,
                qkv_features=self.embedding_dim,
                kernel_init=nn.initializers.xavier_uniform(),
                bias_init=nn.initializers.zeros_init(),
            ) for _ in range(self.num_layers)
        ]
        
        # Feed-forward networks
        self.ffn_layers = [
            nn.Sequential([
                nn.Dense(
                    self.embedding_dim * 4,
                    kernel_init=nn.initializers.xavier_uniform(),
                ),
                nn.silu,
                nn.Dense(
                    self.embedding_dim,
                    kernel_init=nn.initializers.xavier_uniform(),
                ),
            ]) for _ in range(self.num_layers)
        ]
        
        # Layer normalization
        self.pre_attn_norms = [nn.LayerNorm() for _ in range(self.num_layers)]
        self.pre_ffn_norms = [nn.LayerNorm() for _ in range(self.num_layers)]
        self.final_norm = nn.LayerNorm()
        
        # Energy prediction head
        self.energy_head = nn.Dense(
            1,
            kernel_init=nn.initializers.xavier_uniform(),
        )
        
        # Action reconstruction head
        self.action_head = nn.Dense(
            self.action_dim * 2,  # mean and log_std
            kernel_init=nn.initializers.xavier_uniform(),
        )
        
        # Action bounds for discretization
        self.action_min = -1.0
        self.action_max = 1.0
    
    def corrupt_initial_condition(self, batch_size: int, seq_len: int) -> jax.Array:
        """Generate random initial condition for MCMC."""
        return jax.random.normal(
            self.make_rng('mcmc'),
            (batch_size, seq_len, self.vocab_size)
        ) * 0.5
    
    def transformer_forward(self, embeddings: jax.Array) -> jax.Array:
        """Forward pass through transformer layers."""
        x = embeddings
        
        for i in range(self.num_layers):
            # Pre-norm self-attention with residual connection
            residual = x
            x_norm = self.pre_attn_norms[i](x)
            attn_out = self.attention_layers[i](x_norm)
            x = residual + attn_out
            
            # Pre-norm feed-forward with residual connection
            residual = x
            x_norm = self.pre_ffn_norms[i](x)
            ffn_out = self.ffn_layers[i](x_norm)
            x = residual + ffn_out
        
        x = self.final_norm(x)
        return x
    
    def compute_energy(self, obs_embeddings: jax.Array, action_logits: jax.Array) -> jax.Array:
        """Compute energy for observation-action pair."""
        # Convert action logits to probability distribution and then to embeddings
        action_probs = nn.softmax(action_logits, axis=-1)
        action_embeddings = jnp.einsum('bsv,ve->bse', action_probs, self.action_embeddings.embedding)
        
        # Concatenate observations and actions along sequence dimension
        combined_embeddings = jnp.concatenate([obs_embeddings, action_embeddings], axis=1)
        
        # Pass through transformer
        transformer_out = self.transformer_forward(combined_embeddings)
        
        # Predict energy (sum over sequence dimension for scalar energy)
        energy = self.energy_head(transformer_out).sum(axis=1)
        return energy
    
    def mcmc_step(self, obs_embeddings: jax.Array, action_logits: jax.Array) -> jax.Array:
        """Single MCMC optimization step."""
        def energy_fn(logits):
            return self.compute_energy(obs_embeddings, logits).sum()
        
        # Compute gradients with respect to action logits
        energy_val, grads = jax.value_and_grad(energy_fn)(action_logits)
        
        # Gradient descent step to minimize energy
        updated_logits = action_logits - self.mcmc_step_size * grads
        
        return updated_logits
    
    def run_mcmc(self, obs_embeddings: jax.Array) -> jax.Array:
        """Run MCMC optimization to find low-energy action predictions."""
        batch_size = obs_embeddings.shape[0]
        
        # Initialize with corrupted condition (random logits)
        action_logits = self.corrupt_initial_condition(batch_size, self.action_dim)
        
        # Run MCMC steps
        for step in range(self.mcmc_num_steps):
            # Detach gradients between steps for stability
            action_logits = jax.lax.stop_gradient(action_logits)
            action_logits = self.mcmc_step(obs_embeddings, action_logits)
        
        return action_logits
    
    @nn.compact
    def __call__(self, observations: jax.Array) -> distrax.Distribution:
        """Forward pass to generate action distribution."""
        batch_size = observations.shape[0]
        
        # Encode observations to embedding space
        obs_embeddings = self.obs_encoder(observations)
        # Reshape to sequence format (treat as single token sequence)
        obs_embeddings = obs_embeddings.reshape(batch_size, 1, self.embedding_dim)
        
        # Run MCMC to get optimized action logits
        final_action_logits = self.run_mcmc(obs_embeddings)
        
        # Convert action logits to probability distribution
        action_probs = nn.softmax(final_action_logits, axis=-1)
        
        # Convert to continuous action space representation
        action_representation = jnp.einsum('bsv,ve->bse', action_probs, self.action_embeddings.embedding)
        action_features = action_representation.reshape(batch_size, -1)
        
        # Predict parameters for continuous action distribution
        action_params = self.action_head(action_features)
        mean, log_std = jnp.split(action_params, 2, axis=-1)
        
        # Clip log_std for numerical stability
        log_std = jnp.clip(log_std, -5.0, 2.0)
        std = jnp.exp(log_std)
        
        # Return squashed normal distribution (tanh-bounded)
        return TanhMultivariateNormalDiag(loc=mean, scale_diag=std)


class EBTContinuousActionPolicy(nn.Module):
    """EBT-based continuous action policy that replaces the standard policy."""
    
    action_dim: int
    config: EBTContinuousActionPolicyConfig
    
    @nn.compact
    def __call__(self, x: jax.Array) -> distrax.Distribution:
        return EBTPolicy(
            action_dim=self.action_dim,
            config=self.config
        )(x)
