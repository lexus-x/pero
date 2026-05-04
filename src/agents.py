"""
Agent architecture with MDL-bottlenecked communication channel.

This is the core innovation: the communication channel is trained with
an information bottleneck that forces compression, which we hypothesize
drives the emergence of structured, compositional symbols.

Key components:
  1. Observation Encoder: CNN that encodes local view → latent vector
  2. Message Encoder: MLP + Gumbel-Softmax → discrete symbols
  3. Message Aggregator: Pools received messages → context vector
  4. Action Decoder: MLP that produces actions from [latent, context]
  5. MDL Loss: Compression + coordination + entropy regularization
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Tuple, Optional


class ObservationEncoder(nn.Module):
    """
    Encodes a local multi-channel grid observation into a latent vector.
    
    Input: (batch, channels, view_size, view_size)
    Output: (batch, latent_dim)
    """
    
    def __init__(self, num_channels: int = 5, view_size: int = 5,
                 latent_dim: int = 64):
        super().__init__()
        
        self.conv = nn.Sequential(
            nn.Conv2d(num_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),  # → (batch, 64, 1, 1)
        )
        
        self.fc = nn.Sequential(
            nn.Linear(64, latent_dim),
            nn.ReLU(),
        )
    
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = self.conv(obs)
        x = x.view(x.size(0), -1)
        return self.fc(x)


class MessageEncoder(nn.Module):
    """
    Encodes an agent's latent state into a discrete message using
    Gumbel-Softmax (differentiable discrete sampling).
    
    This is the "speaker" — it compresses observations into symbols.
    
    Input: (batch, latent_dim)
    Output: (batch, msg_length, vocab_size) — one-hot symbols
            (batch, msg_length) — argmax symbol indices (for analysis)
    """
    
    def __init__(self, latent_dim: int = 64, vocab_size: int = 8,
                 msg_length: int = 4, hidden_dim: int = 128):
        super().__init__()
        
        self.vocab_size = vocab_size
        self.msg_length = msg_length
        
        self.network = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, msg_length * vocab_size),
        )
    
    def forward(self, latent: torch.Tensor, temperature: float = 1.0,
                hard: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            latent: (batch, latent_dim)
            temperature: Gumbel-Softmax temperature (lower = more discrete)
            hard: if True, return hard one-hot (straight-through estimator)
        
        Returns:
            msg_onehot: (batch, msg_length, vocab_size) — differentiable
            msg_indices: (batch, msg_length) — discrete indices for analysis
        """
        logits = self.network(latent)
        logits = logits.view(-1, self.msg_length, self.vocab_size)
        
        # Gumbel-Softmax sampling
        if self.training:
            msg_onehot = F.gumbel_softmax(logits, tau=temperature, hard=hard)
        else:
            # At inference, use argmax
            msg_onehot = torch.zeros_like(logits)
            indices = logits.argmax(dim=-1)
            msg_onehot.scatter_(2, indices.unsqueeze(-1), 1.0)
        
        # Discrete indices for analysis
        msg_indices = msg_onehot.argmax(dim=-1)
        
        return msg_onehot, msg_indices


class MessageAggregator(nn.Module):
    """
    Aggregates messages from other agents into a context vector.
    
    Uses mean pooling over received messages, then projects.
    """
    
    def __init__(self, vocab_size: int = 8, msg_length: int = 4,
                 hidden_dim: int = 128, latent_dim: int = 64):
        super().__init__()
        
        msg_dim = vocab_size * msg_length
        
        self.network = nn.Sequential(
            nn.Linear(msg_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
    
    def forward(self, messages: torch.Tensor) -> torch.Tensor:
        """
        Args:
            messages: (batch, num_other_agents, msg_length, vocab_size)
        
        Returns:
            context: (batch, latent_dim)
        """
        batch_size = messages.size(0)
        num_others = messages.size(1)
        
        # Flatten messages
        flat = messages.view(batch_size, num_others, -1)  # (B, N, L*V)
        
        # Mean pool over other agents
        pooled = flat.mean(dim=1)  # (B, L*V)
        
        return self.network(pooled)


class ActionDecoder(nn.Module):
    """
    Decodes [latent observation, communication context] into action logits.
    """
    
    def __init__(self, latent_dim: int = 64, num_actions: int = 5,
                 hidden_dim: int = 128):
        super().__init__()
        
        self.network = nn.Sequential(
            nn.Linear(latent_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_actions),
        )
    
    def forward(self, latent: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """
        Args:
            latent: (batch, latent_dim)
            context: (batch, latent_dim)
        
        Returns:
            action_logits: (batch, num_actions)
        """
        combined = torch.cat([latent, context], dim=-1)
        return self.network(combined)


class MDLLoss(nn.Module):
    """
    The Information Bottleneck loss for the communication channel.
    
    L = -β·R_coord + λ·I_est(s;m) + α·H_symbol(m)
    
    Where:
      - R_coord: coordination reward (from environment)
      - I_est(s;m): estimated mutual information between state and message
      - H_symbol(m): per-symbol entropy (encourages discrete, peaked symbols)
    
    The key insight: I(s;m) is estimated from batch statistics as:
      I(s;m) ≈ H(m) - H(m|s)
    
    H(m) is the marginal entropy of messages (estimated from batch).
    H(m|s) is the conditional entropy (estimated from per-sample entropy).
    """
    
    def __init__(self, beta: float = 1.0, lambda_mdl: float = 0.5,
                 alpha_entropy: float = 0.1):
        super().__init__()
        self.beta = beta
        self.lambda_mdl = lambda_mdl
        self.alpha_entropy = alpha_entropy
    
    def forward(self, msg_probs: torch.Tensor, rewards: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            msg_probs: (batch, msg_length, vocab_size) — soft message probabilities
            rewards: (batch,) — coordination rewards
        
        Returns:
            Dictionary with loss components and total loss.
        """
        batch_size, msg_length, vocab_size = msg_probs.shape
        
        # === 1. Coordination loss (maximize reward) ===
        coord_loss = -self.beta * rewards.mean()
        
        # === 2. Mutual Information estimate ===
        # H(m): marginal entropy of messages
        # Average over batch to get marginal distribution
        marginal_probs = msg_probs.mean(dim=0)  # (msg_length, vocab_size)
        h_m = -(marginal_probs * (marginal_probs + 1e-8).log()).sum(dim=-1).mean()
        
        # H(m|s): conditional entropy (per-sample)
        h_m_given_s = -(msg_probs * (msg_probs + 1e-8).log()).sum(dim=-1).mean()
        
        # I(s;m) ≈ H(m) - H(m|s)
        mutual_info = h_m - h_m_given_s
        
        mdl_loss = self.lambda_mdl * mutual_info
        
        # === 3. Symbol entropy regularization ===
        # Encourage each symbol position to use few symbols (low entropy)
        # This pushes toward discrete, categorical symbols
        symbol_entropy = -(msg_probs * (msg_probs + 1e-8).log()).sum(dim=-1)
        entropy_loss = self.alpha_entropy * symbol_entropy.mean()
        
        # === Total ===
        total_loss = coord_loss + mdl_loss + entropy_loss
        
        return {
            "total": total_loss,
            "coordination": coord_loss,
            "mutual_info": mutual_info.detach(),
            "symbol_entropy": symbol_entropy.mean().detach(),
            "h_m": h_m.detach(),
            "h_m_given_s": h_m_given_s.detach(),
        }


class MDLAgent(nn.Module):
    """
    Complete agent with observation encoder, message encoder/decoder,
    and action decoder. Supports multi-agent communication.
    """
    
    def __init__(self, num_channels: int = 5, view_size: int = 5,
                 latent_dim: int = 64, hidden_dim: int = 128,
                 vocab_size: int = 8, msg_length: int = 4,
                 num_actions: int = 5):
        super().__init__()
        
        self.obs_encoder = ObservationEncoder(num_channels, view_size, latent_dim)
        self.msg_encoder = MessageEncoder(latent_dim, vocab_size, msg_length, hidden_dim)
        self.msg_aggregator = MessageAggregator(vocab_size, msg_length, hidden_dim, latent_dim)
        self.action_decoder = ActionDecoder(latent_dim, num_actions, hidden_dim)
        
        self.vocab_size = vocab_size
        self.msg_length = msg_length
    
    def encode_observation(self, obs: torch.Tensor) -> torch.Tensor:
        """Encode local observation to latent."""
        return self.obs_encoder(obs)
    
    def encode_message(self, latent: torch.Tensor, temperature: float = 1.0,
                       hard: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        """Generate discrete message from latent."""
        return self.msg_encoder(latent, temperature, hard)
    
    def aggregate_messages(self, messages: torch.Tensor) -> torch.Tensor:
        """Aggregate received messages into context."""
        return self.msg_aggregator(messages)
    
    def decode_action(self, latent: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """Decode action from latent + communication context."""
        return self.action_decoder(latent, context)
    
    def forward(self, obs: torch.Tensor, other_messages: torch.Tensor,
                temperature: float = 1.0, hard: bool = False) -> Dict:
        """
        Full forward pass for one agent.
        
        Args:
            obs: (batch, channels, view_size, view_size)
            other_messages: (batch, num_others, msg_length, vocab_size)
            temperature: Gumbel-Softmax temperature
        
        Returns:
            Dictionary with action_logits, message, msg_indices, latent, context
        """
        latent = self.encode_observation(obs)
        msg_onehot, msg_indices = self.encode_message(latent, temperature, hard)
        context = self.aggregate_messages(other_messages)
        action_logits = self.decode_action(latent, context)
        
        return {
            "action_logits": action_logits,
            "message": msg_onehot,
            "msg_indices": msg_indices,
            "latent": latent,
            "context": context,
        }
