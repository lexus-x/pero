"""
Training loop for MDL-driven emergent communication.

The training process:
  1. Agents observe the environment (local views)
  2. Each agent generates a discrete message (compression!)
  3. Messages are aggregated into a context
  4. Agents select actions based on [observation, context]
  5. Environment provides rewards (coordination signal)
  6. MDL loss = -β·R + λ·I(s;m) + α·H(m) trains the channel
  
The key innovation: no language supervision. Only compression + coordination.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import yaml
import os
import json
from collections import defaultdict
from typing import Dict, List, Optional
from tqdm import tqdm

from src.environment import GridWorld, StructuredGridWorld
from src.agents import MDLAgent, MDLLoss


class CommunicationTrainer:
    """
    Trains N agents with MDL-bottlenecked communication in a grid world.
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        # Load config
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.device = torch.device(self.config['training']['device'])
        self.seed = self.config['training']['seed']
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        
        # Create environment
        self.env = StructuredGridWorld(
            grid_size=self.config['environment']['grid_size'],
            num_agents=self.config['environment']['num_agents'],
            num_objects=self.config['environment']['num_objects'],
            view_radius=self.config['environment']['view_radius'],
            max_steps=self.config['environment']['max_episode_steps'],
            seed=self.seed,
        )
        
        # Create shared agent (all agents share weights — this is standard
        # in emergent communication and ensures communication protocol
        # is a shared convention, not individual memorization)
        self.agent = MDLAgent(
            num_channels=self.env.num_channels,
            view_size=self.env.view_size,
            latent_dim=self.config['agent']['latent_dim'],
            hidden_dim=self.config['agent']['hidden_dim'],
            vocab_size=self.config['communication']['vocab_size'],
            msg_length=self.config['communication']['msg_length'],
            num_actions=self.config['agent']['num_actions'],
        ).to(self.device)
        
        # MDL loss
        self.mdl_loss = MDLLoss(
            beta=self.config['training']['beta'],
            lambda_mdl=self.config['training']['lambda_mdl'],
            alpha_entropy=self.config['training']['alpha_entropy'],
        )
        
        # Optimizers
        self.optimizer = optim.Adam([
            {'params': self.agent.obs_encoder.parameters(), 'lr': self.config['training']['lr_actor']},
            {'params': self.agent.msg_encoder.parameters(), 'lr': self.config['training']['lr_comm']},
            {'params': self.agent.msg_aggregator.parameters(), 'lr': self.config['training']['lr_actor']},
            {'params': self.agent.action_decoder.parameters(), 'lr': self.config['training']['lr_actor']},
        ])
        
        # Temperature schedule for Gumbel-Softmax
        self.temperature = self.config['communication']['temperature_start']
        self.temp_end = self.config['communication']['temperature_end']
        self.temp_decay = self.config['communication']['temperature_decay']
        
        # Logging
        self.log_dir = self.config['output']['log_dir']
        self.checkpoint_dir = self.config['output']['checkpoint_dir']
        os.makedirs(self.log_dir, exist_ok=True)
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        
        self.metrics_history = defaultdict(list)
        self.episode_count = 0
        
        # Message log for language analysis
        self.message_log = []  # List of (episode, step, agent_id, msg_indices, state_desc)
    
    def _process_observation(self, obs_dict: Dict[int, np.ndarray]) -> torch.Tensor:
        """Convert observation dict to batched tensor."""
        # obs_dict: {agent_id: (view_size, view_size, channels)}
        # Need: (batch, channels, view_size, view_size)
        obs_list = [obs_dict[i] for i in sorted(obs_dict.keys())]
        obs_array = np.stack(obs_list)  # (N_agents, view_size, view_size, channels)
        obs_tensor = torch.FloatTensor(obs_array).to(self.device)
        # Rearrange to (batch, channels, height, width)
        obs_tensor = obs_tensor.permute(0, 3, 1, 2)
        return obs_tensor
    
    def _collect_messages(self, msg_indices_list: List[torch.Tensor],
                          msg_onehot_list: List[torch.Tensor],
                          agent_id: int) -> torch.Tensor:
        """
        Collect messages from other agents for a given agent.
        
        Returns: (batch, num_others, msg_length, vocab_size)
        """
        other_msgs = []
        for i, msg in enumerate(msg_onehot_list):
            if i != agent_id:
                other_msgs.append(msg)
        
        if not other_msgs:
            # No other agents — return zeros with shape (1, L, V)
            msg_len = self.config['communication']['msg_length']
            vocab = self.config['communication']['vocab_size']
            return torch.zeros(1, msg_len, vocab).to(self.device)
        
        return torch.stack(other_msgs, dim=0)  # (num_others, L, V)  # (batch, num_others, L, V)
    
    def run_episode(self, structured: bool = True) -> Dict:
        """
        Run one episode with all agents.
        
        Returns:
            metrics: dict with episode statistics
        """
        # Reset environment
        if structured:
            placement = self.env.generate_structured_placement()
            obs_dict = self.env.reset(object_placement=placement)
        else:
            obs_dict = self.env.reset()
        
        episode_reward = 0.0
        episode_messages = []
        step_count = 0
        
        # Storage for REINFORCE-style training
        all_log_probs = []
        all_rewards = []
        all_msg_probs = []
        
        done = False
        while not done:
            # Process observations
            obs_tensor = self._process_observation(obs_dict)
            
            # Each agent generates a message
            msg_onehot_list = []
            msg_indices_list = []
            latent_list = []
            
            for agent_id in range(self.env.num_agents):
                agent_obs = obs_tensor[agent_id:agent_id+1]  # (1, C, H, W)
                latent = self.agent.encode_observation(agent_obs)
                msg_onehot, msg_indices = self.agent.encode_message(
                    latent, self.temperature, hard=False
                )
                
                msg_onehot_list.append(msg_onehot.squeeze(0))  # (L, V)
                msg_indices_list.append(msg_indices.squeeze(0))  # (L,)
                latent_list.append(latent.squeeze(0))  # (D,)
                
                # Log messages for analysis
                episode_messages.append({
                    'agent_id': agent_id,
                    'step': step_count,
                    'msg_indices': msg_indices.squeeze(0).detach().cpu().numpy().tolist(),
                })
            
            # Each agent acts based on its observation + others' messages
            actions = {}
            action_log_probs = []
            
            for agent_id in range(self.env.num_agents):
                # Gather other agents' messages
                other_msgs = self._collect_messages(
                    msg_indices_list, msg_onehot_list, agent_id
                )
                other_msgs = other_msgs.unsqueeze(0) if other_msgs.dim() == 3 else other_msgs
                
                # Forward pass
                latent = latent_list[agent_id].unsqueeze(0)
                context = self.agent.aggregate_messages(other_msgs)
                action_logits = self.agent.decode_action(latent, context)
                
                # Sample action
                action_dist = torch.distributions.Categorical(logits=action_logits)
                action = action_dist.sample()
                actions[agent_id] = action.item()
                
                action_log_probs.append(action_dist.log_prob(action))
                all_msg_probs.append(msg_onehot_list[agent_id].detach())
            
            # Environment step
            obs_dict, rewards, done, info = self.env.step(actions)
            
            # Store for training
            step_reward = sum(rewards.values()) / self.env.num_agents
            all_rewards.append(step_reward)
            all_log_probs.append(torch.stack(action_log_probs))
            
            episode_reward += step_reward
            step_count += 1
        
        # === Training update ===
        if len(all_rewards) > 0:
            # Compute discounted returns
            returns = []
            R = 0
            for r in reversed(all_rewards):
                R = r + self.config['training']['gamma'] * R
                returns.insert(0, R)
            returns = torch.FloatTensor(returns).to(self.device)
            
            # Normalize returns
            if returns.std() > 1e-8:
                returns = (returns - returns.mean()) / (returns.std() + 1e-8)
            
            # Policy gradient loss
            policy_loss = 0
            for t, log_probs in enumerate(all_log_probs):
                policy_loss -= log_probs.mean() * returns[t]
            
            # MDL loss on messages
            if all_msg_probs:
                msg_batch = torch.stack(all_msg_probs)  # (T*N_agents, L, V)
                reward_batch = returns.repeat_interleave(self.env.num_agents)
                
                mdl_losses = self.mdl_loss(msg_batch, reward_batch)
                total_loss = policy_loss + mdl_losses['total']
            else:
                total_loss = policy_loss
                mdl_losses = {"total": torch.tensor(0), "coordination": torch.tensor(0),
                            "mutual_info": torch.tensor(0), "symbol_entropy": torch.tensor(0)}
            
            # Update
            self.optimizer.zero_grad()
            total_loss.backward()
            nn.utils.clip_grad_norm_(self.agent.parameters(),
                                     self.config['training']['max_grad_norm'])
            self.optimizer.step()
        
        # Decay temperature
        self.temperature = max(self.temp_end, self.temperature * self.temp_decay)
        
        self.episode_count += 1
        
        metrics = {
            'episode': self.episode_count,
            'total_reward': episode_reward,
            'steps': step_count,
            'coordination_success': float(info.get('collected', {}).get(info.get('target_color', 0), False)),
            'temperature': self.temperature,
            'mutual_info': mdl_losses.get('mutual_info', torch.tensor(0)).item(),
            'symbol_entropy': mdl_losses.get('symbol_entropy', torch.tensor(0)).item(),
            'messages': episode_messages,
        }
        
        return metrics
    
    def train(self, num_episodes: Optional[int] = None):
        """
        Main training loop.
        """
        if num_episodes is None:
            num_episodes = self.config['training']['num_episodes']
        
        log_interval = self.config['training']['log_interval']
        save_interval = self.config['training']['save_interval']
        eval_interval = self.config['training']['eval_interval']
        
        recent_rewards = []
        recent_successes = []
        
        print(f"Starting training for {num_episodes} episodes...")
        print(f"Agent: {sum(p.numel() for p in self.agent.parameters())} parameters")
        print(f"Vocab size: {self.config['communication']['vocab_size']}")
        print(f"Message length: {self.config['communication']['msg_length']}")
        print(f"Temperature schedule: {self.temperature} → {self.temp_end}")
        print("-" * 60)
        
        for ep in tqdm(range(num_episodes), desc="Training"):
            metrics = self.run_episode(structured=True)
            
            recent_rewards.append(metrics['total_reward'])
            recent_successes.append(metrics['coordination_success'])
            self.message_log.extend(metrics['messages'])
            
            # Log metrics
            for key in ['total_reward', 'coordination_success', 'temperature',
                        'mutual_info', 'symbol_entropy']:
                self.metrics_history[key].append(metrics[key])
            
            # Periodic logging
            if (ep + 1) % log_interval == 0:
                avg_reward = np.mean(recent_rewards[-log_interval:])
                avg_success = np.mean(recent_successes[-log_interval:])
                tqdm.write(
                    f"Ep {ep+1:6d} | "
                    f"Reward: {avg_reward:7.2f} | "
                    f"Success: {avg_success:.1%} | "
                    f"Temp: {self.temperature:.4f} | "
                    f"MI: {metrics['mutual_info']:.4f} | "
                    f"H(sym): {metrics['symbol_entropy']:.4f}"
                )
            
            # Save checkpoint
            if (ep + 1) % save_interval == 0:
                self.save_checkpoint(ep + 1)
                self.save_metrics()
            
            # Evaluation
            if (ep + 1) % eval_interval == 0:
                eval_results = self.evaluate(num_episodes=50)
                tqdm.write(f"  [Eval] Success: {eval_results['success_rate']:.1%} | "
                          f"Avg reward: {eval_results['avg_reward']:.2f}")
        
        # Final save
        self.save_checkpoint(num_episodes)
        self.save_metrics()
        
        return self.metrics_history
    
    def evaluate(self, num_episodes: int = 100) -> Dict:
        """Evaluate agent performance without training."""
        self.agent.eval()
        
        rewards = []
        successes = []
        all_messages = []
        
        with torch.no_grad():
            for _ in range(num_episodes):
                metrics = self.run_episode(structured=True)
                rewards.append(metrics['total_reward'])
                successes.append(metrics['coordination_success'])
                all_messages.extend(metrics['messages'])
        
        self.agent.train()
        
        return {
            'avg_reward': np.mean(rewards),
            'success_rate': np.mean(successes),
            'messages': all_messages,
        }
    
    def save_checkpoint(self, episode: int):
        """Save model checkpoint."""
        path = os.path.join(self.checkpoint_dir, f"checkpoint_ep{episode}.pt")
        torch.save({
            'episode': episode,
            'agent_state': self.agent.state_dict(),
            'optimizer_state': self.optimizer.state_dict(),
            'temperature': self.temperature,
            'config': self.config,
        }, path)
    
    def save_metrics(self):
        """Save training metrics to JSON."""
        path = os.path.join(self.log_dir, "training_metrics.json")
        # Convert numpy types to Python types for JSON
        serializable = {}
        for key, values in self.metrics_history.items():
            if key != 'messages':
                serializable[key] = [float(v) for v in values]
        
        with open(path, 'w') as f:
            json.dump(serializable, f, indent=2)
    
    def load_checkpoint(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.agent.load_state_dict(checkpoint['agent_state'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state'])
        self.temperature = checkpoint['temperature']
        self.episode_count = checkpoint['episode']


if __name__ == "__main__":
    trainer = CommunicationTrainer("config.yaml")
    trainer.train()
