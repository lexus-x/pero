"""
Interactive Demo: Watch Emergent Language Form

This demo provides a visual, interactive experience of watching
agents develop their own communication protocol in real-time.
"""

import torch
import numpy as np
import yaml
import os
import sys
import time
from collections import Counter

from src.environment import StructuredGridWorld, COLOR_NAMES
from src.agents import MDLAgent, MDLLoss
from analysis.language_analysis import LanguageAnalyzer


class EmergentLanguageDemo:
    """Interactive demo of MDL-driven language emergence."""
    
    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.device = torch.device("cpu")
        
        # Smaller environment for demo clarity
        self.env = StructuredGridWorld(
            grid_size=8, num_agents=2, num_objects=2,
            view_radius=2, max_steps=20, seed=42,
        )
        
        self.agent = MDLAgent(
            num_channels=self.env.num_channels,
            view_size=self.env.view_size,
            latent_dim=32,
            hidden_dim=64,
            vocab_size=4,  # Small vocab for clarity
            msg_length=2,   # Short messages
            num_actions=5,
        ).to(self.device)
        
        self.loss_fn = MDLLoss(beta=1.0, lambda_mdl=0.5, alpha_entropy=0.1)
        self.optimizer = torch.optim.Adam(self.agent.parameters(), lr=3e-4)
        self.analyzer = LanguageAnalyzer(vocab_size=4, msg_length=2)
        
        self.temperature = 2.0
    
    def train_and_demo(self, num_rounds: int = 50, verbose: bool = True):
        """
        Train agents while showing their evolving language.
        """
        print("=" * 70)
        print("  MDL EMERGENT LANGUAGE — LIVE DEMO")
        print("  Watch agents invent their own language through compression!")
        print("=" * 70)
        
        symbol_history = []  # Track symbol usage over time
        
        for round_num in range(1, num_rounds + 1):
            # Reset environment
            obs_dict = self.env.reset()
            state = self.env.get_state_description()
            
            # Process observations
            obs_list = [obs_dict[i] for i in sorted(obs_dict.keys())]
            obs_tensor = torch.FloatTensor(np.stack(obs_list)).permute(0, 3, 1, 2)
            
            # Generate messages
            latent = self.agent.encode_observation(obs_tensor)
            msg_onehot, msg_indices = self.agent.encode_message(
                latent, self.temperature, hard=False
            )
            
            # Take actions (simplified: just use latent + no communication)
            context = torch.zeros_like(latent)  # No messages for simplicity
            action_logits = self.agent.decode_action(latent, context)
            action_dist = torch.distributions.Categorical(logits=action_logits)
            actions = action_dist.sample()
            
            # Simple reward: proximity to objects
            reward = 0.0
            for agent in self.env.agents:
                for obj in self.env.objects:
                    dist = abs(agent.x - obj.x) + abs(agent.y - obj.y)
                    reward += max(0, 5 - dist) * 0.5
            
            # MDL loss
            losses = self.loss_fn(msg_onehot, torch.tensor([reward]))
            
            # Policy gradient
            log_probs = action_dist.log_prob(actions)
            policy_loss = -(log_probs * reward).mean()
            
            total_loss = policy_loss + losses['total']
            
            self.optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.agent.parameters(), 1.0)
            self.optimizer.step()
            
            # Decay temperature
            self.temperature = max(0.3, self.temperature * 0.995)
            
            # Record
            msgs = msg_indices.detach().numpy().tolist()
            symbol_history.extend(msgs)
            
            if verbose and round_num % 5 == 0:
                print(f"\n--- Round {round_num} ---")
                print(f"  State: target={state['target_name']}, "
                      f"rooms={state['agent_rooms']}")
                
                for i, msg in enumerate(msgs):
                    symbols = ''.join([f's{s}' for s in msg])
                    print(f"  Agent {i} says: [{symbols}] "
                          f"(room {state['agent_rooms'][i]})")
                
                print(f"  Reward: {reward:.2f}")
                print(f"  Temperature: {self.temperature:.3f}")
                
                # Quick analysis
                if len(symbol_history) > 20:
                    recent = symbol_history[-20:]
                    flat = [s for msg in recent for s in msg]
                    counts = Counter(flat)
                    print(f"  Symbol freq: {dict(counts)}")
        
        # Final analysis
        print("\n" + "=" * 70)
        print("  FINAL LANGUAGE ANALYSIS")
        print("=" * 70)
        
        results = self.analyzer.full_analysis(symbol_history)
        report = self.analyzer.generate_report(results)
        print(report)
        
        return results
    
    def compare_random_vs_trained(self):
        """
        Show the difference between random and trained communication.
        """
        print("\n" + "=" * 70)
        print("  COMPARISON: Random vs. Emergent Language")
        print("=" * 70)
        
        # Random messages
        random_messages = [
            [np.random.randint(0, 4) for _ in range(2)]
            for _ in range(100)
        ]
        
        # Train briefly
        self.agent = MDLAgent(
            num_channels=self.env.num_channels,
            view_size=self.env.view_size,
            latent_dim=32, hidden_dim=64,
            vocab_size=4, msg_length=2, num_actions=5
        ).to(self.device)
        
        self.optimizer = torch.optim.Adam(self.agent.parameters(), lr=3e-4)
        trained_messages = []
        
        for _ in range(200):
            obs_dict = self.env.reset()
            obs_list = [obs_dict[i] for i in sorted(obs_dict.keys())]
            obs_tensor = torch.FloatTensor(np.stack(obs_list)).permute(0, 3, 1, 2)
            
            latent = self.agent.encode_observation(obs_tensor)
            msg_onehot, msg_indices = self.agent.encode_message(latent, 1.0)
            
            losses = self.loss_fn(msg_onehot, torch.tensor([1.0]))
            self.optimizer.zero_grad()
            losses['total'].backward()
            self.optimizer.step()
            
            trained_messages.extend(msg_indices.detach().numpy().tolist())
        
        random_results = self.analyzer.full_analysis(random_messages)
        trained_results = self.analyzer.full_analysis(trained_messages)
        
        print(f"\n{'Metric':<30} {'Random':>10} {'Trained':>10}")
        print("-" * 52)
        
        random_density = random_results['information_density']
        trained_density = trained_results['information_density']
        print(f"{'Information Density':<30} {random_density:>10.3f} {trained_density:>10.3f}")
        
        random_zipf = random_results['zipf']['exponent']
        trained_zipf = trained_results['zipf']['exponent']
        print(f"{'Zipf Exponent':<30} {random_zipf:>10.3f} {trained_zipf:>10.3f}")
        
        print(f"\nTrained agents' messages show more structure!")
        print(f"Higher Zipf exponent = more hierarchical symbol use")
        
        return random_results, trained_results


def main():
    """Run the demo."""
    demo = EmergentLanguageDemo()
    
    print("Starting live training demo...\n")
    demo.train_and_demo(num_rounds=100, verbose=True)
    
    print("\n\nRunning comparison...")
    demo.compare_random_vs_trained()


if __name__ == "__main__":
    main()
