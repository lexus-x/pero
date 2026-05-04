"""
Inference: Run trained agents and observe their emergent communication.

This script demonstrates the emergent language by:
  1. Loading a trained model
  2. Running episodes in the grid world
  3. Visualizing what messages agents send in different situations
  4. Analyzing the structure of the emergent language
"""

import torch
import numpy as np
import yaml
import os
import sys
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

from src.environment import GridWorld, StructuredGridWorld, COLOR_NAMES
from src.agents import MDLAgent


class CommunicationInference:
    """Run inference and analyze emergent communication."""
    
    def __init__(self, checkpoint_path: str, config_path: str = "config.yaml"):
        # Load config
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.device = torch.device("cpu")
        
        # Create environment
        self.env = StructuredGridWorld(
            grid_size=self.config['environment']['grid_size'],
            num_agents=self.config['environment']['num_agents'],
            num_objects=self.config['environment']['num_objects'],
            view_radius=self.config['environment']['view_radius'],
            max_steps=self.config['environment']['max_episode_steps'],
            seed=99,  # Different seed from training
        )
        
        # Create and load agent
        self.agent = MDLAgent(
            num_channels=self.env.num_channels,
            view_size=self.env.view_size,
            latent_dim=self.config['agent']['latent_dim'],
            hidden_dim=self.config['agent']['hidden_dim'],
            vocab_size=self.config['communication']['vocab_size'],
            msg_length=self.config['communication']['msg_length'],
            num_actions=self.config['agent']['num_actions'],
        ).to(self.device)
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.agent.load_state_dict(checkpoint['agent_state'])
        self.agent.eval()
        
        self.vocab_size = self.config['communication']['vocab_size']
        self.msg_length = self.config['communication']['msg_length']
    
    def run_episode_verbose(self) -> Dict:
        """
        Run one episode and print all communication.
        """
        placement = self.env.generate_structured_placement()
        obs_dict = self.env.reset(object_placement=placement)
        
        state_desc = self.env.get_state_description()
        print(f"\n{'='*60}")
        print(f"Episode Start")
        print(f"  Target: {state_desc['target_name']} object")
        print(f"  Object positions: {state_desc['object_positions']}")
        print(f"  Agent rooms: {state_desc['agent_rooms']}")
        print(f"{'='*60}")
        
        all_messages = []
        step = 0
        done = False
        
        with torch.no_grad():
            while not done:
                obs_tensor = self._process_obs(obs_dict)
                
                messages = []
                for agent_id in range(self.env.num_agents):
                    agent_obs = obs_tensor[agent_id:agent_id+1]
                    latent = self.agent.encode_observation(agent_obs)
                    _, msg_indices = self.agent.encode_message(latent, temperature=0.1)
                    msg = msg_indices.squeeze(0).cpu().numpy().tolist()
                    messages.append(msg)
                
                # Print messages
                msg_strs = [f"[{''.join(map(str, m))}]" for m in messages]
                print(f"\nStep {step}:")
                for i, m in enumerate(messages):
                    room = state_desc['agent_rooms'][i]
                    print(f"  Agent {i} (room {room}): {m} → \"{self._msg_to_string(m)}\"")
                
                # Take actions
                actions = {}
                for agent_id in range(self.env.num_agents):
                    other_msgs = self._get_other_messages(messages, agent_id)
                    other_msgs_t = torch.FloatTensor(other_msgs).unsqueeze(0).to(self.device)
                    
                    latent = self.agent.encode_observation(obs_tensor[agent_id:agent_id+1])
                    context = self.agent.msg_aggregator(other_msgs_t)
                    action_logits = self.agent.decode_action(latent, context)
                    action = action_logits.argmax(dim=-1).item()
                    actions[agent_id] = action
                
                action_names = ['↑', '↓', '←', '→', '·']
                action_strs = [action_names[a] for a in actions.values()]
                print(f"  Actions: {action_strs}")
                
                obs_dict, rewards, done, info = self.env.step(actions)
                all_messages.extend(messages)
                step += 1
        
        final_state = self.env.get_state_description()
        print(f"\nEpisode End: collected={final_state['collected']}")
        
        return {
            'messages': all_messages,
            'state': state_desc,
            'steps': step,
        }
    
    def analyze_vocabulary(self, num_episodes: int = 100) -> Dict:
        """
        Analyze the emergent vocabulary over many episodes.
        """
        symbol_counts = Counter()
        symbol_position_counts = defaultdict(Counter)  # position → symbol → count
        message_counts = Counter()
        context_messages = defaultdict(list)  # context_type → list of messages
        
        with torch.no_grad():
            for ep in range(num_episodes):
                placement = self.env.generate_structured_placement()
                obs_dict = self.env.reset(object_placement=placement)
                state_desc = self.env.get_state_description()
                
                done = False
                while not done:
                    obs_tensor = self._process_obs(obs_dict)
                    
                    for agent_id in range(self.env.num_agents):
                        agent_obs = obs_tensor[agent_id:agent_id+1]
                        latent = self.agent.encode_observation(agent_obs)
                        _, msg_indices = self.agent.encode_message(latent, temperature=0.1)
                        msg = msg_indices.squeeze(0).cpu().numpy().tolist()
                        
                        for pos, sym in enumerate(msg):
                            symbol_counts[sym] += 1
                            symbol_position_counts[pos][sym] += 1
                        
                        message_counts[tuple(msg)] += 1
                        
                        # Categorize by context
                        room = state_desc['agent_rooms'][agent_id]
                        context_key = f"room_{room}"
                        context_messages[context_key].append(msg)
                    
                    obs_dict, _, done, _ = self.env.step(
                        {i: 4 for i in range(self.env.num_agents)}  # agents stay
                    )
        
        # Compute statistics
        total_symbols = sum(symbol_counts.values())
        
        # Zipf analysis
        sorted_freqs = sorted(symbol_counts.values(), reverse=True)
        ranks = np.arange(1, len(sorted_freqs) + 1)
        freqs = np.array(sorted_freqs, dtype=float)
        
        if len(freqs) > 1:
            # Fit power law: f(r) ∝ r^(-α)
            log_ranks = np.log(ranks)
            log_freqs = np.log(freqs + 1)
            # Simple linear regression
            slope = np.polyfit(log_ranks, log_freqs, 1)[0]
            zipf_exponent = -slope
        else:
            zipf_exponent = 0.0
        
        # Compositionality: do similar contexts get similar messages?
        context_centroids = {}
        for ctx, msgs in context_messages.items():
            if len(msgs) > 5:
                context_centroids[ctx] = np.mean(msgs, axis=0)
        
        return {
            'symbol_counts': dict(symbol_counts),
            'symbol_position_counts': {p: dict(c) for p, c in symbol_position_counts.items()},
            'message_counts': {str(k): v for k, v in message_counts.most_common(20)},
            'total_symbols': total_symbols,
            'unique_symbols': len(symbol_counts),
            'unique_messages': len(message_counts),
            'zipf_exponent': zipf_exponent,
            'context_centroids': {k: v.tolist() for k, v in context_centroids.items()},
            'vocab_utilization': len(symbol_counts) / self.vocab_size,
        }
    
    def _process_obs(self, obs_dict):
        obs_list = [obs_dict[i] for i in sorted(obs_dict.keys())]
        obs_array = np.stack(obs_list)
        obs_tensor = torch.FloatTensor(obs_array).to(self.device)
        return obs_tensor.permute(0, 3, 1, 2)
    
    def _get_other_messages(self, messages, agent_id):
        other = []
        for i, m in enumerate(messages):
            if i != agent_id:
                onehot = np.zeros((self.msg_length, self.vocab_size))
                for pos, sym in enumerate(m):
                    onehot[pos, sym] = 1.0
                other.append(onehot)
        if not other:
            return np.zeros((1, self.msg_length, self.vocab_size))
        return np.mean(other, axis=0)
    
    def _msg_to_string(self, msg):
        """Convert message to a human-readable string."""
        return ''.join([f"s{m}" for m in msg])


def main():
    """Run inference with a trained model."""
    if len(sys.argv) > 1:
        checkpoint_path = sys.argv[1]
    else:
        # Find latest checkpoint
        checkpoint_dir = "models/checkpoints"
        if not os.path.exists(checkpoint_dir):
            print("No checkpoints found. Run train.py first.")
            return
        
        checkpoints = sorted(os.listdir(checkpoint_dir))
        if not checkpoints:
            print("No checkpoints found.")
            return
        checkpoint_path = os.path.join(checkpoint_dir, checkpoints[-1])
    
    print(f"Loading checkpoint: {checkpoint_path}")
    inference = CommunicationInference(checkpoint_path)
    
    # Run verbose episode
    print("\n" + "="*60)
    print("VERBOSE EPISODE DEMONSTRATION")
    print("="*60)
    inference.run_episode_verbose()
    
    # Analyze vocabulary
    print("\n" + "="*60)
    print("VOCABULARY ANALYSIS (100 episodes)")
    print("="*60)
    analysis = inference.analyze_vocabulary(num_episodes=100)
    
    print(f"\nVocabulary utilization: {analysis['vocab_utilization']:.1%}")
    print(f"Unique symbols used: {analysis['unique_symbols']}/{inference.vocab_size}")
    print(f"Unique messages: {analysis['unique_messages']}")
    print(f"Zipf exponent: {analysis['zipf_exponent']:.3f}")
    
    print(f"\nSymbol frequency distribution:")
    for sym, count in sorted(analysis['symbol_counts'].items()):
        pct = count / analysis['total_symbols'] * 100
        bar = '█' * int(pct)
        print(f"  Symbol {sym}: {count:6d} ({pct:5.1f}%) {bar}")
    
    print(f"\nTop messages:")
    for msg, count in list(analysis['message_counts'].items())[:10]:
        print(f"  {msg}: {count}")
    
    print(f"\nPer-position symbol distribution:")
    for pos, dist in analysis['symbol_position_counts'].items():
        print(f"  Position {pos}: {dist}")


if __name__ == "__main__":
    main()
