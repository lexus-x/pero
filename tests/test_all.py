"""
Test suite for MDL Emergent Language.

Tests verify:
  1. Environment correctness
  2. Agent architecture
  3. Communication channel
  4. MDL loss
  5. Training loop (smoke test)
  6. Language analysis metrics
"""

import torch
import numpy as np
import sys
import os

# Add parent to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.environment import GridWorld, StructuredGridWorld, COLOR_NAMES
from src.agents import MDLAgent, MDLLoss, ObservationEncoder, MessageEncoder
from analysis.language_analysis import LanguageAnalyzer


def test_environment():
    """Test grid world environment."""
    print("Testing Environment...")
    
    env = GridWorld(grid_size=12, num_agents=4, num_objects=4, seed=42)
    
    # Test reset
    obs = env.reset()
    assert len(obs) == 4, f"Expected 4 observations, got {len(obs)}"
    assert obs[0].shape == (5, 5, 5), f"Wrong obs shape: {obs[0].shape}"
    
    # Test step
    actions = {0: 0, 1: 1, 2: 2, 3: 3}  # all move
    obs, rewards, done, info = env.step(actions)
    assert len(rewards) == 4
    assert isinstance(done, bool)
    
    # Test walkability
    assert env._is_walkable(1, 1)  # inside room
    assert not env._is_walkable(0, 0)  # wall
    assert not env._is_walkable(-1, 0)  # out of bounds
    
    # Test room structure
    rooms = env._room_positions()
    assert len(rooms) == 4
    
    # Test structured placement
    senv = StructuredGridWorld(grid_size=12, seed=42)
    placement = senv.generate_structured_placement()
    assert len(placement) == 4
    
    print("  ✓ Environment tests passed")


def test_observation_encoder():
    """Test observation encoder."""
    print("Testing Observation Encoder...")
    
    encoder = ObservationEncoder(num_channels=5, view_size=5, latent_dim=64)
    
    # Test forward pass
    obs = torch.randn(4, 5, 5, 5)  # batch=4, channels=5, 5x5
    latent = encoder(obs)
    assert latent.shape == (4, 64), f"Wrong shape: {latent.shape}"
    
    # Test gradient flow
    loss = latent.sum()
    loss.backward()
    assert all(p.grad is not None for p in encoder.parameters())
    
    print("  ✓ Observation encoder tests passed")


def test_message_encoder():
    """Test message encoder with Gumbel-Softmax."""
    print("Testing Message Encoder...")
    
    encoder = MessageEncoder(latent_dim=64, vocab_size=8, msg_length=4, hidden_dim=128)
    
    # Test forward pass (training mode)
    encoder.train()
    latent = torch.randn(4, 64)
    msg_onehot, msg_indices = encoder(latent, temperature=1.0)
    
    assert msg_onehot.shape == (4, 4, 8), f"Wrong onehot shape: {msg_onehot.shape}"
    assert msg_indices.shape == (4, 4), f"Wrong indices shape: {msg_indices.shape}"
    
    # Check one-hot property (approximately, due to soft sampling)
    sums = msg_onehot.sum(dim=-1)
    assert torch.allclose(sums, torch.ones_like(sums), atol=0.1), "One-hot sums should be ~1"
    
    # Test inference mode (hard argmax)
    encoder.eval()
    msg_onehot_hard, msg_indices_hard = encoder(latent, temperature=0.1)
    assert msg_onehot_hard.shape == (4, 4, 8)
    
    # Hard one-hot should be exact
    sums_hard = msg_onehot_hard.sum(dim=-1)
    assert torch.allclose(sums_hard, torch.ones_like(sums_hard)), "Hard one-hot should sum to 1"
    
    # Gradient flow
    encoder.train()
    msg_onehot_grad, _ = encoder(torch.randn(2, 64, requires_grad=True), temperature=1.0)
    loss = msg_onehot_grad.sum()
    loss.backward()
    
    print("  ✓ Message encoder tests passed")


def test_mdl_agent():
    """Test full agent forward pass."""
    print("Testing MDL Agent...")
    
    agent = MDLAgent(
        num_channels=5, view_size=5, latent_dim=64,
        hidden_dim=128, vocab_size=8, msg_length=4, num_actions=5
    )
    
    # Test forward pass
    obs = torch.randn(4, 5, 5, 5)
    other_msgs = torch.randn(4, 3, 4, 8)  # 3 other agents, 4 symbols, vocab 8
    
    result = agent(obs, other_msgs, temperature=1.0)
    
    assert 'action_logits' in result
    assert 'message' in result
    assert 'msg_indices' in result
    assert 'latent' in result
    assert 'context' in result
    
    assert result['action_logits'].shape == (4, 5)
    assert result['message'].shape == (4, 4, 8)
    assert result['msg_indices'].shape == (4, 4)
    assert result['latent'].shape == (4, 64)
    assert result['context'].shape == (4, 64)
    
    # Test gradient flow
    loss = result['action_logits'].sum() + result['message'].sum()
    loss.backward()
    
    # Count parameters
    total_params = sum(p.numel() for p in agent.parameters())
    assert total_params > 1000, f"Too few parameters: {total_params}"
    
    print(f"  Total parameters: {total_params:,}")
    print("  ✓ MDL Agent tests passed")


def test_mdl_loss():
    """Test MDL loss computation."""
    print("Testing MDL Loss...")
    
    loss_fn = MDLLoss(beta=1.0, lambda_mdl=0.5, alpha_entropy=0.1)
    
    # Create test data
    batch_size = 32
    msg_length = 4
    vocab_size = 8
    
    # Soft message probabilities (must require grad for backward)
    msg_probs = torch.softmax(torch.randn(batch_size, msg_length, vocab_size), dim=-1).requires_grad_(True)
    rewards = torch.randn(batch_size)
    
    losses = loss_fn(msg_probs, rewards)
    
    assert 'total' in losses
    assert 'coordination' in losses
    assert 'mutual_info' in losses
    assert 'symbol_entropy' in losses
    
    # Losses should be finite
    for key, val in losses.items():
        assert torch.isfinite(val), f"Non-finite loss in {key}: {val}"
    
    # Total should be differentiable
    losses['total'].backward()
    
    print(f"  Coordination loss: {losses['coordination'].item():.4f}")
    print(f"  Mutual info: {losses['mutual_info'].item():.4f}")
    print(f"  Symbol entropy: {losses['symbol_entropy'].item():.4f}")
    print("  ✓ MDL Loss tests passed")


def test_language_analyzer():
    """Test language analysis metrics."""
    print("Testing Language Analyzer...")
    
    analyzer = LanguageAnalyzer(vocab_size=8, msg_length=4)
    
    # Create synthetic "language" data
    np.random.seed(42)
    
    # Compositional language: position 0 encodes room, position 1 encodes color
    messages = []
    meanings = []
    
    for room in range(4):
        for color in range(4):
            for _ in range(10):
                # Compositional: room → symbol[0], color → symbol[1]
                msg = [room, color, np.random.randint(0, 8), np.random.randint(0, 8)]
                messages.append(msg)
                meanings.append(np.array([room, color], dtype=float))
    
    # Test topographic similarity
    ts = analyzer.topographic_similarity(meanings, messages)
    assert -1 <= ts <= 1, f"Topographic similarity out of range: {ts}"
    print(f"  Topographic similarity: {ts:.3f}")
    
    # Test Zipf analysis
    zipf = analyzer.zipf_analysis(messages)
    assert 'exponent' in zipf
    assert 'r_squared' in zipf
    print(f"  Zipf exponent: {zipf['exponent']:.3f}")
    
    # Test information density
    density = analyzer.information_density(messages)
    assert 0 <= density <= 1, f"Density out of range: {density}"
    print(f"  Information density: {density:.3f}")
    
    # Test symbol discreteness
    # Create "soft" messages (probabilities)
    msg_probs = []
    for msg in messages:
        probs = np.zeros((4, 8))
        for pos, sym in enumerate(msg):
            probs[pos, sym] = 0.9
            probs[pos, :] += 0.1 / 8  # small noise
        probs = probs / probs.sum(axis=1, keepdims=True)
        msg_probs.append(probs)
    
    discreteness = analyzer.symbol_discreteness(msg_probs)
    assert 0 <= discreteness <= 1
    print(f"  Symbol discreteness: {discreteness:.3f}")
    
    # Test context sensitivity
    contexts = {
        'room_0': [m for m, mean in zip(messages, meanings) if mean[0] == 0],
        'room_1': [m for m, mean in zip(messages, meanings) if mean[0] == 1],
    }
    cs = analyzer.context_sensitivity(contexts)
    print(f"  Context sensitivity: {cs:.3f}")
    
    # Test full analysis
    results = analyzer.full_analysis(messages, meanings, msg_probs, contexts)
    report = analyzer.generate_report(results)
    assert len(report) > 100
    
    print("  ✓ Language analyzer tests passed")


def test_training_smoke():
    """Smoke test for training loop (1 episode)."""
    print("Testing Training Loop (smoke test)...")
    
    # Minimal config
    import yaml
    config = {
        'environment': {'grid_size': 8, 'num_agents': 2, 'num_objects': 2,
                       'view_radius': 2, 'max_episode_steps': 10},
        'agent': {'latent_dim': 32, 'hidden_dim': 64, 'num_actions': 5},
        'communication': {'vocab_size': 4, 'msg_length': 2,
                         'temperature_start': 2.0, 'temperature_end': 0.5,
                         'temperature_decay': 0.99},
        'training': {'num_episodes': 1, 'batch_size': 8, 'lr_actor': 1e-3,
                    'lr_comm': 1e-3, 'beta': 1.0, 'lambda_mdl': 0.5,
                    'alpha_entropy': 0.1, 'gamma': 0.99, 'max_grad_norm': 1.0,
                    'seed': 42, 'device': 'cpu', 'log_interval': 1,
                    'save_interval': 1000, 'eval_interval': 1000},
        'output': {'checkpoint_dir': '/tmp/test_ckpt', 'log_dir': '/tmp/test_log',
                  'analysis_dir': '/tmp/test_analysis'},
    }
    
    os.makedirs('/tmp/test_ckpt', exist_ok=True)
    os.makedirs('/tmp/test_log', exist_ok=True)
    
    config_path = '/tmp/test_config.yaml'
    with open(config_path, 'w') as f:
        yaml.dump(config, f)
    
    from train import CommunicationTrainer
    
    trainer = CommunicationTrainer(config_path)
    
    # Run one episode
    metrics = trainer.run_episode(structured=False)
    
    assert 'total_reward' in metrics
    assert 'messages' in metrics
    assert 'temperature' in metrics
    assert len(metrics['messages']) > 0
    
    print(f"  Episode reward: {metrics['total_reward']:.2f}")
    print(f"  Messages collected: {len(metrics['messages'])}")
    print(f"  Temperature: {metrics['temperature']:.4f}")
    
    # Cleanup
    import shutil
    shutil.rmtree('/tmp/test_ckpt', ignore_errors=True)
    shutil.rmtree('/tmp/test_log', ignore_errors=True)
    
    print("  ✓ Training smoke test passed")


def test_integration():
    """Full integration test: train for a few episodes and analyze."""
    print("Testing Integration (train + analyze)...")
    
    # Short training run
    agent = MDLAgent(num_channels=5, view_size=5, latent_dim=32,
                     hidden_dim=64, vocab_size=4, msg_length=2, num_actions=5)
    
    env = StructuredGridWorld(grid_size=8, num_agents=2, num_objects=2,
                             view_radius=2, max_steps=5, seed=123)
    
    loss_fn = MDLLoss(beta=1.0, lambda_mdl=0.5, alpha_entropy=0.1)
    optimizer = torch.optim.Adam(agent.parameters(), lr=1e-3)
    
    all_messages = []
    
    for ep in range(5):
        obs_dict = env.reset()
        obs_list = [obs_dict[i] for i in sorted(obs_dict.keys())]
        obs_tensor = torch.FloatTensor(np.stack(obs_list)).permute(0, 3, 1, 2)
        
        latent = agent.encode_observation(obs_tensor)
        msg_onehot, msg_indices = agent.encode_message(latent, temperature=1.0)
        
        # Fake reward
        reward = torch.tensor([1.0])
        
        losses = loss_fn(msg_onehot, reward)
        optimizer.zero_grad()
        losses['total'].backward()
        optimizer.step()
        
        all_messages.extend(msg_indices.detach().numpy().tolist())
    
    # Analyze
    analyzer = LanguageAnalyzer(vocab_size=4, msg_length=2)
    results = analyzer.full_analysis(all_messages)
    
    assert 'zipf' in results
    assert 'information_density' in results
    
    print(f"  Messages: {all_messages[:5]}...")
    print(f"  Zipf exponent: {results['zipf']['exponent']:.3f}")
    print(f"  Info density: {results['information_density']:.3f}")
    print("  ✓ Integration test passed")


def run_all_tests():
    """Run all tests."""
    print("=" * 60)
    print("MDL EMERGENT LANGUAGE — TEST SUITE")
    print("=" * 60)
    print()
    
    tests = [
        test_environment,
        test_observation_encoder,
        test_message_encoder,
        test_mdl_agent,
        test_mdl_loss,
        test_language_analyzer,
        test_training_smoke,
        test_integration,
    ]
    
    passed = 0
    failed = 0
    
    for test_fn in tests:
        try:
            test_fn()
            passed += 1
        except Exception as e:
            print(f"  ✗ {test_fn.__name__} FAILED: {e}")
            import traceback
            traceback.print_exc()
            failed += 1
        print()
    
    print("=" * 60)
    print(f"Results: {passed} passed, {failed} failed, {passed + failed} total")
    print("=" * 60)
    
    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
