"""
Language Analysis Module

Computes metrics for evaluating emergent language structure:
  1. Topographic Similarity (compositionality measure)
  2. Zipf's Law (hierarchical structure)
  3. Symbol Discreteness (entropy-based)
  4. Context Sensitivity (same meaning → same symbols?)
  5. Information Density (bits per symbol)
"""

import numpy as np
from scipy.spatial.distance import cosine as cosine_dist
from scipy.stats import spearmanr
from collections import Counter, defaultdict
from typing import Dict, List, Tuple, Optional
import json


class LanguageAnalyzer:
    """Analyze emergent language structure."""
    
    def __init__(self, vocab_size: int = 8, msg_length: int = 4):
        self.vocab_size = vocab_size
        self.msg_length = msg_length
    
    def topographic_similarity(self, meanings: List[np.ndarray],
                                messages: List[List[int]]) -> float:
        """
        Compute topographic similarity — the correlation between
        meaning distance and message distance.
        
        High topographic similarity means similar meanings get similar
        messages → compositional language structure.
        
        This is the standard measure from Kirby et al. (2008).
        
        Args:
            meanings: List of semantic vectors (e.g., object positions)
            messages: List of symbol sequences
        
        Returns:
            Spearman correlation between meaning distances and message distances
        """
        if len(meanings) < 10:
            return 0.0
        
        n = len(meanings)
        # Sample pairs (n can be large)
        max_pairs = min(5000, n * (n - 1) // 2)
        
        meaning_dists = []
        message_dists = []
        
        indices = np.random.choice(n, size=min(n, 100), replace=False)
        
        for i in range(len(indices)):
            for j in range(i + 1, len(indices)):
                idx_i, idx_j = indices[i], indices[j]
                
                # Meaning distance (Euclidean)
                m_dist = np.linalg.norm(meanings[idx_i] - meanings[idx_j])
                
                # Message distance (edit distance or Hamming)
                msg_dist = self._message_distance(messages[idx_i], messages[idx_j])
                
                meaning_dists.append(m_dist)
                message_dists.append(msg_dist)
                
                if len(meaning_dists) >= max_pairs:
                    break
            if len(meaning_dists) >= max_pairs:
                break
        
        if len(meaning_dists) < 5:
            return 0.0
        
        correlation, p_value = spearmanr(meaning_dists, message_dists)
        
        return correlation if not np.isnan(correlation) else 0.0
    
    def _message_distance(self, msg1: List[int], msg2: List[int]) -> float:
        """Compute distance between two messages."""
        # Hamming distance normalized by length
        if len(msg1) != len(msg2):
            return 1.0
        
        mismatches = sum(1 for a, b in zip(msg1, msg2) if a != b)
        return mismatches / len(msg1)
    
    def zipf_analysis(self, messages: List[List[int]]) -> Dict:
        """
        Analyze if the emergent language follows Zipf's law.
        
        Zipf's law: frequency of the r-th most common symbol ∝ 1/r^α
        
        Natural languages have α ≈ 1. Random communication has α ≈ 0.
        """
        # Count symbol frequencies
        symbol_counts = Counter()
        for msg in messages:
            for sym in msg:
                symbol_counts[sym] += 1
        
        if len(symbol_counts) < 2:
            return {'exponent': 0.0, 'r_squared': 0.0, 'frequencies': {}}
        
        # Sort by frequency
        sorted_counts = sorted(symbol_counts.values(), reverse=True)
        ranks = np.arange(1, len(sorted_counts) + 1)
        freqs = np.array(sorted_counts, dtype=float)
        
        # Fit log-log linear model
        log_ranks = np.log(ranks)
        log_freqs = np.log(freqs)
        
        coeffs = np.polyfit(log_ranks, log_freqs, 1)
        slope = coeffs[0]
        
        # R²
        predicted = np.polyval(coeffs, log_ranks)
        ss_res = np.sum((log_freqs - predicted) ** 2)
        ss_tot = np.sum((log_freqs - log_freqs.mean()) ** 2)
        r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 0
        
        return {
            'exponent': -slope,  # Zipf exponent (positive)
            'r_squared': r_squared,
            'frequencies': dict(symbol_counts),
            'num_unique_symbols': len(symbol_counts),
        }
    
    def symbol_discreteness(self, msg_probs: List[np.ndarray]) -> float:
        """
        Measure how discrete the symbols are.
        
        If symbols are truly discrete, each position should have
        low entropy (one symbol dominates).
        
        Returns: average entropy per symbol position (lower = more discrete)
        """
        if not msg_probs:
            return 1.0
        
        # msg_probs: list of (msg_length, vocab_size) probability arrays
        stacked = np.stack(msg_probs)  # (N, L, V)
        mean_probs = stacked.mean(axis=0)  # (L, V)
        
        # Entropy per position
        entropies = []
        for pos in range(mean_probs.shape[0]):
            probs = mean_probs[pos]
            probs = probs / (probs.sum() + 1e-8)
            entropy = -np.sum(probs * np.log(probs + 1e-8))
            entropies.append(entropy)
        
        # Max possible entropy
        max_entropy = np.log(self.vocab_size)
        
        # Normalized: 0 = perfectly discrete, 1 = perfectly uniform
        return np.mean(entropies) / max_entropy
    
    def context_sensitivity(self, contexts: Dict[str, List[List[int]]]) -> float:
        """
        Measure how much messages vary within the same context.
        
        Low context sensitivity = consistent use of symbols for same meanings.
        """
        if not contexts:
            return 1.0
        
        variances = []
        for ctx, msgs in contexts.items():
            if len(msgs) < 3:
                continue
            
            # Convert to array
            arr = np.array(msgs)
            # Variance per position
            pos_var = arr.var(axis=0).mean()
            variances.append(pos_var)
        
        if not variances:
            return 1.0
        
        # Normalize by max possible variance (uniform distribution)
        max_var = (self.vocab_size ** 2 - 1) / 12  # variance of uniform discrete
        
        return np.mean(variances) / max_var
    
    def information_density(self, messages: List[List[int]]) -> float:
        """
        Compute information density: bits per symbol.
        
        If all symbols are used equally: log2(K) bits/symbol (maximum)
        If only one symbol is used: 0 bits/symbol (minimum)
        """
        if not messages:
            return 0.0
        
        # Flatten all symbols
        all_symbols = [sym for msg in messages for sym in msg]
        counts = Counter(all_symbols)
        total = len(all_symbols)
        
        # Shannon entropy
        entropy = 0.0
        for count in counts.values():
            p = count / total
            if p > 0:
                entropy -= p * np.log2(p)
        
        # Normalize by maximum entropy
        max_entropy = np.log2(self.vocab_size)
        
        return entropy / max_entropy if max_entropy > 0 else 0.0
    
    def full_analysis(self, messages: List[List[int]],
                      meanings: Optional[List[np.ndarray]] = None,
                      msg_probs: Optional[List[np.ndarray]] = None,
                      contexts: Optional[Dict[str, List[List[int]]]] = None) -> Dict:
        """Run all analyses."""
        results = {
            'zipf': self.zipf_analysis(messages),
            'information_density': self.information_density(messages),
        }
        
        if meanings:
            results['topographic_similarity'] = self.topographic_similarity(meanings, messages)
        
        if msg_probs:
            results['symbol_discreteness'] = self.symbol_discreteness(msg_probs)
        
        if contexts:
            results['context_sensitivity'] = self.context_sensitivity(contexts)
        
        return results
    
    def generate_report(self, results: Dict) -> str:
        """Generate a human-readable analysis report."""
        lines = [
            "=" * 60,
            "EMERGENT LANGUAGE ANALYSIS REPORT",
            "=" * 60,
            "",
        ]
        
        if 'zipf' in results:
            zipf = results['zipf']
            lines.append(f"ZIPF'S LAW ANALYSIS:")
            lines.append(f"  Exponent: {zipf['exponent']:.3f} (natural language ≈ 1.0, random ≈ 0)")
            lines.append(f"  R² fit: {zipf['r_squared']:.3f}")
            lines.append(f"  Unique symbols: {zipf['num_unique_symbols']}")
            lines.append("")
        
        if 'topographic_similarity' in results:
            ts = results['topographic_similarity']
            lines.append(f"TOPOGRAPHIC SIMILARITY (Compositionality):")
            lines.append(f"  Score: {ts:.3f} (0=random, 1=perfectly compositional)")
            quality = "EXCELLENT" if ts > 0.5 else "GOOD" if ts > 0.3 else "MODERATE" if ts > 0.1 else "LOW"
            lines.append(f"  Quality: {quality}")
            lines.append("")
        
        if 'symbol_discreteness' in results:
            sd = results['symbol_discreteness']
            lines.append(f"SYMBOL DISCRETENESS:")
            lines.append(f"  Normalized entropy: {sd:.3f} (0=discrete, 1=continuous)")
            quality = "DISCRETE" if sd < 0.3 else "SEMI-DISCRETE" if sd < 0.6 else "CONTINUOUS"
            lines.append(f"  Quality: {quality}")
            lines.append("")
        
        if 'information_density' in results:
            id_val = results['information_density']
            lines.append(f"INFORMATION DENSITY:")
            lines.append(f"  Bits per symbol: {id_val:.3f} (0=degenerate, 1=maximal)")
            lines.append("")
        
        if 'context_sensitivity' in results:
            cs = results['context_sensitivity']
            lines.append(f"CONTEXT SENSITIVITY:")
            lines.append(f"  Variance ratio: {cs:.3f} (0=consistent, 1=random)")
            lines.append("")
        
        lines.append("=" * 60)
        
        return "\n".join(lines)


def load_and_analyze(metrics_path: str, checkpoint_path: str):
    """Load training data and run analysis."""
    with open(metrics_path, 'r') as f:
        metrics = json.load(f)
    
    analyzer = LanguageAnalyzer()
    
    # Extract messages from metrics
    if 'messages' in metrics:
        messages = [m['msg_indices'] for m in metrics['messages']]
        results = analyzer.full_analysis(messages)
        print(analyzer.generate_report(results))
    
    return results
