"""
Statistical feature extraction from 32-character lowercase hexadecimal hashes
(128-bit outputs). Extracts 45 domain-specific features across 5 groups:
  1. Character unigram frequencies (18)
  2. Positional & structural statistics (11)
  3. Entropy & uniformity metrics (6)
  4. Bit-level & byte-level statistics (7)
  5. N-gram summary statistics (3)
"""

from collections import Counter
from typing import Dict, List

import numpy as np
import pandas as pd

HEX_CHARS = "0123456789abcdef"
HEX_TO_INT = {ch: idx for idx, ch in enumerate(HEX_CHARS)}
ALL_BIGRAMS = [a + b for a in HEX_CHARS for b in HEX_CHARS]


def _shannon_entropy(items) -> float:
    """Compute base-2 Shannon entropy for a sequence of discrete symbols."""
    n = len(items)
    if n == 0:
        return 0.0
    counts = Counter(items)
    probs = np.fromiter(counts.values(), dtype=float) / n
    return float(-np.sum(probs * np.log2(probs)))


def extract_single_features(hex_str: str) -> Dict[str, float]:
    """Extract 45 statistical features from a single 32-char lowercase hex string."""
    feats: Dict[str, float] = {}

    # ------------------------------------------
    # 1. Character Unigram Frequencies (18)
    # ------------------------------------------
    char_counts = Counter(hex_str)
    for ch in HEX_CHARS:
        feats[f"char_{ch}_freq"] = char_counts.get(ch, 0) / 32.0

    digit_count = sum(char_counts.get(ch, 0) for ch in "0123456789")
    feats["digit_ratio"] = digit_count / 32.0
    feats["unique_chars"] = float(len(char_counts))

    # ------------------------------------------
    # 2. Positional & Structural Features (11)
    # ------------------------------------------
    vals = np.array([HEX_TO_INT[ch] for ch in hex_str], dtype=float)

    feats["leading_zeros"] = float(len(hex_str) - len(hex_str.lstrip("0")))
    feats["trailing_zeros"] = float(len(hex_str) - len(hex_str.rstrip("0")))

    for i in range(4):
        block = vals[i * 8 : (i + 1) * 8]
        feats[f"block_{i}_mean"] = float(np.mean(block))
        feats[f"block_{i}_std"] = float(np.std(block))

    feats["even_odd_mean_diff"] = float(np.mean(vals[0::2]) - np.mean(vals[1::2]))

    # ------------------------------------------
    # 3. Entropy & Uniformity Metrics (6)
    # ------------------------------------------
    feats["char_entropy"] = _shannon_entropy(hex_str)

    chunk_entropies = [
        _shannon_entropy(hex_str[i * 8 : (i + 1) * 8]) for i in range(4)
    ]
    feats["local_entropy_mean"] = float(np.mean(chunk_entropies))
    feats["local_entropy_min"] = float(np.min(chunk_entropies))
    feats["local_entropy_std"] = float(np.std(chunk_entropies))

    # Chi-squared statistic against uniform expectation (32 / 16 = 2.0 per hex char)
    chi2 = sum(((char_counts.get(ch, 0) - 2.0) ** 2) / 2.0 for ch in HEX_CHARS)
    feats["chi2_uniform"] = float(chi2)

    # Longest run of identical consecutive characters
    max_run = 1
    current_run = 1
    for i in range(1, len(hex_str)):
        if hex_str[i] == hex_str[i - 1]:
            current_run += 1
            if current_run > max_run:
                max_run = current_run
        else:
            current_run = 1
    feats["max_run_length"] = float(max_run)

    # ------------------------------------------
    # 4. Bit-Level & Byte-Level Statistics (7)
    # ------------------------------------------
    bit_str = f"{int(hex_str, 16):0128b}"
    feats["bit_ones_ratio"] = bit_str.count("1") / 128.0
    transitions = sum(1 for i in range(127) if bit_str[i] != bit_str[i + 1])
    feats["bit_transition_rate"] = transitions / 127.0

    byte_vals = np.frombuffer(bytes.fromhex(hex_str), dtype=np.uint8).astype(float)
    feats["byte_mean"] = float(np.mean(byte_vals))
    feats["byte_std"] = float(np.std(byte_vals))
    feats["byte_min"] = float(np.min(byte_vals))
    feats["byte_max"] = float(np.max(byte_vals))

    b_prev, b_next = byte_vals[:-1], byte_vals[1:]
    if np.std(b_prev) == 0.0 or np.std(b_next) == 0.0:
        feats["byte_lag1_autocorr"] = 0.0
    else:
        feats["byte_lag1_autocorr"] = float(np.corrcoef(b_prev, b_next)[0, 1])

    # ------------------------------------------
    # 5. N-gram Summary Statistics (3)
    # ------------------------------------------
    bigrams = [hex_str[i : i + 2] for i in range(31)]
    trigrams = [hex_str[i : i + 3] for i in range(30)]

    feats["unique_bigram_ratio"] = len(set(bigrams)) / 31.0
    feats["bigram_entropy"] = _shannon_entropy(bigrams)
    feats["unique_trigram_ratio"] = len(set(trigrams)) / 30.0

    return feats


def extract_feature_matrix(hashes: pd.Series) -> pd.DataFrame:
    """Extract the 45-feature matrix for a Series/iterable of hex hash strings."""
    records = [extract_single_features(h) for h in hashes]
    return pd.DataFrame(records)


def extract_raw_bigram_matrix(hashes: pd.Series) -> pd.DataFrame:
    """Extract 256-dim raw bigram frequency matrix (for MI feature-selection experiments)."""
    bigram_idx = {bg: i for i, bg in enumerate(ALL_BIGRAMS)}
    mat = np.zeros((len(hashes), len(ALL_BIGRAMS)), dtype=np.float32)

    for row_idx, h in enumerate(hashes):
        for pos in range(31):
            mat[row_idx, bigram_idx[h[pos : pos + 2]]] += 1.0 / 31.0

    cols: List[str] = [f"bg_{bg}" for bg in ALL_BIGRAMS]
    return pd.DataFrame(mat, columns=cols)


# ==========================================
# Verification Script (Step 3 Check)
# ==========================================
if __name__ == "__main__":
    from hashes import build_dataset

    summary_cols = [
        "char_entropy",
        "chi2_uniform",
        "bit_ones_ratio",
        "leading_zeros",
        "even_odd_mean_diff",
        "unique_bigram_ratio",
    ]

    for tier_name in ["tier1", "tier2", "tier3"]:
        df = build_dataset(tier_name, "password", n_per_class=200, seed=42)
        X = extract_feature_matrix(df["hash"])

        assert X.shape == (600, 45), f"Unexpected shape: {X.shape}"
        assert X.isna().sum().sum() == 0, "NaN found in feature matrix!"
        assert not np.isinf(X.values).any(), "Inf found in feature matrix!"

        X_with_label = X.copy()
        X_with_label["label"] = df["label"].values
        print(f"\n=== {tier_name.upper()} (password inputs, mean by class) ===")
        print(X_with_label.groupby("label")[summary_cols].mean().round(3))

    print("\nStep 3 Verification PASSED! (45 features, 0 NaN/Inf)")