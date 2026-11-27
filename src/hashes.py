"""
Hash function definitions (Tiers 1-3) and balanced dataset generation
for exploring ML learnability limits on 128-bit hexadecimal hashes.
"""

import codecs
import hashlib
import re
import string
import zlib
from typing import Callable, Dict, List

import numpy as np
import pandas as pd
from Crypto.Hash import MD4

# Official FNV-1a 128-bit constants
FNV1A_128_OFFSET = 0x6C62272E07BB014262B821756295C58D
FNV1A_128_PRIME = 0x0000000001000000000000000000013B
MASK_128 = (1 << 128) - 1


# ==========================================
# 1. Input Generators (3 patterns)
# ==========================================
def generate_random_inputs(n: int, seed: int = 42) -> List[str]:
    """Generate n unique random ASCII strings (length 8..32)."""
    rng = np.random.default_rng(seed)
    alphabet = np.array(list(string.ascii_letters + string.digits + "!@#$%^&*_-"))
    seen = set()
    results: List[str] = []

    while len(results) < n:
        length = int(rng.integers(8, 33))
        candidate = "".join(rng.choice(alphabet, size=length))
        if candidate not in seen:
            seen.add(candidate)
            results.append(candidate)

    return results


def generate_password_like_inputs(n: int, seed: int = 42) -> List[str]:
    """Generate n unique structured password-like strings (e.g., 'Summer4821!')."""
    rng = np.random.default_rng(seed)
    words = [
        "admin", "welcome", "summer", "winter", "dragon", "shadow", "coffee",
        "planet", "chico", "matrix", "cipher", "secret", "purple", "golden",
        "monkey", "soccer", "guitar", "forest", "rocket", "silver",
    ]
    symbols = ["", "!", "@", "#", "_", "2025", "2026", "123"]
    seen = set()
    results: List[str] = []

    while len(results) < n:
        word = words[int(rng.integers(0, len(words)))]
        if rng.random() < 0.5:
            word = word.capitalize()
        num = int(rng.integers(0, 100000))
        sym = symbols[int(rng.integers(0, len(symbols)))]
        candidate = f"{word}{num}{sym}"
        if candidate not in seen:
            seen.add(candidate)
            results.append(candidate)

    return results


def generate_sequential_inputs(n: int) -> List[str]:
    """Generate n sequential strings: 'user_000000', 'user_000001', ..."""
    return [f"user_{i:06d}" for i in range(n)]


# ==========================================
# 2. Tier 1: Custom Non-Random Functions (Sanity Check)
# ==========================================
def rot13_hex128(text: str) -> str:
    """Apply ROT13, convert UTF-8 bytes to hex, and repeat/slice to 32 hex chars."""
    hex_str = codecs.encode(text, "rot_13").encode("utf-8").hex()
    if not hex_str:
        hex_str = "00"
    repeated = hex_str * ((32 // len(hex_str)) + 1)
    return repeated[:32]


def weak_poly128(text: str) -> str:
    """Simple polynomial rolling hash mod 2^128."""
    h = 0
    for b in text.encode("utf-8"):
        h = (h * 31 + b) & MASK_128
    return f"{h:032x}"


def biased_mix128(text: str) -> str:
    """Deliberately biased 16-byte mixing function (MSB of every byte cleared)."""
    buf = bytearray((i * 17) & 0x7F for i in range(16))
    for idx, b in enumerate(text.encode("utf-8")):
        pos = idx % 16
        buf[pos] = ((buf[pos] ^ b) + idx) & 0x7F
    return buf.hex()


# ==========================================
# 3. Tier 2: Simple Non-Cryptographic Hashes
# ==========================================
def fnv1a_128(text: str) -> str:
    """FNV-1a 128-bit hash."""
    h = FNV1A_128_OFFSET
    for b in text.encode("utf-8"):
        h ^= b
        h = (h * FNV1A_128_PRIME) & MASK_128
    return f"{h:032x}"


def crc32_128(text: str) -> str:
    """4x domain-separated CRC32 concatenated to 32 hex chars."""
    parts = [
        f"{zlib.crc32(f'{i}:{text}'.encode('utf-8')) & 0xFFFFFFFF:08x}"
        for i in range(4)
    ]
    return "".join(parts)


def adler32_128(text: str) -> str:
    """4x domain-separated Adler-32 concatenated to 32 hex chars."""
    parts = [
        f"{zlib.adler32(f'{i}:{text}'.encode('utf-8')) & 0xFFFFFFFF:08x}"
        for i in range(4)
    ]
    return "".join(parts)


# ==========================================
# 4. Tier 3: Cryptographic Hashes
# ==========================================
def md5_hash(text: str) -> str:
    """MD5 128-bit hash."""
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def md4_hash(text: str) -> str:
    """MD4 128-bit hash."""
    return MD4.new(text.encode("utf-8")).hexdigest()


def ntlm_hash(text: str) -> str:
    """NTLM hash (MD4 of UTF-16LE encoded input)."""
    return MD4.new(text.encode("utf-16le")).hexdigest()


# ==========================================
# 5. Registry & Dataset Builder
# ==========================================
TIER_FUNCTIONS: Dict[str, Dict[str, Callable[[str], str]]] = {
    "tier1": {
        "rot13_hex128": rot13_hex128,
        "weak_poly128": weak_poly128,
        "biased_mix128": biased_mix128,
    },
    "tier2": {
        "fnv1a_128": fnv1a_128,
        "crc32_128": crc32_128,
        "adler32_128": adler32_128,
    },
    "tier3": {
        "md5": md5_hash,
        "md4": md4_hash,
        "ntlm": ntlm_hash,
    },
}

INPUT_GENERATORS: Dict[str, Callable[..., List[str]]] = {
    "random": generate_random_inputs,
    "password": generate_password_like_inputs,
    "sequential": generate_sequential_inputs,
}


def build_dataset(
    tier: str,
    input_type: str,
    n_per_class: int = 2000,
    seed: int = 42,
) -> pd.DataFrame:
    """Build a balanced dataset for a given tier and input distribution.

    Each class receives disjoint plaintext inputs to prevent cross-class leakage.
    """
    if tier not in TIER_FUNCTIONS:
        raise ValueError(f"Unknown tier: {tier}")
    if input_type not in INPUT_GENERATORS:
        raise ValueError(f"Unknown input_type: {input_type}")

    funcs = TIER_FUNCTIONS[tier]
    gen = INPUT_GENERATORS[input_type]

    total_n = n_per_class * len(funcs)
    inputs = gen(total_n) if input_type == "sequential" else gen(total_n, seed=seed)

    rows = []
    for idx, (label, fn) in enumerate(funcs.items()):
        class_inputs = inputs[idx * n_per_class : (idx + 1) * n_per_class]
        for text in class_inputs:
            rows.append(
                {
                    "hash": fn(text),
                    "label": label,
                    "tier": tier,
                    "input_type": input_type,
                }
            )

    return pd.DataFrame(rows)


# ==========================================
# Verification Script (Step 2 Check)
# ==========================================
if __name__ == "__main__":
    hex_pattern = re.compile(r"^[0-9a-f]{32}$")
    sample = "example_password_123"

    print("=== 1. Format Check (All 9 Algorithms) ===")
    for tier_name, funcs in TIER_FUNCTIONS.items():
        for name, fn in funcs.items():
            out = fn(sample)
            assert hex_pattern.match(out), f"Format error in {name}: {out}"
            print(f"[{tier_name}] {name:<14} -> {out}")

    print("\n=== 2. Dataset Check ===")
    for tier_name in TIER_FUNCTIONS:
        for inp_type in INPUT_GENERATORS:
            df = build_dataset(tier_name, inp_type, n_per_class=100, seed=42)
            assert len(df) == 300
            assert df["hash"].str.match(hex_pattern).all()
        print(f"{tier_name}: all 3 input types verified (300 rows each)")

    print("\nStep 2 Verification PASSED!")