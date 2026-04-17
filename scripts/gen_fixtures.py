#!/usr/bin/env python3
"""Generate binary fixture files for kernel correctness tests.

Writes four .bin files to tests/fixtures/, each containing:
    [M*K floats of A]  [K*N floats of B]  [M*N floats of C_reference]

all in little-endian FP32, no header. The test loader (C++) knows the
shape of each fixture by its filename and hard-coded dimensions.

Run once, check outputs into git:
    python3 scripts/gen_fixtures.py
"""
import numpy as np
from pathlib import Path

SEED = 42
OUT = Path(__file__).resolve().parent.parent / "tests" / "fixtures"

# (name, M, N, K)
FIXTURES = [
    ("tiny",     1,   64,   64),
    ("mlp",     32, 3072,  768),
    ("square", 512,  512,  512),
    ("long_k",  64,   64, 4096),
]

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    for name, M, N, K in FIXTURES:
        A = rng.standard_normal((M, K), dtype=np.float32)
        B = rng.standard_normal((K, N), dtype=np.float32)
        C = (A @ B).astype(np.float32)
        blob = np.concatenate([A.reshape(-1), B.reshape(-1), C.reshape(-1)])
        blob.astype(np.float32).tofile(OUT / f"{name}.bin")
        print(f"{name}: M={M} N={N} K={K}  ->  {OUT / (name + '.bin')}  "
              f"({blob.nbytes:,} bytes)")

if __name__ == "__main__":
    main()
