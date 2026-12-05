"""Generate clipforge's sound effects procedurally (no third-party audio).

The files in assets/sfx are synthesised from noise and sine waves by this script,
so they are original works, dedicated to the public domain (CC0). Re-run to regenerate:  python scripts/make_sfx.py
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

SR = 48000
OUT = Path(__file__).resolve().parent.parent / "assets" / "sfx"


def _write(name: str, x: np.ndarray) -> None:
    x = x / (np.max(np.abs(x)) + 1e-9) * 0.89
    stereo = np.stack([x, x], axis=1)
    data = (stereo * 32767).astype("<i2").tobytes()
    OUT.mkdir(parents=True, exist_ok=True)
    with wave.open(str(OUT / name), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(data)
    print("wrote", OUT / name)


def _bandpass_sweep(noise: np.ndarray, f0: float, f1: float) -> np.ndarray:
    """Time-varying one-pole band-pass (state-variable filter) sweeping f0 -> f1."""
    n = len(noise)
    freqs = np.geomspace(f0, f1, n)
    q = 1.6
    low = band = 0.0
    out = np.empty(n)
    for i in range(n):
        f = 2 * np.sin(np.pi * freqs[i] / SR)
        high = noise[i] - low - band / q
        band += f * high
        low += f * band
        out[i] = band
    return out


def whoosh(dur: float = 0.45, rising: bool = True) -> np.ndarray:
    rng = np.random.default_rng(7 if rising else 11)
    n = int(SR * dur)
    t = np.linspace(0, 1, n)
    x = _bandpass_sweep(rng.standard_normal(n), 300, 5000) if rising else \
        _bandpass_sweep(rng.standard_normal(n), 4500, 250)
    env = np.sin(np.pi * t) ** 1.5 * (t ** 0.3 if rising else (1 - t) ** 0.3 + 0.2)
    return x * env


def pop(dur: float = 0.12) -> np.ndarray:
    n = int(SR * dur)
    t = np.arange(n) / SR
    freq = 900 * np.exp(-t * 28) + 180  # quick downward pitch glide
    phase = 2 * np.pi * np.cumsum(freq) / SR
    env = np.exp(-t * 38) * (1 - np.exp(-t * 2000))
    click = np.random.default_rng(3).standard_normal(n) * np.exp(-t * 900) * 0.25
    return np.sin(phase) * env + click


if __name__ == "__main__":
    _write("whoosh.wav", whoosh(0.45, rising=True))
    _write("whoosh_out.wav", whoosh(0.4, rising=False))
    _write("pop.wav", pop())
