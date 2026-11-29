"""Reproducible salt-and-pepper noise generation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class NoiseRealization:
    noisy: np.ndarray
    event_mask: np.ndarray
    effective_mask: np.ndarray
    salt_mask: np.ndarray
    pepper_mask: np.ndarray
    nominal_rate: float
    effective_rate: float
    seed: int


def inject_fixed_salt_pepper(
    image: np.ndarray,
    rate: float,
    seed: int,
) -> NoiseRealization:
    """Inject exactly floor(rate * image.size) impulse events.

    This is the Bernoulli salt-and-pepper model conditioned on a fixed event
    count.  Salt and pepper counts differ by at most one; for odd counts the
    extra event is assigned using the same deterministic RNG stream.
    """
    x = np.asarray(image, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("image must be a two-dimensional grayscale array")
    if not np.all(np.isfinite(x)) or np.min(x) < 0.0 or np.max(x) > 1.0:
        raise ValueError("image values must be finite and lie in [0, 1]")
    if not 0.0 <= rate <= 1.0:
        raise ValueError("rate must lie in [0, 1]")

    rng = np.random.default_rng(int(seed))
    count = int(np.floor(rate * x.size))
    chosen = rng.choice(x.size, size=count, replace=False)
    rng.shuffle(chosen)

    n_salt = count // 2
    if count % 2 and bool(rng.integers(0, 2)):
        n_salt += 1
    salt_idx = chosen[:n_salt]
    pepper_idx = chosen[n_salt:]

    noisy = x.copy().reshape(-1)
    noisy[salt_idx] = 1.0
    noisy[pepper_idx] = 0.0
    noisy = noisy.reshape(x.shape)

    event = np.zeros(x.size, dtype=bool)
    salt = np.zeros(x.size, dtype=bool)
    pepper = np.zeros(x.size, dtype=bool)
    event[chosen] = True
    salt[salt_idx] = True
    pepper[pepper_idx] = True
    event = event.reshape(x.shape)
    salt = salt.reshape(x.shape)
    pepper = pepper.reshape(x.shape)
    effective = event & (noisy != x)

    return NoiseRealization(
        noisy=noisy,
        event_mask=event,
        effective_mask=effective,
        salt_mask=salt,
        pepper_mask=pepper,
        nominal_rate=count / x.size,
        effective_rate=float(np.mean(effective)),
        seed=int(seed),
    )


def derived_seed(
    master_seed: int,
    phase_id: int,
    image_id: int,
    rate_code: int,
    replicate: int,
) -> int:
    """Return an order-independent 64-bit seed from an experiment key."""
    seq = np.random.SeedSequence(
        [int(master_seed), int(phase_id), int(image_id), int(rate_code), int(replicate)]
    )
    return int(seq.generate_state(1, dtype=np.uint64)[0])
