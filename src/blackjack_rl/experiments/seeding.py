"""Deterministic, named random-number streams for the study.

Every stochastic component derives its seed from the public run seed and
a descriptive stream name. Card dealing, algorithm randomness,
evaluation, and diagnostics receive separate pseudorandom sequences.
Reusing the seeds reproduces their random draws in a fixed software
environment; complete training repeatability also depends on numerical
operations and hardware.
"""

from __future__ import annotations

import hashlib

SEED_SCHEME_ID = "named_sha256"
# Fixed study label included in every random-seed calculation.
# Keep its value constant when reproducing a study.
RANDOM_STREAM_NAMESPACE = "blackjack_random_streams"
MAX_SEED = 2**32 - 1


def derive_seed(base_seed: int, stream: str, index: int | None = None) -> int:
    """Return a stable 32-bit seed for one named stream.

    Python's randomized ``hash`` is deliberately not used because it
    changes between interpreter processes. SHA-256 gives the same result
    on every platform. The optional index is useful
    for checkpoint-specific streams.
    """

    if isinstance(base_seed, bool) or not isinstance(base_seed, int):
        raise TypeError("base_seed must be an integer")
    if not stream or not isinstance(stream, str):
        raise ValueError("stream must be a nonempty string")
    if index is not None and (isinstance(index, bool) or not isinstance(index, int)):
        raise TypeError("index must be an integer or None")

    payload = f"{RANDOM_STREAM_NAMESPACE}|{base_seed}|{stream}|{index}".encode()
    value = int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")
    # Keep component seeds below MAX_SEED for downstream library compatibility.
    # Map the upper endpoint to zero and check the full study manifest for collisions.
    return 0 if value == MAX_SEED else value


def assert_unique_derived_seeds(
    requests: list[tuple[int, str, int | None]],
) -> dict[tuple[int, str, int | None], int]:
    """Derive a finalized seed manifest and reject unintended collisions.

    Repeated requests are allowed and represent deliberate stream
    sharing. Distinct requests must not map to the same
    32-bit component seed.
    """

    unique_requests = list(dict.fromkeys(requests))
    derived = {
        request: derive_seed(request[0], request[1], request[2])
        for request in unique_requests
    }
    reverse: dict[int, tuple[int, str, int | None]] = {}
    for request, value in derived.items():
        previous = reverse.get(value)
        if previous is not None and previous != request:
            raise RuntimeError(
                "derived-seed collision between "
                f"{previous!r} and {request!r}: {value}"
            )
        reverse[value] = request
    return derived
