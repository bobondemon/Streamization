"""Hypothesis strategies shared by the property tests.

The contract is "any chunking gives the offline output", so the chunking is the generated input:
Hypothesis explores it and, on a failure, shrinks it to the smallest sequence of chunk sizes that
still breaks the stream.
"""
from __future__ import annotations

import os

import hypothesis.strategies as st

MAX_CHUNKS = 24


def examples(default: int) -> int:
    """`max_examples` for a property test; STREAMIZATION_EXAMPLES=2000 turns the same tests into a long search."""
    return int(os.environ.get("STREAMIZATION_EXAMPLES", default))


@st.composite
def chunk_sizes(draw, length: int, hop: int):
    """A list of non-negative chunk sizes summing to `length`.

    Sizes cluster on the values where a stream is most likely to be off by one -- empty, a single
    frame, one below / at / above the minimal hop, a couple of hops, the whole sequence -- with
    uniform sizes in between. Zero-size chunks may appear anywhere, including after the last frame.
    """
    special = sorted({0, 1, max(hop - 1, 0), hop, hop + 1, 2 * hop, length})
    sizes, rest = [], length
    while rest > 0:
        if len(sizes) >= MAX_CHUNKS:             # keep the example small: send what is left at once
            sizes.append(rest)
            break
        c = min(draw(st.one_of(st.sampled_from(special), st.integers(0, 3 * hop + 2), st.integers(0, length))), rest)
        sizes.append(c)
        rest -= c
    sizes += [0] * draw(st.integers(0, 2))
    return sizes


def assume_not_degenerate(outputs, floor: float = 1e-6) -> None:
    """Discard a generated model whose output is (nearly) all zeros -- a ReLU that is dead everywhere.

    `verify_equivalence` refuses to vouch for an output it cannot tell from zeros, and rightly: such a
    model would "stream exactly" under any bug.
    """
    from hypothesis import assume
    assume(all(o.abs().max().item() >= floor for o in outputs if o.is_floating_point() and o.numel()))
