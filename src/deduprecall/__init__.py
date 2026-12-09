"""Alert signature table backing the overnight merge pass.

A signature is kept only when the labelled history shows it is strongly
enriched in real alerts (y == 1) versus noise (y == 0).  Frequency alone is
not evidence: under load the shared/noise signatures recur as often as the
real ones, so a frequency-ranked table grows without bound and starts
swallowing unrelated alerts.  The learned table is a bounded set of
discriminative signatures, which keeps the serialized payload inside its
budget regardless of catalog size or batch count.

Scoring is membership-based and order-independent, so the same alert reported
by two collectors with fields in different orders still merges into one.
"""

from __future__ import annotations

import struct

_MAGIC = b"S20Q"
_HEADER = 6
# Keep a signature when it appears in at least this many positive samples...
_MIN_SUPPORT = 2
# ...and its positive support is at least this multiple of (negative support + 1).
_ENRICHMENT = 1.5
# Payload budget is 90 bytes: 6-byte header + 2 bytes per signature -> at most 42.
_MAX_KEEP = (90 - _HEADER) // 2


def fit(samples):
    if not samples:
        raise ValueError("samples are required")
    # Per-sample occurrence counts: one alert contributes at most one count
    # for a signature, so a hot signature repeated inside one batch cannot
    # inflate its own support.
    pos_support = {}
    neg_support = {}
    for item in samples:
        seen = set(item["signatures"])
        target = pos_support if int(item["y"]) == 1 else neg_support
        for raw in seen:
            code = int(raw)
            target[code] = target.get(code, 0) + 1

    candidates = []
    for code in set(pos_support) | set(neg_support):
        positive = pos_support.get(code, 0)
        negative = neg_support.get(code, 0)
        if positive < _MIN_SUPPORT:
            continue
        # The +1 smoothing means a signature must prove itself against
        # unseen negatives instead of getting a free pass when it has
        # simply never been observed in a negative sample.
        if positive < _ENRICHMENT * (negative + 1):
            continue
        score = positive / (negative + 1.0)
        candidates.append((score, positive, code))

    # Bounded table: even if the fingerprint catalog doubles again, the
    # payload cannot grow past its budget.  Ties break deterministically on
    # (support, code) so refits over the same history are byte-identical.
    candidates.sort(key=lambda entry: (-entry[0], -entry[1], entry[2]))
    keep = sorted(code for _, _, code in candidates[:_MAX_KEEP])
    return {"keep": keep}


def score(model, queries):
    keep = set(model["keep"])
    out = []
    for query in queries:
        # Membership over a set ignores field order and duplicates: two
        # collectors reporting one event with shuffled signatures match.
        flag = 0.0
        for raw in query["signatures"]:
            if int(raw) in keep:
                flag = 1.0
                break
        out.append(flag)
    return out


def serialize(model):
    keep = model["keep"]
    parts = [_MAGIC, struct.pack("<H", len(keep))]
    for code in keep:
        parts.append(struct.pack("<H", code))
    return b"".join(parts)


def deserialize(data):
    if len(data) < _HEADER or data[:4] != _MAGIC:
        raise ValueError("bad payload header")
    (count,) = struct.unpack("<H", data[4:6])
    if len(data) != _HEADER + count * 2:
        raise ValueError("bad payload length")
    if count == 0:
        return {"keep": []}
    return {"keep": list(struct.unpack("<" + "H" * count, data[6:]))}
