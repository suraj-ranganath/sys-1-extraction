"""Weight JSON answers by field, retaining a fraction of dense completion loss."""

import json
import re

SCALAR = re.compile(
    r'"(?:[^"\\]|\\.)*"|-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?|true|false|null'
)


def value_groups(text, offsets):
    """Return token positions overlapping each JSON scalar value, skipping object keys."""
    json.loads(text)
    groups = []
    for m in SCALAR.finditer(text):
        if text[m.end() :].lstrip().startswith(":"):
            continue
        start, end = m.span()
        # BPE often merges the opening quote with the colon or a preceding separator.
        if text[start] == '"' and end - start > 2:
            start += 1
            end -= 1
        indices = [i for i, (a, b) in enumerate(offsets) if a < end and b > start]
        if not indices:
            raise ValueError("No token for a JSON value")
        groups.append(indices)
    return groups


def weights(text, offsets, share):
    """Include the final EOS and normalize to a unit of loss per training document."""
    if not 0 <= share < 1:
        raise ValueError("Keep a positive syntax weight")
    groups = value_groups(text, offsets)
    if not groups:
        share = 0.0
    n = len(offsets) + 1
    out = [(1.0 - share) / n] * n
    for ids in groups:
        extra = share / (len(groups) * len(ids))
        for i in ids:
            out[i] += extra
    return out
