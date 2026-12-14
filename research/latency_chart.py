"""Rebuild the README chart from the published practice aggregates."""

import json
from pathlib import Path

FAMILIES = {
    "call": "Phone calls",
    "email": "Email threads",
    "invoice": "GST invoices",
    "statement": "Bank statements",
    "meeting": "Meetings",
}
MODELS = [("e2-l4-wide-dev-schema", "4B", "#007d70"), ("e2-sprint9-dev-schema", "9B", "#4349ac")]


def chart(runs):
    out = [
        (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 390" role="img" '
            'aria-labelledby="title desc">'
        ),
        '<title id="title">Mean seconds per request by document type</title>',
        (
            '<desc id="desc">The 4B model took less time in every category. Meeting '
            "transcripts took longest for both models.</desc>"
        ),
        '<rect width="900" height="390" rx="16" fill="#f7f9fc"/>',
        (
            '<g font-family="Inter, -apple-system, BlinkMacSystemFont, Arial, sans-serif" '
            'font-size="15" fill="#14243b">'
        ),
        '<text x="28" y="39" font-size="21" font-weight="700">Mean seconds per request</text>',
    ]
    for j, (_, label, color) in enumerate(MODELS):
        x = 681 + 93 * j
        out.extend(
            [
                f'<rect x="{x}" y="27" width="24" height="10" rx="3" fill="{color}"/>',
                f'<text x="{x + 32}" y="39" font-size="17" font-weight="700">{label}</text>',
            ]
        )
    x0, scale = 224, 140
    for tick in range(5):
        x = x0 + scale * tick
        out.extend(
            [
                f'<path d="M{x} 69 V349" stroke="#d4deea" stroke-width="1"/>',
                f'<text x="{x}" y="373" fill="#475d76" text-anchor="middle">{tick} s</text>',
            ]
        )
    for idx, (family, title) in enumerate(FAMILIES.items()):
        y = 93 + idx * 58
        n = runs[MODELS[0][0]]["by_family"][family]["requests"]
        out.append(f'<text x="28" y="{y + 6}" font-size="16" font-weight="600">{title}</text>')
        out.append(f'<text x="194" y="{y + 6}" text-anchor="end" fill="#475d76">× {n}</text>')
        for j, (name, _, color) in enumerate(MODELS):
            stat = runs[name]["by_family"][family]
            assert stat["requests"] == n
            v = stat["mean_s"]
            width = scale * v
            top = y - 15 + j * 18
            out.extend(
                [
                    (
                        f'<rect x="{x0}" y="{top}" width="{width:.2f}" height="12" '
                        f'rx="3" fill="{color}"/>'
                    ),
                    (
                        f'<text x="{x0 + width + 8:.2f}" y="{top + 11}" fill="{color}" '
                        f'font-weight="600">{v:.2f}</text>'
                    ),
                ]
            )
    return "\n".join([*out, "</g>", "</svg>", ""])


if __name__ == "__main__":
    data = json.loads(Path("experiments/latency.json").read_text())
    Path("docs/latency.svg").write_text(chart(data["runs"]))
