"""`rtb robots match`: which robots there are to start from, by any words of their description or of what they can do."""

from __future__ import annotations

import re

from ..core.abilities import every_robot
from ..robots import imported_traits
from ..core.categories import own_capabilities
from ..robots import sheet_for
from ..robots.importer import FAMILY_TEMPLATES


def robots_like(words: str) -> list[dict[str, str]]:
    """The best match first, or every robot where none matches; then the shapes a new one can start from."""
    rows = []
    for name in every_robot():
        sheet = sheet_for(name)
        what = f"{sheet.product}, {sheet.maker}: {sheet.category}" if sheet else f"{imported_traits(name).product}"
        rows.append({"robot": name, "what": what, "can": ", ".join(sorted(own_capabilities(name)))})
    rows += [{"robot": f"template:{name}", "what": f"{name.replace('_', ' ')}, a plain body to start from: rtb robots import template:{name} --out DIR",
              "can": ""} for name in FAMILY_TEMPLATES]
    rows.append({"robot": "menagerie:NAME", "what": "any model of MuJoCo Menagerie: rtb robots import menagerie:NAME --out DIR", "can": ""})

    def told(text: str) -> set[str]:
        return set(re.findall(r"[a-z0-9]{2,}", text.lower().replace("-", "")))

    hits = [(len(told(words) & told(" ".join(r.values()))), r) for r in rows]
    found = sorted((h for h in hits if h[0]), key=lambda h: -h[0])
    return [r for _, r in found] or rows
