#!/usr/bin/env python3
"""Check local Markdown links and GitHub-style fragments in public guides."""

from pathlib import Path
import re
import sys
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parent.parent
GUIDES = ("README.md", "DOCUMENTATION.md", "CHANGELOG.md")


def prose(path):
    """Ignore fenced code so sample links/headings do not become document anchors."""
    lines = []
    fence = None
    for line in path.read_text().splitlines():
        match = re.match(r"^\s*(`{3,}|~{3,})", line)
        if match:
            marker = match[1]
            if fence is None:
                fence = marker
            elif marker[0] == fence[0] and len(marker) >= len(fence):
                fence = None
            lines.append("")
        else:
            lines.append(line if fence is None else "")
    return "\n".join(lines)


def anchors(path):
    content = prose(path)
    found = set(re.findall(r'<a\s+(?:id|name)="([^"]+)"', content))
    counts = {}
    for title in re.findall(r"^#{1,6}\s+(.+?)\s*#*\s*$", content, re.M):
        slug = re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-")
        count = counts.get(slug, 0)
        counts[slug] = count + 1
        found.add(slug if count == 0 else f"{slug}-{count}")
    return found


def main():
    errors = []
    checked = 0
    for name in GUIDES:
        source = ROOT / name
        for match in re.finditer(r"\[[^\]\n]+\]\(([^)\s]+)\)", prose(source)):
            url = urlsplit(match[1])
            if url.scheme or url.netloc:
                continue
            target = source.parent / unquote(url.path) if url.path else source
            checked += 1
            if not target.exists():
                errors.append(f"{name}: missing target {match[1]}")
            elif url.fragment and target.suffix == ".md":
                if unquote(url.fragment) not in anchors(target):
                    errors.append(f"{name}: missing fragment {match[1]}")
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print(f"Checked {checked} local documentation links and fragments.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
