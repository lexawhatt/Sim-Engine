#!/usr/bin/env python3
"""Check public guides, generated API navigation and the standalone example."""

import argparse
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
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


class RustdocPage(HTMLParser):
    """Collect only links readers see in the main content, plus target IDs."""

    def __init__(self, path):
        super().__init__()
        self.in_main = False
        self.links = set()
        self.ids = set()
        self.feed(path.read_text())
        self.close()

    def handle_starttag(self, tag, attributes):
        attrs = dict(attributes)
        if "id" in attrs:
            self.ids.add(attrs["id"])
        if tag == "main":
            self.in_main = True
        if self.in_main and tag == "a" and "href" in attrs:
            self.links.add(attrs["href"])

    def handle_endtag(self, tag):
        if tag == "main":
            self.in_main = False


def check_rustdoc(target_dir):
    root = target_dir / "doc" / "sim_engine"
    errors = []
    count = 0
    # Check the crate introduction and each public topic index. These have
    # the same relative-link rules locally and on docs.rs.
    for name in ("", "drawing2d", "drawing3d", "diagnostics", "typography"):
        source = root / name / "index.html"
        if not source.is_file():
            errors.append(f"Missing {source}. Run cargo doc --all-features --no-deps.")
            continue
        page = RustdocPage(source)
        if not page.links:
            errors.append(f"{source}: no links in main content")
        for href in sorted(page.links):
            url = urlsplit(href)
            if url.scheme or url.netloc:
                continue
            target = source.parent / unquote(url.path) if url.path else source
            count += 1
            if not target.is_file():
                errors.append(f"{source}: missing target {href}")
            elif url.fragment:
                ids = page.ids if target == source else RustdocPage(target).ids
                fragment = unquote(url.fragment)
                # Rustdoc links source ranges as #10-20, with one ID per line.
                anchors = fragment.split("-") if re.fullmatch(r"\d+-\d+", fragment) else [fragment]
                if not ids.issuperset(anchors):
                    errors.append(f"{source}: missing fragment {href}")
    if not errors:
        print(f"Checked {count} local links and fragments in generated rustdoc.")
    return errors


def check_consumer(target_dir, registry):
    # Use the exact README manifest, without the library's dev-dependencies.
    readme = (ROOT / "README.md").read_text()
    manifests = re.findall(r"^```toml\n(\[package\]\n.*?)^```", readme, re.M | re.S)
    if len(manifests) != 1:
        raise SystemExit("Expected one complete Cargo.toml example in README.md")
    manifest = manifests[0]
    with TemporaryDirectory(prefix="sim-engine-first-frame-") as directory:
        parent = Path(directory)
        app = parent / "circle"
        (app / "src").mkdir(parents=True)
        if registry:
            manifest = manifest.replace('sim-engine = { path = "../Sim-Engine" }',
                                        f'sim-engine = "={registry}"')
        else:
            (parent / "Sim-Engine").symlink_to(ROOT, target_is_directory=True)
        (app / "Cargo.toml").write_text(manifest)
        shutil.copyfile(ROOT / "examples/first_frame.rs", app / "src/main.rs")
        # Reuse pinned transitive versions. Cargo updates only the disposable
        # copy for the new root crate and prunes unused Engine dependencies.
        shutil.copyfile(ROOT / "Cargo.lock", app / "Cargo.lock")
        command = ["cargo", "check", "--target-dir", target_dir]
        if not registry:
            command.append("--offline")
        subprocess.run(command, cwd=app, check=True)
        tree = subprocess.check_output(
            ["cargo", "tree", "--offline", "--locked", "-i", "sim-engine", "--prefix", "none"],
            cwd=app, text=True,
        )
        source = "registry" if registry else "checkout"
        root = tree.splitlines()[0]
        if registry and root != f"sim-engine v{registry}":
            raise SystemExit(f"Unexpected published dependency: {root}")
        if not registry and not root.endswith((f"({parent / 'Sim-Engine'})", f"({ROOT})")):
            raise SystemExit(f"Unexpected local dependency: {root}")
        print(root)
        print(f"Built standalone first_frame consumer from the {source} manifest.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rustdoc", action="store_true", help="verify all-feature rustdoc HTML")
    parser.add_argument("--consumer", action="store_true", help="check first_frame as a path consumer")
    parser.add_argument("--registry", nargs="?", const="current", metavar="VERSION",
                        help="check the published example at VERSION (default: manifest version)")
    args = parser.parse_args()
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
    if args.rustdoc or args.consumer or args.registry:
        metadata = subprocess.check_output(
            ["cargo", "metadata", "--format-version", "1", "--no-deps", "--locked"], cwd=ROOT
        )
        metadata = json.loads(metadata)
        target_dir = Path(metadata["target_directory"])
        if args.rustdoc:
            errors = check_rustdoc(target_dir)
            if errors:
                print("\n".join(errors), file=sys.stderr)
                return 1
        if args.consumer:
            check_consumer(target_dir, registry=False)
        if args.registry:
            version = args.registry
            if version == "current":
                version = next(package["version"] for package in metadata["packages"]
                               if package["name"] == "sim-engine")
            if not re.fullmatch(r"[0-9]+[.][0-9]+[.][0-9]+(?:-[0-9A-Za-z.-]+)?", version):
                parser.error("expected an exact registry version")
            check_consumer(target_dir, registry=version)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
