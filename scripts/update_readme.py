"""Paste a results markdown file into README.md between the RESULTS markers.

    python scripts/update_readme.py results/apple-m4-2026-12-09.md

Relative links in results/*.md point up a level (../docs/...); from the README
at the repo root they must not, so they are rewritten here.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main(md_path):
    md = Path(md_path).read_text().rstrip("\n").split("\n")
    md[0] = md[0].replace("### Results: ", "Machine: ")
    body = re.sub(r"\]\(\.\./", "](", "\n".join(md))
    rel = Path(md_path).resolve().relative_to(ROOT)
    readme = ROOT / "README.md"
    s = readme.read_text()
    a = s.index("<!-- RESULTS:START")
    b = s.index("<!-- RESULTS:END -->") + len("<!-- RESULTS:END -->")
    s = s[:a] + f"<!-- RESULTS:START (generated from {rel} by scripts/update_readme.py) -->\n" + body + "\n<!-- RESULTS:END -->" + s[b:]
    readme.write_text(s)
    print(f"README results block updated from {rel}")


if __name__ == "__main__":
    main(sys.argv[1])
