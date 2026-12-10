#!/usr/bin/env bash
# Build the Medium post from docs/blog/blog_post.md (the source; edit only that file):
#   docs/blog/blog_post.html     for copy-pasting into Medium: every figure is a visible placeholder line
#                                saying which file from docs/blog/figures/ to insert there
#   docs/blog/blog_preview.html  the same post with the images inline, for reading it as it will look
# A figure is written in the Markdown as a line "[FIGURE figNN_name.png]" followed by its italic caption.
# Figures: python -m amlinterp.analysis.blog_figures (writes docs/blog/figures/).
# Usage (repo root): bash scripts/build_blog.sh
set -euo pipefail
cd "$(dirname "$0")/.."
command -v pandoc >/dev/null || module load pandoc/3.7.0.2
python3 - <<'EOF'
import re
import subprocess
from pathlib import Path

blog = Path("docs/blog")
src = (blog / "blog_post.md").read_text()
style = ("<style>body{max-width:720px;margin:2em auto;padding:0 16px;font:18px/1.6 Georgia,serif;color:#191919;"
         "background:#fff}pre{background:#f4f4f4;padding:12px;overflow-x:auto;font-size:14px}"
         "code{font-size:15px}img{max-width:100%}.ph{background:#fff3cd;padding:8px;font-family:sans-serif}</style>")
numbers = {}


def figure(m, inline):
    name = m.group(1)
    n = numbers.setdefault(name, len(numbers) + 1)
    if inline:
        return f"![Figure {n}](figures/{name})"
    return f'<p class="ph"><b>[ FIGURE {n}: insert docs/blog/figures/{name} here ]</b></p>'


for out, inline in (("blog_post.html", False), ("blog_preview.html", True)):
    numbers.clear()
    md = re.sub(r"^\[FIGURE (\S+)\]$", lambda m: figure(m, inline), src, flags=re.M)
    html = subprocess.run(["pandoc", "--from", "markdown", "--to", "html5", "--standalone", "--no-highlight",
                           "--metadata", "pagetitle=What do provably powerful GNNs actually learn?"],
                          input=md, capture_output=True, text=True, check=True).stdout
    (blog / out).write_text(html.replace("</head>", style + "</head>", 1))
    print(f"wrote {blog / out} ({len(numbers)} figures)")
EOF
