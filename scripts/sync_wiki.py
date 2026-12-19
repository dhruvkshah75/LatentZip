"""Turn the website's pages (wiki/) into pages for the Wiki tab on GitHub, so there is one source for both.

    git clone git@github.com:dhruvkshah75/LatentZip.wiki.git /tmp/latentzip-wiki
    python scripts/sync_wiki.py /tmp/latentzip-wiki
    cd /tmp/latentzip-wiki && git add -A && git commit -m "Update from wiki/" && git push

Page names and the sidebar come from the nav in mkdocs.yml. GitHub's wiki has its own Markdown, so links, images,
notes and the glossary are rewritten. Needs the docs extra: pip install -e ".[docs]".
"""

import argparse
import re
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
GITHUB = "https://github.com/dhruvkshah75/LatentZip"
IMAGES = "https://raw.githubusercontent.com/dhruvkshah75/LatentZip/main/docs/images"
SITE = "https://latentzip.vercel.app"  # the demo; the website's copy of these pages is at {SITE}/wiki/


def page_names(nav: list) -> dict[str, str]:
    """{"install.md": "Install", ...}: the wiki page each file becomes."""
    pages = {}
    for entry in nav:
        for title, target in entry.items():
            pages |= page_names(target) if isinstance(target, list) else {target: title.replace(".", "").replace(" ", "-")}
    return pages


def picture(name: str, alt: str, width: str = "") -> str:
    """An image with a light and a dark version, following the reader's GitHub theme."""
    return (f'<picture><source media="(prefers-color-scheme: dark)" srcset="{IMAGES}/{name}-dark.png">'
            f'<img src="{IMAGES}/{name}-light.png" alt="{alt}"{width}></picture>\n')


def convert(text: str, pages: dict[str, str]) -> str:
    text = re.sub(r"\A---\n.*?\n---\n+", "", text, flags=re.S)  # front matter
    intro = re.search(r'<div class="intro".*?\n# (.*?)\n(.*?)\n<a class.*?\n</div>\n', text, flags=re.S)
    if intro:  # the home page's opening is laid out with HTML
        logo = picture("logo", "LatentZip", ' width="220"').strip()
        text = (f'<p align="center">{logo}</p>\n\n## {intro[1]}\n{intro[2]}\n'
                f"**[Try the demo]({SITE}/)** or **[install it](install.md)**.\n" + text[intro.end():])
    else:
        text = re.sub(r"\A# .*\n+", "", text)  # GitHub shows the page name as the title
    text = re.sub(r"!\[[^\]]*\]\([^)]*#only-dark\)\n", "", text)
    text = re.sub(r"!\[([^\]]*)\]\(images/([\w-]+)-light\.png#only-light\)\n", lambda m: picture(m[2], m[1]), text)
    text = text.replace("](images/", f"]({IMAGES}/")
    text = re.sub(r"\]\(([\w-]+\.md)(#[\w-]+)?\)", lambda m: f"]({GITHUB}/wiki/{pages[m[1]]}{m[2] or ''})", text)
    text = re.sub(r"^:   ", "", text, flags=re.M)  # glossary entries

    def note(m):
        body = re.sub(r"^    ", "> ", m[3], flags=re.M)
        return f"> [!{m[1].upper()}]\n" + (f"> **{m[2]}**\n>\n" if m[2] else "") + body

    return re.sub(r'^!!! (\w+)(?: "(.*?)")?\n((?:    .*\n?)+)', note, text, flags=re.M)


def sidebar(nav: list, pages: dict[str, str]) -> str:
    link = lambda title, target: f"[{title}]({GITHUB}/wiki/{pages[target]})"
    lines = []
    for entry in nav:
        for title, target in entry.items():
            if isinstance(target, str):
                lines.append(f"**{link(title, target)}**\n")
            else:
                lines.append(f"**{title}**\n")
                lines += [f"- {link(t, p)}" for item in target for t, p in item.items()] + [""]
    return "\n".join(lines) + f"\n[Demo]({SITE}/) | [Website]({SITE}/wiki/)\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out", type=Path, help="a clone of the repository's wiki")
    args = ap.parse_args()
    nav = yaml.safe_load((REPO / "mkdocs.yml").read_text())["nav"]
    pages = page_names(nav)
    for source, name in pages.items():
        (args.out / f"{name}.md").write_text(convert((REPO / "wiki" / source).read_text(), pages))
    (args.out / "_Sidebar.md").write_text(sidebar(nav, pages))
    print(f"wrote {len(pages)} pages and the sidebar to {args.out}")


if __name__ == "__main__":
    main()
