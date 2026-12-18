import sys
from pathlib import Path

import pytest

pytest.importorskip("yaml")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from sync_wiki import convert, page_names  # noqa: E402


def test_website_markdown_becomes_github_wiki_markdown():
    pages = page_names([{"Home": "index.md"}, {"More": [{"The .lz file": "file.md"}]}])
    assert pages == {"index.md": "Home", "file.md": "The-lz-file"}
    out = convert('# Title\n\n[a](file.md#part) ![b](images/b.png)\n\n!!! note "Careful"\n    Text.\n', pages)
    assert "# Title" not in out  # GitHub shows the page name
    assert "/wiki/The-lz-file#part)" in out and "/docs/images/b.png)" in out
    assert out.endswith("> [!NOTE]\n> **Careful**\n>\n> Text.\n")
