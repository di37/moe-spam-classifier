"""What readers see: the README and the YouTube drafts do not name the voice service."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PUBLIC_DOCS = [ROOT / "README.md", *sorted((ROOT / "youtube").glob("*.md"))]
SERVICE = "eleven"  # its name, its model names and its key's variable all start with this


@pytest.mark.parametrize("path", PUBLIC_DOCS, ids=lambda path: path.relative_to(ROOT).as_posix())
def test_the_public_docs_do_not_name_the_voice_service(path):
    assert SERVICE not in path.read_text(encoding="utf-8").lower()
