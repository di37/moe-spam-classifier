"""What readers see: the docs, the help and the code's comments do not name the voice service."""

import ast
import io
import tokenize
from pathlib import Path

import pytest

from moe_spam.cli.main import build_parser

ROOT = Path(__file__).resolve().parents[1]
PUBLIC_DOCS = [ROOT / "README.md", *sorted((ROOT / "youtube").glob("*.md"))]
SOURCES = sorted([*(ROOT / "src").rglob("*.py"), *(ROOT / "tests").rglob("*.py")])
DEFINITIONS = (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
DOCUMENTED = (ast.Module, *DEFINITIONS)
SERVICE = "eleven"  # its name, its model names and its key's variable all start with this


def comments_and_docstrings(path):
    """Every comment and docstring in the Python file at ``path``."""
    source = path.read_text(encoding="utf-8")
    comments = [token.string for token in tokenize.generate_tokens(io.StringIO(source).readline)
                if token.type == tokenize.COMMENT]
    nodes = [node for node in ast.walk(ast.parse(source)) if isinstance(node, DOCUMENTED)]
    return [*comments, *filter(None, map(ast.get_docstring, nodes))]


@pytest.mark.parametrize("path", PUBLIC_DOCS, ids=lambda path: path.relative_to(ROOT).as_posix())
def test_the_public_docs_do_not_name_the_voice_service(path):
    assert SERVICE not in path.read_text(encoding="utf-8").lower()


def test_the_help_does_not_name_the_voice_service():
    parser, commands = build_parser()
    helps = [parser.format_help(), *(sub.format_help() for _, sub in commands.values())]
    assert [SERVICE in text.lower() for text in helps] == [False] * len(helps)


def test_no_comment_or_docstring_names_the_voice_service():
    named = {path.relative_to(ROOT).as_posix(): [text for text in comments_and_docstrings(path)
                                                 if SERVICE in text.lower()]
             for path in SOURCES}
    assert {path: texts for path, texts in named.items() if texts} == {}


def names(path):
    """Every name the Python file at ``path`` defines, imports or uses."""
    found = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, DEFINITIONS):
            found.append(node.name)
        elif isinstance(node, ast.Name):
            found.append(node.id)
        elif isinstance(node, ast.Attribute):
            found.append(node.attr)
        elif isinstance(node, ast.alias):
            found.append(node.name)
    return found


def test_no_class_function_or_variable_name_names_the_voice_service():
    named = {path.relative_to(ROOT).as_posix(): sorted({n for n in names(path)
                                                        if SERVICE in n.lower()})
             for path in SOURCES}
    assert {path: found for path, found in named.items() if found} == {}
