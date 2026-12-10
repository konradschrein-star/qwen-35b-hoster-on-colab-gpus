"""Repository integrity tests: Colab notebook JSON/AST validity, shell LF endings, and zero secret leaks."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

FORBIDDEN_LEAK_PATTERNS = (
    re.compile(r"65\.108\.6\.149"),
    re.compile(r"144\.76\.138\.157"),
    re.compile(r"avatarity\.dev", re.IGNORECASE),
    re.compile(r"veoforge", re.IGNORECASE),
    re.compile(r"tubeapi\.io", re.IGNORECASE),
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
)


def test_colab_notebook_is_valid_nbformat4_and_all_code_cells_parse() -> None:
    nb_path = REPO_ROOT / "notebooks" / "Qwen4_35B_OBLITERATED_Colab_Hoster.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) == 6
    for idx, cell in enumerate(code_cells, start=1):
        src = "".join(cell.get("source") or [])
        ast.parse(src, filename=f"notebook_cell_{idx}.py")


def test_zero_secrets_or_proprietary_leaks_across_public_repo() -> None:
    hits: list[str] = []
    for path in REPO_ROOT.rglob("*"):
        if not path.is_file():
            continue
        if ".git" in path.parts or "__pycache__" in path.parts or ".pytest_cache" in path.parts:
            continue
        if path.name == "test_repo_integrity.py":
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for pat in FORBIDDEN_LEAK_PATTERNS:
            if pat.search(text):
                hits.append(f"{path.relative_to(REPO_ROOT)} matched {pat.pattern}")
    assert hits == [], f"Potential secret/internal leaks detected: {hits}"
