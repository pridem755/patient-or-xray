"""Static checks that hold for every notebook, without running one."""
from __future__ import annotations

import ast
import builtins
import json
import re
from pathlib import Path

import pytest

NOTEBOOKS = sorted((Path(__file__).resolve().parent.parent / "notebooks").glob("*.ipynb"))
MAGIC = re.compile(r"^(\s*)[!%].*$", re.MULTILINE)
NAMES = [path.stem for path in NOTEBOOKS]


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def code_cells(path: Path) -> list[str]:
    return ["".join(c["source"]) for c in load(path)["cells"] if c["cell_type"] == "code"]


def python_of(cell: str) -> str:
    return MAGIC.sub(lambda match: f"{match.group(1)}pass", cell)


def scoped_names(tree: ast.AST) -> tuple[set[str], set[str]]:
    """Names a cell binds anywhere, and names it reads."""
    bound, read = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            (read if isinstance(node.ctx, ast.Load) else bound).add(node.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            bound |= {(alias.asname or alias.name).split(".")[0] for alias in node.names}
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
    return bound, read


def test_every_pipeline_notebook_is_present():
    assert [name[:2] for name in NAMES] == ["02", "03", "04", "05", "06", "08", "09", "11"]


@pytest.mark.parametrize("path", NOTEBOOKS, ids=NAMES)
class TestEachNotebook:
    def test_every_cell_parses(self, path):
        for cell in code_cells(path):
            ast.parse(python_of(cell))

    def test_no_saved_outputs_or_execution_state(self, path):
        for cell in load(path)["cells"]:
            if cell["cell_type"] == "code":
                assert cell["execution_count"] is None
                assert cell["outputs"] == []

    def test_a_fresh_kernel_can_resolve_every_name_in_order(self, path):
        defined = set(dir(builtins))
        for index, cell in enumerate(code_cells(path)):
            bound, read = scoped_names(ast.parse(python_of(cell)))
            unresolved = read - bound - defined
            assert not unresolved, f"cell {index} reads {sorted(unresolved)} before it is set"
            defined |= bound

    def test_the_opening_cell_states_what_it_reads_or_writes(self, path):
        first = "".join(load(path)["cells"][0]["source"])
        assert first.startswith("# ")
        assert "**Writes:**" in first or "writes" in first.lower() or "written" in first.lower()

    def test_runtime_paths_live_only_in_the_setup_cell(self, path):
        for cell in code_cells(path)[1:]:
            assert "/content/" not in cell

    def test_the_artifact_root_is_checked_before_use(self, path):
        text = "\n".join(code_cells(path))
        assert "cfg.paths['drive_root']" not in text
        assert "ROOT = cfg.require_root()" in text

    def test_the_setup_cell_is_the_same_everywhere(self, path):
        assert code_cells(path)[0] == code_cells(NOTEBOOKS[0])[0]

    def test_setup_does_not_require_colab(self, path):
        setup = code_cells(path)[0]
        assert "except ImportError" in setup
        assert "2>/dev/null" not in setup


class TestExpensiveWorkIsOptIn:
    notebook = next(path for path in NOTEBOOKS if path.name.startswith("06"))

    def test_training_is_off_by_default(self):
        assert "\nALLOW_TRAINING = False\n" in "\n".join(code_cells(self.notebook))

    def test_every_train_fold_call_sits_behind_the_flag(self):
        for cell in code_cells(self.notebook):
            if "train_fold(" in cell:
                assert cell.index("ALLOW_TRAINING") < cell.index("train_fold(")
