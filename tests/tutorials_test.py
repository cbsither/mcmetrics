"""Run every tutorial notebook's code, so the tutorials cannot drift from the library."""

import json
import warnings
from pathlib import Path

import pytest

TUTORIALS = sorted((Path(__file__).resolve().parents[1] / "tutorials").glob("*.ipynb"))


def test_tutorials_found():
    assert TUTORIALS


@pytest.mark.parametrize("notebook", TUTORIALS, ids=lambda path: path.stem)
def test_tutorial_runs(notebook, tmp_path, monkeypatch):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    monkeypatch.chdir(tmp_path)  # nothing should be written next to the notebooks
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    namespace: dict = {}
    try:
        with warnings.catch_warnings():
            # plt.show() warns under the non-interactive Agg backend
            warnings.filterwarnings("ignore", message=".*non-interactive.*")
            for number, cell in enumerate(cells):
                if cell["cell_type"] == "code":
                    source = "".join(cell["source"])
                    exec(compile(source, f"{notebook.name} cell {number}", "exec"), namespace)
    finally:
        plt.close("all")
