"""Run every tutorial notebook, so the tutorials cannot drift from the library.

Each code cell must print exactly what the notebook has saved, except cells
tagged ``nbval-ignore-output`` (output that depends on library versions).
"""

import contextlib
import io
import json
import warnings
from pathlib import Path

import pytest

TUTORIALS_DIR = Path(__file__).resolve().parents[1] / "tutorials"
TUTORIALS = sorted(TUTORIALS_DIR.glob("*.ipynb"))

pytestmark = pytest.mark.skipif(
    not TUTORIALS_DIR.is_dir(), reason="the tutorials are not part of this distribution"
)


def saved_stdout(cell: dict) -> str:
    """The printed output saved with a code cell."""
    return "".join(
        "".join(output["text"])
        for output in cell.get("outputs", [])
        if output["output_type"] == "stream" and output.get("name") == "stdout"
    )


def test_tutorials_found():
    assert TUTORIALS


@pytest.mark.parametrize("notebook", TUTORIALS, ids=lambda path: path.stem)
def test_tutorial_runs_and_prints_its_saved_output(notebook, tmp_path, monkeypatch):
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
                if cell["cell_type"] != "code":
                    continue
                printed = io.StringIO()
                with contextlib.redirect_stdout(printed):
                    exec(
                        compile("".join(cell["source"]), f"{notebook.name} cell {number}", "exec"),
                        namespace,
                    )
                if "nbval-ignore-output" not in cell["metadata"].get("tags", []):
                    assert printed.getvalue() == saved_stdout(cell), (
                        f"{notebook.name} cell {number} printed something other than its saved output"
                    )
    finally:
        plt.close("all")
