"""Run the Python examples in README.md, in order, so the README cannot drift from the code."""

import re
from pathlib import Path

import pytest

README = Path(__file__).resolve().parents[1] / "README.md"


def readme_examples() -> list[str]:
    """Return the README's ```python blocks in order."""
    text = README.read_text(encoding="utf-8")
    return re.findall(r"^```python\n(.*?)^```", text, flags=re.MULTILINE | re.DOTALL)


def test_readme_has_examples():
    assert len(readme_examples()) >= 10


def test_readme_examples_run(tmp_path, monkeypatch):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    monkeypatch.chdir(tmp_path)  # the examples save files
    namespace: dict = {}
    try:
        for number, example in enumerate(readme_examples(), start=1):
            exec(compile(example, f"README.md example {number}", "exec"), namespace)
    finally:
        plt.close("all")
