"""Run the Python examples in README.md, in order, so the README cannot drift from the code.

An example followed directly by a ```text block must print exactly that text.
"""

import contextlib
import io
import re
from pathlib import Path

import pytest

README = Path(__file__).resolve().parents[1] / "README.md"
FENCE = re.compile(r"^```(\w*)\n(.*?)^```[ \t]*$", flags=re.MULTILINE | re.DOTALL)


def readme_examples() -> list[tuple[str, str | None]]:
    """Return each ```python block with the output shown right after it (or None)."""
    text = README.read_text(encoding="utf-8")
    blocks = [(m.group(1), m.group(2), m.start(), m.end()) for m in FENCE.finditer(text)]
    examples = []
    for i, (language, body, _, end) in enumerate(blocks):
        if language != "python":
            continue
        output = None
        if i + 1 < len(blocks):
            next_language, next_body, next_start, _ = blocks[i + 1]
            if next_language == "text" and not text[end:next_start].strip():
                output = next_body
        examples.append((body, output))
    return examples


def test_readme_has_examples():
    examples = readme_examples()
    assert len(examples) >= 10
    assert any(output is not None for _, output in examples)


def test_readme_examples_run(tmp_path, monkeypatch):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    monkeypatch.chdir(tmp_path)  # the examples save files
    namespace: dict = {}
    try:
        for number, (example, expected) in enumerate(readme_examples(), start=1):
            code = compile(example, f"README.md example {number}", "exec")
            printed = io.StringIO()
            with contextlib.redirect_stdout(printed):
                exec(code, namespace)
            if expected is not None:
                assert printed.getvalue().strip() == expected.strip(), (
                    f"README.md example {number} printed something other than the README shows"
                )
    finally:
        plt.close("all")
