"""The Python examples in the READMEs run."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
FILES = [ROOT / "README.md", ROOT / "README_PYPI.md", *sorted(ROOT.glob("pytskit/*/pytskit-*.md"))]
EXAMPLES = [
    pytest.param(code, id=f"{path.name}-{i}")
    for path in FILES
    for i, code in enumerate(re.findall(r"```py(?:thon)?\n(.*?)```", path.read_text(encoding="utf-8"), re.S))
]


@pytest.mark.parametrize("code", EXAMPLES)
def test_example(code):
    exec(compile(code, "example", "exec"), {"__name__": "__main__"})
