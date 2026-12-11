"""Sphinx helpers for the pytskit documentation.

* Models that need external code are found in the code (they call
  ``require_model`` or use a ``placeholder``) and marked in the API pages.
* ``.. external-code-table::`` lists all of them.
* Lists and titles in docstrings get the blank lines that reStructuredText needs.
"""

import importlib
import inspect
import re

from docutils import nodes
from docutils.statemachine import StringList
from sphinx.util.docutils import SphinxDirective

from pytskit._not_included import NOT_INCLUDED

MODULES = [
    ("Classification", "pytskit.classification"),
    ("Clustering", "pytskit.clustering"),
    ("Anomaly detection", "pytskit.anomaly_detection"),
    ("Forecasting", "pytskit.forecasting"),
    ("Distance", "pytskit.distance"),
    ("Transformation", "pytskit.transform"),
]


def missing_models(obj):
    """Names in ``NOT_INCLUDED`` that a class or function needs, or an empty list."""
    try:
        if inspect.isclass(obj):
            if "__init__" not in vars(obj):
                return []
            source = inspect.getsource(obj.__init__)
            names = re.findall(r'"([^"]+)"', "".join(re.findall(r'require_model\(((?:"[^"]*"|[^")])*)\)', source)))
        elif inspect.isfunction(obj):
            names = []
            for used in obj.__code__.co_names:
                value = obj.__globals__.get(used)
                if getattr(value, "__qualname__", "") == "placeholder.<locals>.missing":
                    names.append(inspect.getclosurevars(value).nonlocals["name"])
        else:
            return []
    except (OSError, TypeError):
        return []
    return [name for name in names if name in NOT_INCLUDED]


def _reason(names):
    parts = []
    for name in names:
        reason, url = NOT_INCLUDED[name]
        parts.append(f"{name}: {reason}" + (f" (`original work <{url}>`__)" if url else ""))
    return "; ".join(parts)


def mark_external_code(app, what, name, obj, options, lines):
    if what not in ("class", "function"):
        return
    names = missing_models(obj)
    if not names:
        return
    text = lines[0].replace("Needs external code that pytskit does not ship (licence).", "").strip() if lines else ""
    lines[:1] = [
        f"**[Needs external code]** {text}",
    ]
    # the first paragraph is also the summary in the tables, so the box goes after it
    end = next((i for i, line in enumerate(lines) if not line.strip()), len(lines))
    lines[end:end] = [
        "",
        ".. admonition:: Needs external code",
        "   :class: warning",
        "",
        "   pytskit has the interface of this model, but does not ship its code for licensing reasons. "
        + _reason(names) + ". For now, using it raises ``ModelNotIncludedError``.",
        "",
    ]


_ITEM = re.compile(r"^(\s*)([-*]|\d+\.|\(\w+\)) ")
_ATTRIBUTE = re.compile(r"(?<![`\w])(classes|n_classes|n_clusters)_(?![\w`:])")


def _indent(line):
    return len(line) - len(line.lstrip())


def fix_lists(app, what, name, obj, options, lines):
    """Add the blank lines that reStructuredText needs around lists and section titles."""
    fixed = []
    in_sections = False
    for i, line in enumerate(lines):
        previous = fixed[-1] if fixed else ""
        title = i + 1 < len(lines) and re.fullmatch(r"\s*-{3,}\s*", lines[i + 1]) and line.strip()
        in_sections = in_sections or bool(title)
        if previous.strip() and line.strip():
            item, after_item = _ITEM.match(line), _ITEM.match(previous)
            starts_list = item and not after_item and _indent(previous) <= _indent(line)
            # free text only: in "Parameters" and similar sections napoleon reads the indentation
            ends_block = not in_sections and not item and (
                _indent(line) < _indent(previous) or (after_item and _indent(line) <= _indent(previous))
            )
            if title or starts_list or ends_block:
                fixed.append("")
        fixed.append(line)
    lines[:] = fixed


def escape_attributes(app, what, name, obj, options, lines):
    """``classes_`` in plain text would be read as a link."""
    for i, line in enumerate(lines):
        if not line.lstrip().startswith(".. "):
            lines[i] = _ATTRIBUTE.sub(r"\1\\_", line)


class ExternalCodeTable(SphinxDirective):
    """List every public model that needs external code."""

    def run(self):
        rows = []
        for title, module_name in MODULES:
            module = importlib.import_module(module_name)
            seen = set()
            for attr in sorted(dir(module), key=str.lower):
                obj = getattr(module, attr)
                if attr.startswith("_") or id(obj) in seen:
                    continue
                names = missing_models(obj)
                if names:
                    seen.add(id(obj))
                    rows.append((title, attr, _reason(names)))
        text = [".. list-table::", "   :header-rows: 1", "   :widths: 18 32 50", "",
                "   * - Module", "     - Name", "     - External code"]
        for title, attr, reason in rows:
            text += [f"   * - {title}", f"     - ``{attr}``", f"     - {reason}"]
        node = nodes.section()
        node.document = self.state.document
        self.state.nested_parse(StringList(text, source="external-code-table"), 0, node)
        return node.children


def setup(app):
    # before napoleon (priority 500), so that it sees well-formed lists
    app.connect("autodoc-process-docstring", fix_lists, priority=400)
    app.connect("autodoc-process-docstring", mark_external_code, priority=450)
    app.connect("autodoc-process-docstring", escape_attributes, priority=600)
    app.add_directive("external-code-table", ExternalCodeTable)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
