# Origin: VicidominiLab/BrightEyes-MCS-DataPrep, src/brighteyes_mcs_dataprep/h5_data_calibrator.py at 821248e.
"""Text and HTML views of the structure of an HDF5 file."""

from __future__ import annotations

import textwrap
from html import escape
from typing import TYPE_CHECKING, Any

import h5py
import numpy as np

if TYPE_CHECKING:
    from os import PathLike


def show_structure(
    file_path: str | PathLike[Any],
    *,
    include_attrs: bool = True,
    attrs_inline: bool = False,
    tree_chars: bool = True,
    max_depth: int | None = None,
    max_attr_len: int = 120,
) -> str:
    """
    Return and print a readable tree view of an HDF5 file structure.

    Parameters
    ----------
    file_path
        HDF5 file to inspect.
    include_attrs
        Include group and dataset attributes in the output.
    attrs_inline
        Print attributes on one line below each node (`node.attrs: k=v, ...`).
        When *False*, each attribute is printed on its own line as `@key = value`.
    tree_chars
        Use box-drawing connectors for a classic tree look.
        When *False*, use plain indentation (easier to copy-paste).
    max_depth
        Maximum nesting depth to visit (root = 0).  `None` means unlimited.
    max_attr_len
        Truncate attribute value reprs that exceed this many characters.
    """
    lines: list[str] = []

    def _truncate(value: Any) -> str:
        r = repr(value)
        if len(r) > max_attr_len:
            r = r[: max_attr_len - 3] + "..."
        return r

    def _append_attrs(
        node: h5py.Group | h5py.Dataset, indent: str, node_name: str = ""
    ) -> None:
        if not include_attrs:
            return
        items = list(node.attrs.items())
        if not items:
            return
        if attrs_inline:
            prefix = f"{node_name}.attrs" if node_name else ".attrs"
            joined = ", ".join(f"{k}={_truncate(v)}" for k, v in items)
            lines.append(f"{indent}{prefix}: {joined}")
        else:
            for k, v in items:
                lines.append(f"{indent}@{k} = {_truncate(v)}")

    def _visit(
        name: str,
        obj: h5py.Group | h5py.Dataset,
        siblings_remaining: bool = False,
    ) -> None:
        depth = name.count("/") if name else 0
        if max_depth is not None and depth > max_depth:
            return

        if name == "":
            lines.append("/")
            _append_attrs(obj, "  ")
            return

        node_name = name.split("/")[-1]
        base_indent = "  " * depth

        if tree_chars:
            connector = (
                "\u251c\u2500\u2500 " if siblings_remaining else "\u2514\u2500\u2500 "
            )
            label_indent = base_indent + connector
            child_indent = base_indent + ("\u2502   " if siblings_remaining else "    ")
        else:
            label_indent = base_indent
            child_indent = base_indent + "  "

        if isinstance(obj, h5py.Dataset):
            lines.append(
                f"{label_indent}{node_name}  shape={obj.shape}  dtype={obj.dtype}"
            )
            _append_attrs(obj, child_indent, node_name=node_name)

        elif isinstance(obj, h5py.Group):
            lines.append(f"{label_indent}{node_name}/")
            _append_attrs(obj, child_indent, node_name=node_name)
            # recurse into children
            if max_depth is None or depth < max_depth:
                keys = list(obj.keys())
                for i, child_key in enumerate(keys):
                    _visit(
                        f"{name}/{child_key}" if name else child_key,
                        obj[child_key],
                        siblings_remaining=(i < len(keys) - 1),
                    )

    with h5py.File(file_path, "r") as fh:
        _visit("", fh)
        # top-level children
        keys = list(fh.keys())
        for i, key in enumerate(keys):
            _visit(key, fh[key], siblings_remaining=(i < len(keys) - 1))

    structure = "\n".join(lines)
    print(structure)
    return structure


# A unique prefix keeps multiple widgets on the same notebook page independent.
_WIDGET_COUNTER = 0


def show_structure_html(
    file_path: str | PathLike[Any],
    *,
    include_attrs: bool = True,
    attrs_inline: bool = True,
    show_full_path: bool = True,
    max_attr_len: int = 200,
    display_output: bool = True,
) -> str:
    """
    Return an interactive HTML tree view of an HDF5 file structure.

    All groups are **collapsed by default**; click a group label to expand it.
    Level-buttons on each group let you open/close *all siblings at the same
    depth* in one click.  Global **Expand all** / **Collapse all** buttons sit
    at the top of the widget.

    Parameters
    ----------
    file_path
        HDF5 file to inspect.
    include_attrs
        Include group and dataset attributes.
    attrs_inline
        Render all attributes for a node on one line.
    show_full_path
        If *True*, render the full HDF5 path for each group and dataset.
    max_attr_len
        Truncate attribute value reprs longer than this.
    display_output
        If *True* and IPython is available, display the HTML immediately.
    """
    global _WIDGET_COUNTER
    _WIDGET_COUNTER += 1
    uid = f"h5tree_{_WIDGET_COUNTER}"

    def _fmt_value(value: Any) -> str:
        r = repr(value)
        if len(r) > max_attr_len:
            r = r[: max_attr_len - 3] + "..."
        r_esc = escape(r)
        if isinstance(value, np.ndarray):
            return (
                f"{r_esc} "
                f"<span class='h5-array-shape'>shape={escape(str(value.shape))}</span>"
            )
        return r_esc

    def _render_attrs(node: h5py.Group | h5py.Dataset, node_name: str) -> str:
        if not include_attrs or len(node.attrs) == 0:
            return ""
        items = list(node.attrs.items())
        if attrs_inline:
            pairs = ", ".join(
                f"<span class='h5-attr-key'>{escape(str(k))}</span>"
                f"=<span class='h5-attr-value'>{_fmt_value(v)}</span>"
                for k, v in items
            )
            return (
                f"<div class='h5-attrs-inline'>"
                f"<span class='h5-attrs-prefix'>"
                f"<span class='h5-node-ref'>{escape(node_name)}.attrs</span>: "
                f"</span>"
                f"<span class='h5-attrs-content'>{pairs}</span>"
                f"</div>"
            )
        rows = "".join(
            f"<li>"
            f"<span class='h5-node-ref'>{escape(node_name)}.attrs.</span>"
            f"<span class='h5-attr-key'>{escape(str(k))}</span>"
            f" = <span class='h5-attr-value'>{_fmt_value(v)}</span>"
            f"</li>"
            for k, v in items
        )
        return f"<ul class='h5-attrs-list'>{rows}</ul>"

    def _render_full_path(path: str) -> str:
        if not show_full_path:
            return ""
        full_path = "/" if not path else path if path.startswith("/") else f"/{path}"
        return f"<span class='h5-full-path'>{escape(full_path)}</span>"

    def _render_node(name: str, obj: h5py.Group | h5py.Dataset, depth: int) -> str:
        node_name = name.split("/")[-1] if name else "/"
        full_path_html = _render_full_path(name)

        if isinstance(obj, h5py.Dataset):
            attrs_html = _render_attrs(obj, node_name)
            return (
                f"<li data-depth='{depth}' class='h5-li-dataset'>"
                f"<div class='h5-node-line'>"
                f"<span class='h5-node-main'>"
                f"<span class='h5-dataset'>{escape(node_name)}</span> "
                f"<span class='h5-meta'>shape={escape(str(obj.shape))} "
                f"dtype={escape(str(obj.dtype))}</span>"
                f"</span>"
                f"{full_path_html}"
                f"</div>"
                f"{attrs_html}"
                f"</li>"
            )

        # Group
        attrs_html = _render_attrs(obj, node_name)
        children_html = "".join(
            _render_node(
                f"{name}/{child_key}" if name else child_key,
                obj[child_key],
                depth + 1,
            )
            for child_key in obj
        )
        children_block = (
            f"<ul data-depth='{depth + 1}'>{children_html}</ul>"
            if children_html
            else ""
        )

        # Level-control buttons (expand / collapse siblings at same depth)
        level_btns = (
            f"<span class='h5-level-btns' data-depth='{depth}' data-widget='{uid}'>"
            f"<button class='h5-lvl-btn' "
            f"onclick=\"h5LevelToggle('{uid}', {depth}, true, this)\""
            f" title='Espandi tutti i gruppi di questo livello'>\u25b8</button>"
            f"<button class='h5-lvl-btn' "
            f"onclick=\"h5LevelToggle('{uid}', {depth}, false, this)\""
            f" title='Comprimi tutti i gruppi di questo livello'>\u25be</button>"
            f"</span>"
        )

        return (
            f"<li data-depth='{depth}' class='h5-li-group'>"
            f"<details class='h5-branch'>"
            f"<summary>"
            f"<span class='h5-node-line'>"
            f"<span class='h5-node-main'>"
            f"<span class='h5-group'>{escape(node_name)}</span>/"
            f"{level_btns}"
            f"</span>"
            f"{full_path_html}"
            f"</span>"
            f"</summary>"
            f"{attrs_html}"
            f"{children_block}"
            f"</details>"
            f"</li>"
        )

    with h5py.File(file_path, "r") as fh:
        root_attrs_html = _render_attrs(fh, "/")
        children_html = "".join(_render_node(key, fh[key], depth=1) for key in fh)

    js = textwrap.dedent("""
    <script>
    (function () {
      // Expand / collapse ALL groups in the widget
      function h5All(widgetId, open) {
        var root = document.getElementById(widgetId);
        if (!root) return;
        root.querySelectorAll('details.h5-branch').forEach(function(d) {
          d.open = open;
        });
      }

      // Expand / collapse all groups at a specific depth inside a widget
      function h5LevelToggle(widgetId, depth, open, btn) {
        // Stop the click from toggling the parent <details>
        if (btn) { btn.closest('details') && (event || window.event) && (event || window.event).stopPropagation(); }
        var root = document.getElementById(widgetId);
        if (!root) return;
        root.querySelectorAll('li.h5-li-group[data-depth="' + depth + '"]').forEach(function(li) {
          var det = li.querySelector(':scope > details.h5-branch');
          if (det) det.open = open;
        });
      }

      // Expose globally so onclick= attributes work
      window.h5All = h5All;
      window.h5LevelToggle = h5LevelToggle;
    })();
    </script>
    """).strip()

    css = textwrap.dedent("""
    <style>
    .h5-tree {
      color-scheme: light dark;
      font-family: "Menlo", "Consolas", "DejaVu Sans Mono", monospace;
      font-size: 13px;
      line-height: 1.6;
      --h5-fg:         #1f2937;
      --h5-muted:      #6b7280;
      --h5-border:     #d1d5db;
      --h5-group:      #0f766e;
      --h5-dataset:    #1d4ed8;
      --h5-attrs:      #7c2d12;
      --h5-node-ref:   #7c3aed;
      --h5-attr-key:   #b45309;
      --h5-attr-value: #374151;
      --h5-root:       #111827;
      --h5-btn-bg:     #f3f4f6;
      --h5-btn-border: #d1d5db;
      --h5-btn-fg:     #374151;
    }
    @media (prefers-color-scheme: dark) {
      .h5-tree {
        --h5-fg:         #e5e7eb;
        --h5-muted:      #9ca3af;
        --h5-border:     #4b5563;
        --h5-group:      #5eead4;
        --h5-dataset:    #93c5fd;
        --h5-attrs:      #fdba74;
        --h5-node-ref:   #c4b5fd;
        --h5-attr-key:   #fbbf24;
        --h5-attr-value: #f3f4f6;
        --h5-root:       #f9fafb;
        --h5-btn-bg:     #374151;
        --h5-btn-border: #6b7280;
        --h5-btn-fg:     #e5e7eb;
      }
    }
    .h5-tree { color: var(--h5-fg); }
    .h5-tree ul {
      list-style: none;
      margin: 0.15rem 0 0.15rem 1rem;
      padding-left: 1rem;
      border-left: 1px solid var(--h5-border);
    }
    /* root-level list: no left border */
    .h5-tree > ul {
      margin-left: 0;
      border-left: none;
    }
    .h5-tree li { margin: 0.2rem 0; }

    /* summary spans the available width; inner row handles alignment */
    .h5-tree summary {
      cursor: pointer;
      list-style: none;
      display: block;
    }
    .h5-tree summary::-webkit-details-marker { display: none; }

    /* collapse/expand triangle on the <details> element */
    .h5-branch > summary::before {
      content: "\u25b8";
      color: var(--h5-muted);
      width: 0.9rem;
      display: inline-block;
    }
    .h5-branch[open] > summary::before { content: "\u25be"; }

    .h5-group   { color: var(--h5-group);   font-weight: 700; }
    .h5-dataset { color: var(--h5-dataset); font-weight: 700; }
    .h5-meta    { color: var(--h5-muted);   font-weight: 400; }
    .h5-node-line {
      display: flex;
      align-items: baseline;
      gap: 0.75rem;
      width: 100%;
      min-width: 0;
    }
    .h5-node-main {
      display: inline-flex;
      align-items: baseline;
      gap: 0.35rem;
      min-width: 0;
      flex: 1 1 auto;
    }
    .h5-full-path {
      color: var(--h5-muted);
      font-weight: 400;
      margin-left: auto;
      font-size: 0.95em;
      text-align: right;
      white-space: nowrap;
      flex: 0 0 auto;
    }

    /* attributes */
    .h5-attrs-inline, .h5-attrs-list {
      color: var(--h5-attrs);
      margin-top: 0.1rem;
      margin-left: 1.1rem;
    }
    .h5-attrs-inline {
      display: grid;
      grid-template-columns: max-content 1fr;
      column-gap: 0.4rem;
    }
    .h5-attrs-prefix  { white-space: nowrap; }
    .h5-attrs-content { min-width: 0; overflow-wrap: anywhere; }
    .h5-node-ref      { color: var(--h5-node-ref); font-weight: 700; }
    .h5-attr-key      { color: var(--h5-attr-key);  font-weight: 700; }
    .h5-attr-value    { color: var(--h5-attr-value); }
    .h5-array-shape   { color: var(--h5-muted); }

    /* root label */
    .h5-root { color: var(--h5-root); font-weight: 800; }

    /* global toolbar */
    .h5-toolbar {
      margin-bottom: 0.5rem;
      display: flex;
      gap: 0.4rem;
      flex-wrap: wrap;
    }

    /* shared button style */
    .h5-btn, .h5-lvl-btn {
      font-family: inherit;
      font-size: 11px;
      padding: 1px 7px;
      border-radius: 4px;
      border: 1px solid var(--h5-btn-border);
      background: var(--h5-btn-bg);
      color: var(--h5-btn-fg);
      cursor: pointer;
      line-height: 1.6;
    }
    .h5-btn:hover, .h5-lvl-btn:hover { opacity: 0.75; }

    /* level buttons sit inline next to group label; don't inherit summary colour */
    .h5-level-btns {
      display: inline-flex;
      gap: 3px;
      vertical-align: middle;
      flex: 0 0 auto;
    }
    /* prevent level-btn click from toggling the parent details */
    .h5-level-btns button { pointer-events: all; }
    </style>
    """).strip()

    toolbar = (
        f"<div class='h5-toolbar'>"
        f"<button class='h5-btn' onclick=\"h5All('{uid}', true)\">\u229e Expand all</button>"
        f"<button class='h5-btn' onclick=\"h5All('{uid}', false)\">\u229f Collapse all</button>"
        f"</div>"
    )

    html_output = (
        f"{js}\n"
        f"<div class='h5-tree' id='{uid}'>\n"
        f"{css}\n"
        f"{toolbar}"
        f"<div class='h5-root'>/</div>\n"
        f"{root_attrs_html}\n"
        f"<ul data-depth='1'>\n"
        f"{children_html}\n"
        f"</ul>\n"
        f"</div>"
    )

    if display_output:
        # IPython is optional and slow to import, so it loads only to display
        try:
            from IPython.display import HTML  # noqa: PLC0415
            from IPython.display import display as ipy_display  # noqa: PLC0415

            ipy_display(HTML(html_output))
        except ImportError:
            pass

    return html_output
