"""Turn a notebook written as a Python file (cells start with "# %%") into a .ipynb.

The .py is the source: it diffs well and runs as a plain script. The .ipynb is what Kaggle imports.

    python notebooks/build.py notebooks/standard_solution.py notebooks/standard-solution.ipynb
"""
import sys

import nbformat


def cells(text: str):
    blocks, kind, lines = [], None, []
    for line in text.splitlines():
        if line.startswith("# %%"):
            if kind is not None:
                blocks.append((kind, lines))
            kind, lines = ("markdown" if "[markdown]" in line else "code"), []
            continue
        lines.append(line)
    if kind is not None:
        blocks.append((kind, lines))
    for kind, lines in blocks:
        while lines and not lines[-1].strip():
            lines.pop()
        if kind == "markdown":
            yield nbformat.v4.new_markdown_cell("\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in lines))
        else:
            yield nbformat.v4.new_code_cell("\n".join(lines))


def main(src: str, dst: str) -> None:
    nb = nbformat.v4.new_notebook()
    nb.cells = list(cells(open(src).read()))
    nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"}}
    nbformat.write(nb, dst)
    print(f"{dst}: {len(nb.cells)} cells")


if __name__ == "__main__":
    main(*sys.argv[1:3])
