"""Converts analysis.py (cells marked with '# %%') into a Jupyter notebook."""
import json, re
from pathlib import Path

src = Path("analysis.py").read_text(encoding="utf-8")
chunks = re.split(r"^# %%(.*)$", src, flags=re.M)
cells = []
for i in range(1, len(chunks), 2):
    tag, body = chunks[i].strip(), chunks[i + 1].strip("\n")
    if "[markdown]" in tag:
        text = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.splitlines())
        cells.append({"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)})
    else:
        body = body.replace("    plt.show()", "    plt.show()")
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                      "source": body.splitlines(keepends=True)})
nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}}}
Path("Ecommerce_Sales_Analysis.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print("Wrote Ecommerce_Sales_Analysis.ipynb with", len(cells), "cells")
