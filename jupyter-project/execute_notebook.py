"""Execute the evaluation notebook in-place and report cell outcomes."""
from __future__ import annotations
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "jupyter-project" / "SpectraGuard_Model_Evaluation_final.ipynb"

from nbclient import NotebookClient
import nbformat

nb = nbformat.read(str(NB), as_version=4)
client = NotebookClient(nb, timeout=5400, kernel_name="python3",
                        resources={"metadata": {"path": str(ROOT)}})
client.execute()

# Save executed notebook in place.
nbformat.write(client.nb, str(NB))

# Report.
errs = []
n_out = 0
for i, c in enumerate(client.nb.cells):
    if c.cell_type != "code":
        continue
    for o in c.get("outputs", []):
        if o.get("output_type") == "error":
            errs.append((i, o.get("ename"), o.get("evalue")))
        elif o.get("output_type") == "stream":
            n_out += 1
print(f"Executed {sum(1 for c in client.nb.cells if c.cell_type=='code')} code cells.")
print(f"cells with errors: {len(errs)}")
for i, name, val in errs:
    print(f"  cell {i}: {name}: {val}")
if not errs:
    print("ALL CELLS EXECUTED WITHOUT ERROR.")
sys.exit(1 if errs else 0)
