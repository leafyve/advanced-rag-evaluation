"""Execute both analyses in the current Python kernel without storing source passages."""

from pathlib import Path
import nbformat
from nbclient import NotebookClient

for path in sorted(Path("notebooks").glob("*.ipynb")):
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    result = NotebookClient(notebook, timeout=180, kernel_name="python3").execute()
    count = sum(
        c.cell_type == "code" and c.execution_count is not None for c in result.cells
    )
    print(f"{path} executed {count} code cells", flush=True)
