"""Create the hand-in ZIP next to the project folder.

Left out: build output, caches, virtual environments, editor settings and the
prediction history typed into the app, and the earlier 40% progress report. The hard NEI review log
(data/hard/reviews.json) is included, because the review is part of the
team's submitted work.
"""
from pathlib import Path
import zipfile

root = Path(__file__).resolve().parents[1]
destination = root.parent / "Evidence-Aware-NEI-Complete.zip"
exclude = {"dist", ".git", ".venv", "node_modules", "__pycache__", ".claude", ".vscode"}
with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=8) as archive:
    for item in sorted(root.rglob("*")):
        relative = item.relative_to(root)
        if item.is_file() and not (set(relative.parts) & exclude) and item.name != "workbench-history.json" and "Progress Report" not in item.name and item.suffix not in {".pyc", ".tmp"}:
            archive.write(item, root.name + "/" + str(relative).replace("\\", "/"))
print(destination)
print(f"{destination.stat().st_size:,} bytes")
