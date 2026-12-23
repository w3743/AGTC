"""Export only compact results from a vision runner."""
import json
from pathlib import Path
import sys

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
runs = {}
for case in sorted(root.glob("vision-*-s[012]")):
    for filename in ("summary.json", "partial.json", "clean.json"):
        path = case / filename
        if path.is_file():
            runs[case.name] = json.loads(path.read_text(encoding="utf-8"))
            break
print(json.dumps(runs, ensure_ascii=True, separators=(",", ":")))
