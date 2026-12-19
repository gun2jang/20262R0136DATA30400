#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
# The clean notebook remains untouched. Its cells are executed in a single Python process.
python - <<'PY'
import json
from pathlib import Path
nb=json.loads(Path('DATA304_Final.ipynb').read_text())
namespace={'__name__':'__main__'}
for i,c in enumerate(nb['cells']):
    if c['cell_type']=='code':
        print(f'=== Notebook cell {i} ===',flush=True)
        exec(compile(''.join(c['source']),f'DATA304_Final.ipynb:cell-{i}','exec'),namespace)
PY
