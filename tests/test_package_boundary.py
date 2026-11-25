"""The preprocessing package must stand on its own.

netjepa_prep may not import the model package (netjepa) or torch, so it can be
installed and run on a machine without either; the dependency only goes the
other way (netjepa reads what netjepa_prep writes)."""
import ast
import os
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / 'src'
FORBIDDEN = ('netjepa', 'torch', 'torchvision')


def _imported_roots(path: Path) -> set[str]:
    roots = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            roots |= {a.name.split('.')[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            roots.add(node.module.split('.')[0])
    return roots


def test_netjepa_prep_does_not_import_model_side():
    files = sorted((SRC / 'netjepa_prep').rglob('*.py'))
    assert files
    bad = {str(f.relative_to(SRC)): sorted(_imported_roots(f) & set(FORBIDDEN)) for f in files}
    assert not {f: m for f, m in bad.items() if m}


def test_importing_netjepa_prep_loads_no_torch():
    mods = sorted('.'.join(f.relative_to(SRC).with_suffix('').parts).removesuffix('.__init__')
                  for f in (SRC / 'netjepa_prep').rglob('*.py'))
    code = ('import importlib, sys\n'
            f'for m in {mods!r}: importlib.import_module(m)\n'
            'print(sorted(m for m in sys.modules if m.split(".")[0] in ("torch", "netjepa")))')
    out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True,
                         env={**os.environ, 'PYTHONPATH': str(SRC)}, check=True).stdout
    assert out.strip() == '[]'
