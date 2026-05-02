"""One-shot patch: add `import importlib.metadata` to pandas_ta/maps.py for Python 3.10.

Locates the file via sysconfig instead of `import pandas_ta`, because the broken
import is exactly what we are trying to fix.
"""
import sys
import sysconfig
import pathlib

candidates = []
for key in ("purelib", "platlib"):
    base = pathlib.Path(sysconfig.get_paths()[key])
    candidates.append(base / "pandas_ta" / "maps.py")
# also check user site
import site
for sp in site.getsitepackages() + ([site.getusersitepackages()] if site.ENABLE_USER_SITE else []):
    candidates.append(pathlib.Path(sp) / "pandas_ta" / "maps.py")

found = None
for c in candidates:
    if c.exists():
        found = c
        break

if found is None:
    print("ERROR: pandas_ta/maps.py not found. Searched:")
    for c in candidates:
        print("  ", c)
    sys.exit(1)

text = found.read_text()
if "import importlib.metadata" in text:
    print("already ok:", found)
    sys.exit(0)

new = text.replace(
    "import importlib\nfrom importlib.util",
    "import importlib\nimport importlib.metadata\nfrom importlib.util",
)
if new == text:
    print("MARKER NOT FOUND in", found)
    print("---- first 25 lines ----")
    for i, line in enumerate(text.splitlines()[:25], 1):
        print(f"{i:3d}: {line}")
    sys.exit(2)

found.write_text(new)
print("patched:", found)
