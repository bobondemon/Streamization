"""Regenerate tests/registry_golden.json from the live registry. Review the diff by eye."""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from registry_fingerprint import dump_tables            # noqa: E402

from streamization import registry as R                 # noqa: E402

try:
    tables = (R.REGISTRY.function_table(), R.REGISTRY.method_table(), R.REGISTRY.module_table())
except AttributeError:
    tables = (R.FUNCTION_TABLE, R.METHOD_TABLE, R.MODULE_TABLE)

out = pathlib.Path(__file__).parent / "registry_golden.json"
with out.open("w") as f:
    json.dump(dump_tables(*tables), f, indent=1, sort_keys=True)
    f.write("\n")
print(f"wrote {out}")
