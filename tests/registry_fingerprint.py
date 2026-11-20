"""Rename-tolerant fingerprints of the registry tables.

Used by test_registry_tables.py to prove that splitting registry.py into a package and
rebuilding its tables from priority bands does not add, drop or re-resolve a single entry.

A fingerprint identifies a handler by what it *does*, not by where it lives:
  * its qualname with underscores stripped, so `_conv_fn` -> `conv_fn` is invisible;
  * the scalar values it closed over, so `conv_fn(1)` and `conv_fn(2)` stay distinct;
  * the string constants in its body, so two handlers that differ only in an error
    message (or two same-shaped lambdas) are still told apart.
"""
from __future__ import annotations

import builtins
import operator

import torch
import torch.nn.functional as F

_NAMESPACES = [
    ("builtins", builtins), ("operator", operator), ("torch", torch),
    ("torch.nn.functional", F), ("torch.fft", torch.fft), ("torch.linalg", torch.linalg),
]


def _reverse_namespace() -> dict:
    """{callable: 'torch.nn.functional.max_pool1d'} -- stable names for table keys.

    Needed because several targets share a __qualname__: F.max_pool1d and F.max_pool2d are
    both `boolean_dispatch.<locals>.fn`.
    """
    rev: dict = {}
    for prefix, mod in _NAMESPACES:
        for name in dir(mod):
            if name.startswith("__"):
                continue
            try:
                v = getattr(mod, name)
                hash(v)
            except Exception:
                continue
            rev.setdefault(v, set()).add(f"{prefix}.{name}")
    return rev


_REV = _reverse_namespace()


def target_key(t) -> str:
    """A stable, human-readable key for a function-table target."""
    if t in _REV:
        return "|".join(sorted(_REV[t]))
    if isinstance(t, torch._ops.OpOverloadPacket):
        # a packet's __qualname__ embeds pybind11's compiler / ABI tag (libcpp on macOS, libstdcpp on Linux),
        # so it would make the golden platform-specific
        return f"{t.__module__}.packet.{t._qualified_op_name}"
    m, q = getattr(t, "__module__", None), getattr(t, "__qualname__", None)
    return f"{m}.{q}" if (m and q) else repr(t)


def type_key(t: type) -> str:
    return f"{t.__module__}.{t.__qualname__}"


def _norm(s: str) -> str:
    return s.replace("_", "").lower()


def fingerprint(h) -> list:
    """Identify a handler across renames: qualname + closed-over scalars + string constants."""
    code = getattr(h, "__code__", None)
    if code is None:                      # not expected today; keep the census honest anyway
        return ["<non-python>", repr(h)]
    free = []
    for name, cell in zip(code.co_freevars, h.__closure__ or ()):
        try:
            v = cell.cell_contents
        except ValueError:                # empty cell (recursive closure)
            continue
        if isinstance(v, (int, float, str, bool)) or v is None:
            free.append([_norm(name), v])
    consts = sorted({c for c in code.co_consts if isinstance(c, str)})
    return [_norm(h.__qualname__), sorted(free), consts]


def label(h) -> str:
    """A short readable name for a handler: `convfn(nd=1)`, `forbidden(reason='einsum ...')`."""
    qual, free, _ = fingerprint(h)
    qual = qual.split(".<locals>.")[0]
    if not free:
        return qual
    args = ", ".join(f"{k}={v!r}" for k, v in free)
    return f"{qual}({args})"


def dump_tables(fn_table, method_table, module_table) -> dict:
    """The full census, with fingerprints interned into a pool so the golden stays reviewable.

    `handlers` maps a short label to the full fingerprint; the three tables reference labels.
    A label collision between genuinely different handlers raises, so the pool stays sound.
    """
    pool: dict = {}

    def ref(h) -> str:
        lb, fp = label(h), fingerprint(h)
        if pool.setdefault(lb, fp) != fp:
            raise AssertionError(f"label {lb!r} maps to two different fingerprints")
        return lb

    out = {
        "functions": {target_key(t): ref(h) for t, h in fn_table.items()},
        "methods": {name: ref(h) for name, h in method_table.items()},
        # Sorted, not in table order: the builtin ordering is provably irrelevant (no entry
        # shadows another -- see test_no_module_entry_shadows_a_later_one), and grouping the
        # registrations by op family legitimately changes it. What must not change is the
        # membership, which this compares, and the band structure, asserted separately.
        "modules": sorted(
            [sorted(type_key(x) for x in (t if isinstance(t, tuple) else (t,))), ref(h)]
            for t, h in module_table
        ),
    }
    out["handlers"] = pool
    return out
