"""Characterization tests for the registry dispatch tables.

These lock the *resolved* contents of FUNCTION_TABLE / METHOD_TABLE / MODULE_TABLE so that
splitting registry.py into a package, and later rebuilding the tables from priority bands,
cannot silently add, drop or re-resolve an entry. Regenerate the golden with:

    .venv/bin/python tests/regen_registry_golden.py

and review the diff by eye -- a rename shows up as a label change, a lost handler as a
removed key.
"""
import json
import pathlib

import pytest
import torch
import torch.nn as nn

from streamization import registry as R
from registry_fingerprint import dump_tables

GOLDEN = pathlib.Path(__file__).parent / "registry_golden.json"


def _tables():
    """The three dispatch tables as plain {key: handler} / [(types, handler)]."""
    reg = R.REGISTRY
    return reg.function_table(), reg.method_table(), reg.module_table()


def _resolve_module(m: nn.Module):
    return R.REGISTRY.lookup_module(m)


def _resolve_function(target):
    fn, _, _ = _tables()
    return fn.get(target)


def _resolve_method(name: str):
    _, me, _ = _tables()
    return me.get(name)


# --------------------------------------------------------------------------------------
# census
# --------------------------------------------------------------------------------------


def test_table_census_matches_golden():
    """Every key and its handler's identity, unchanged."""
    got = dump_tables(*_tables())
    want = json.loads(GOLDEN.read_text())
    for section in ("functions", "methods"):
        assert set(got[section]) == set(want[section]), f"{section}: key set changed"
        bad = {k: (want[section][k], got[section][k])
               for k in want[section] if want[section][k] != got[section][k]}
        assert not bad, f"{section}: handler changed for {bad}"
    assert got["modules"] == want["modules"], "the module table gained or lost an entry"
    assert got["handlers"] == want["handlers"], "a handler's body fingerprint changed"


def test_table_sizes():
    """Pinned. ch09 section 1.2 quotes 186 functions; that included torch.contiguous_format,
    a memory_format enum that is not callable and so could never be a call target.

    The ATen entries (torch.export graphs) are counted apart: one per overload and packet, so their
    number follows the installed torch rather than this library."""
    fn, me, mod = _tables()
    py_fn = [k for k in fn if not isinstance(k, (torch._ops.OpOverload, torch._ops.OpOverloadPacket))]
    n_types = sum(len(t) if isinstance(t, tuple) else 1 for t, _ in mod)
    assert (len(py_fn), len(me), len(mod), n_types) == (188, 143, 51, 77)
    assert len(fn) - len(py_fn) > 300


# --------------------------------------------------------------------------------------
# resolution spot-checks: cases where a wrong answer is plausible
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("module, label", [
    (nn.LSTM(4, 4), "rnnmodule"),                 # via nn.RNNBase
    (nn.GRU(4, 4), "rnnmodule"),                  # via nn.RNNBase
    (nn.ZeroPad2d(1), "padmodule"),               # subclass of nn.ConstantPad2d
    (nn.ConstantPad1d(1, 0.0), "padmodule"),
    (nn.Dropout(), "elementwisespec"),                # via the _UNARY_MODULES fallback tuple
    (nn.ReLU6(), "elementwisespec"),                  # subclass of nn.Hardtanh, same handler
    (nn.BatchNorm1d(4), "batchnorm"),
    (nn.Conv1d(2, 2, 3), "convmodule"),
    (nn.MaxPool1d(3), "poolmodule"),
])
def test_module_resolution(module, label):
    h = _resolve_module(module)
    assert h is not None, f"{type(module).__name__} resolved to nothing"
    assert h.__qualname__.split(".<locals>.")[0].replace("_", "").lower() == label


def test_forbidden_modules_are_rejected():
    for m in (nn.LocalResponseNorm(2), nn.MultiheadAttention(4, 2), nn.AdaptiveAvgPool1d(4),
              nn.Embedding(4, 4), nn.LSTMCell(4, 4), nn.ReflectionPad1d(1)):
        h = _resolve_module(m)
        assert h is not None and "forbidden" in h.__qualname__.replace("_", "").lower(), \
            f"{type(m).__name__} is no longer forbidden"


def test_function_overrides():
    """torch.reshape is written twice (layout, then view); view must win."""
    assert _resolve_function(torch.reshape).__qualname__.replace("_", "") == "view"
    # flatten too is written twice (layout sweep, then _flatten, which also spots a time interleave)
    assert _resolve_function(torch.flatten).__qualname__.replace("_", "") == "flatten"
    # reductions beat the binary sweep; operator.* int arithmetic beats the unary sweep
    assert "dimop" in _resolve_function(torch.max).__qualname__.replace("_", "").lower()
    assert _resolve_function(torch.maximum).__qualname__.replace("_", "") == "elementwisespec"
    import operator
    assert _resolve_function(operator.pow).__qualname__.replace("_", "") == "intarith"
    assert _resolve_function(torch.pow).__qualname__.replace("_", "") == "elementwisespec"


def test_method_overrides():
    assert _resolve_method("reshape").__qualname__.replace("_", "") == "view"
    assert _resolve_method("view").__qualname__.replace("_", "") == "view"
    assert _resolve_method("flatten").__qualname__.replace("_", "") == "flatten"
    assert "dimop" in _resolve_method("max").__qualname__.replace("_", "").lower()


# --------------------------------------------------------------------------------------
# the one ordering guarantee that is genuinely load-bearing
# --------------------------------------------------------------------------------------


def test_user_registration_beats_builtin_and_forbidden():
    """A register_* call must win over a shipped handler for the same type."""
    saved = R.REGISTRY.snapshot()
    try:
        sentinel = lambda ctx: None
        R.register_handler(nn.Conv1d, sentinel)          # over a builtin
        assert _resolve_module(nn.Conv1d(2, 2, 3)) is sentinel
        R.register_handler(nn.LocalResponseNorm, sentinel)       # over a forbidden entry
        assert _resolve_module(nn.LocalResponseNorm(2)) is sentinel
    finally:
        R.REGISTRY.restore(saved)
    assert _resolve_module(nn.Conv1d(2, 2, 3)) is not sentinel


# --------------------------------------------------------------------------------------
# what makes the module table's order safe to change
# --------------------------------------------------------------------------------------


def _module_rows():
    """[(types tuple, handler)] in resolution order, in either era of the API."""
    return [(t if isinstance(t, tuple) else (t,), h) for t, h in _tables()[2]]


def test_no_module_entry_shadows_a_later_one():
    """No entry is a base class of a later entry with a different handler.

    This is the property that makes the builtin ordering irrelevant, and therefore makes it
    safe to group the registrations by op family. If it ever stops holding, the table has
    become order-sensitive and the census above is no longer a sufficient check.
    """
    rows = _module_rows()
    shadowed = []
    for i, (ta, ha) in enumerate(rows):
        for tb, hb in rows[i + 1:]:
            if ha is hb:
                continue
            for x in ta:
                for y in tb:
                    if x is not y and issubclass(y, x):
                        shadowed.append((x.__name__, y.__name__))
    assert not shadowed, f"the module table is order-sensitive: {shadowed}"


def test_fallback_sweep_is_last():
    """The broad unary-activation tuple must never preempt a specific handler."""
    types, _ = _module_rows()[-1]
    assert len(types) > 20 and nn.Dropout in types and nn.Identity in types


# --------------------------------------------------------------------------------------
# priority bands: the registrations must not depend on install order
# --------------------------------------------------------------------------------------


def _dump(reg):
    from registry_fingerprint import dump_tables
    return dump_tables(reg.function_table(), reg.method_table(), reg.module_table())


def test_install_order_does_not_matter():
    """Installing the op modules in any order produces the same tables."""
    import itertools
    import random

    from streamization.registry.core import _OP_MODULES, _install_forbidden
    from streamization.registry.tables import Registry

    def build(order):
        reg = Registry()
        for mod in order:
            mod.install(reg)
        _install_forbidden(reg)
        return reg

    want = _dump(build(_OP_MODULES))
    orders = [tuple(reversed(_OP_MODULES))]
    rng = random.Random(0)
    for _ in range(4):
        o = list(_OP_MODULES)
        rng.shuffle(o)
        orders.append(tuple(o))
    for order in orders:
        assert _dump(build(order)) == want, f"tables differ for install order {[m.__name__ for m in order]}"


def test_forbidden_installed_first_is_not_required():
    """Forbidden entries win by band, not by being installed before the builtins."""
    from streamization.registry.core import _OP_MODULES, _install_forbidden
    from streamization.registry.tables import P_BUILTIN, P_FORBIDDEN, Registry

    reg = Registry()
    _install_forbidden(reg)                      # deliberately first this time
    for mod in _OP_MODULES:
        mod.install(reg)
    assert "forbidden" in reg.lookup_module(nn.LocalResponseNorm(2)).__qualname__.replace("_", "")
    bands = [e.priority for e in reg.modules]
    assert bands == sorted(bands), "module table is not sorted by band"
    assert max(i for i, b in enumerate(bands) if b == P_FORBIDDEN) < \
           min(i for i, b in enumerate(bands) if b == P_BUILTIN)


def test_reshape_wins_over_the_layout_sweep_either_way():
    """torch.reshape is in the layout list (P_FALLBACK) and registered as view (P_BUILTIN)."""
    from streamization.registry.handlers import pointwise, shape
    from streamization.registry.tables import Registry

    for order in ((pointwise, shape), (shape, pointwise)):
        reg = Registry()
        for mod in order:
            mod.install(reg)
        assert reg.lookup_function(torch.reshape).__qualname__.replace("_", "") == "view"
