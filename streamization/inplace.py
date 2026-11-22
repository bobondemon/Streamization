"""In-place writes, made explicit before anything else reads the graph.

An fx graph says which value an op reads, not which memory. After `a.add_(1)` as a statement the later readers of
`a` still point at the node that created it, so every pass that takes the graph as data flow -- the analysis (lags),
the builder (FIFOs of old frames), dead code elimination -- would lose the write. Telling which ops write, and which
return views, from their names would be a guess; so the graph is run on the example input and watched:

* a write is an argument whose version counter or geometry changed, whatever op did it;
* an alias is a tensor over the same storage, and two of them conflict when their bytes overlap.

Each value is tracked with the writes it has seen. A reader of memory written since is re-pointed to the write's
result when that is the very same tensor (`a.add_(1); use(a)`). A reader that gets at the write through another
tensor (a view, a detach, a base) has no node to be pointed at and is refused, naming the write -- unless neither
the output nor another write depends on it. So is a write into module state that is read: the next chunk would see
it again. The write itself is then kept off everybody else's memory (a FIFO, the caller's chunk, a value computed
earlier): by its out-of-place twin where that is exact (`relu_`, `inplace=True`), else on a clone of the operand --
not by renaming `add_` to `add`, which promotes the dtype.

Which views alias can depend on the sizes (two crops of a short example share no frame), so when the result rests
on an alias the probe is repeated on a longer sequence and a larger batch and must decide the same. Like the
time-axis analysis this is a probe: a write that hides from the version counter inside a leaf module
(`x.data.add_()`, numpy) is not seen.
"""
from __future__ import annotations

import copy
import math
import weakref
from typing import NamedTuple, Optional

import torch
import torch.fx as fx
import torch.nn.functional as F
from torch.fx import Node
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils._pytree import tree_flatten, tree_map

from .axis import _candidate_steps, _extend
from .errors import AxisTrackingError, UnsupportedOpError
from .sdpa_rewrite import _reads_shape_only
from .tracing import AUGMENTED

WRITES = "writes_in_place"       # on a node that writes into the private clone inserted before it

# In-place activations whose out-of-place form is exact, dtype included. They need no clone, which would sit between
# a conv and its activation, where a backend looks for the pair to fuse.
_TWIN_FNS = {torch.relu_: torch.relu, torch.sigmoid_: torch.sigmoid, torch.tanh_: torch.tanh}
_TWIN_METHODS = {"relu_": "relu", "sigmoid_": "sigmoid", "tanh_": "tanh"}
# ops that read only the shape / dtype / device of some operand: the first, or the second
_SHAPE_OF_FIRST = {"numel", "zeros_like", "ones_like", "full_like", "empty_like", "rand_like", "randn_like",
                   "new_zeros", "new_ones", "new_full", "new_empty", "new_tensor"}
_SHAPE_OF_SECOND = {"view_as", "reshape_as", "expand_as", "type_as"}
# ops that neither write their weights nor return a view of them: the probe shares those instead of copying them
# (every weight of an exported graph is a get_attr)
_READS_WEIGHTS = {"conv1d", "conv2d", "conv_transpose1d", "conv_transpose2d", "linear", "layer_norm", "group_norm",
                  "matmul", "gru", "lstm", "rnn_tanh", "rnn_relu", "dequantize_per_tensor", "dequantize_per_channel"}
_STATE = "writes in place into module state (a parameter, buffer or constant)"


def _op_name(n: Node) -> str:
    """`view_as` for the method, the function and the ATen overload alike."""
    return str(n.target if n.op == "call_method" else getattr(n.target, "__name__", "")).split(".")[0]


def _only_reads(n: Node) -> bool:
    return n.op == "call_function" and _op_name(n) in _READS_WEIGHTS and "out" not in n.kwargs and \
        (isinstance(n.target, torch._ops.OpOverload) or
         (getattr(n.target, "__module__", None) or "torch").startswith("torch"))


class _Region(NamedTuple):
    storage: int                 # identity of the storage
    itemsize: int
    offset: int
    shape: tuple
    stride: tuple

    @property
    def span(self) -> tuple:
        """[lo, hi) in bytes; empty when there is no element."""
        lo = self.offset * self.itemsize
        if 0 in self.shape:
            return lo, lo
        return lo, lo + (sum((d - 1) * s for d, s in zip(self.shape, self.stride)) + 1) * self.itemsize


def _region(t) -> Optional[_Region]:
    """Where `t` lives, None for what has no strided storage (not a tensor, sparse, uninitialised)."""
    if not isinstance(t, torch.Tensor):
        return None
    try:
        return _Region(t.untyped_storage()._cdata, t.element_size(), t.storage_offset(), tuple(t.shape), t.stride())
    except (RuntimeError, NotImplementedError, ValueError):
        return None


def _overlap(a: _Region, b: _Region) -> bool:
    """Whether two strided views share a byte, without allocating their span (views of a band split interleave).

    They do iff offset_b - offset_a = sum(i_k * stride_a[k]) - sum(j_k * stride_b[k]) has a solution in range. Equal
    strides merge into one term, and solving from the largest stride down leaves very few candidates per term.
    """
    (alo, ahi), (blo, bhi) = a.span, b.span
    if a.storage != b.storage or alo == ahi or blo == bhi or ahi <= blo or bhi <= alo:
        return False
    if a == b:
        return True
    terms: dict = {}             # stride in bytes -> the range of its factor
    for sign, r in ((1, a), (-1, b)):
        for d, s in [*[(d, s * r.itemsize) for d, s in zip(r.shape, r.stride)], (r.itemsize, 1)]:
            if d > 1 and s:
                lo, hi = terms.get(s, (0, 0))
                terms[s] = (lo, hi + d - 1) if sign > 0 else (lo - (d - 1), hi)
    levels = []
    least = most = 0             # what the smaller strides can still add
    for s in sorted(terms):
        levels.append((s, *terms[s], least, most))
        least, most = least + s * terms[s][0], most + s * terms[s][1]
    failed: set = set()

    def reaches(k: int, rem: int) -> bool:
        if k < 0:
            return rem == 0
        if (k, rem) in failed:
            return False
        s, lo, hi, least, most = levels[k]
        for i in range(max(lo, -((most - rem) // s)), min(hi, (rem - least) // s) + 1):
            if reaches(k - 1, rem - i * s):
                return True
        failed.add((k, rem))
        return False
    return reaches(len(levels) - 1, blo - alo)


def _version(t: torch.Tensor) -> Optional[int]:
    return None if t.is_inference() else t._version


def _tensors(value) -> list:
    return [v for v in tree_flatten(value)[0] if isinstance(v, torch.Tensor)]


class _Operand(NamedTuple):
    node: Node                   # after re-pointing
    value: object
    tensors: list                # (tensor, region) of every strided tensor in the value


class _Write(NamedTuple):
    node: Node
    regions: tuple               # the written tensor's, before and after (an `out=` may be resized)
    written: Optional[weakref.ref]   # the tensor, when the node returns it: what readers can be re-pointed from
    storage: StorageWeakRef      # held so that the address is not reused for an unrelated tensor


class _Watch(fx.Interpreter):
    """One run of the graph, deciding what `out_of_place` has to change (or raising)."""

    def __init__(self, gm: fx.GraphModule, origin: dict):
        super().__init__(gm)
        self.extra_traceback = False
        self.writes: list = []
        self.by_storage: dict = {}   # storage -> indices into writes
        self.seen: dict = {}         # node -> the writes its value has incorporated
        self.inputs: dict = {}       # node -> its operands' nodes, after re-pointing
        self.repoint: list = []      # (reader, stale node, the write's node)
        self.clone: list = []        # (writer, the nodes of one written operand)
        self.twin: list = []         # (writer, its out-of-place target, the kwargs that change)
        self.stale: list = []        # (reader, the write it has missed)
        self.disjoint: Optional[Node] = None     # a write judged not to touch another view's bytes at these sizes
        self.extents: list = []      # the element counts of the views so judged
        self.copies: dict = {}       # id(attribute) -> what the probe uses for it
        self.state = [*gm.parameters(), *gm.buffers()]      # kept alive, like the copies, for their addresses
        self.origin = dict(origin)   # storage of module state in the probe -> the model's storage it stands for
        for r in map(_region, self.state):
            if r is not None:
                self.origin.setdefault(r.storage, r.storage)
        self.fresh = set(origin)     # the probe's own copies of the buffers
        self.state_reads: list = []  # (reader, the model's storage)
        self.may_write: set = set()  # id(attribute) of those used by more than ops that only read their weights
        for a in gm.graph.nodes:
            if a.op == "get_attr" and not all(_only_reads(u) for u in a.users):
                self.may_write.add(id(self.fetch_attr(a.target)))

    def get_attr(self, target, args, kwargs):
        value = super().get_attr(target, args, kwargs)
        src = _region(value)
        if src is None:
            return value
        if id(value) not in self.copies:
            mine = value
            if src.storage not in self.fresh and id(value) in self.may_write:
                mine = value.detach().clone()       # the probe must not edit the model
            self.copies[id(value)] = mine
            self.origin[_region(mine).storage] = self.origin.setdefault(src.storage, src.storage)
            self.state.append(value)
        return self.copies[id(value)]

    def _missed(self, node: Node, r: _Region) -> list:
        """The writes into the bytes of `r` that `node`'s value has not seen."""
        out = []
        for i in self.by_storage.get(r.storage, ()):
            if i in self.seen.get(node, ()):
                continue
            if any(_overlap(w, r) for w in self.writes[i].regions):
                out.append(i)
            else:
                self.disjoint = self.disjoint or self.writes[i].node
                self.extents += [math.prod(v.shape) for v in (*self.writes[i].regions, r)]
        return out

    def _latest(self, t: torch.Tensor, r: _Region) -> Optional[Node]:
        for i in reversed(self.by_storage[r.storage]):
            w = self.writes[i]
            if w.written is not None and w.written() is t and not self._missed(w.node, r):
                return w.node
        return None

    def run_node(self, n: Node):
        operands, stale = [], {}                    # stale: position of an operand -> a write it has missed
        for a in n.all_input_nodes:
            value = self.env[a]
            ts = [(t, r) for t in _tensors(value) for r in (_region(t),) if r is not None]
            missed = [i for _, r in ts for i in self._missed(a, r)]
            if missed and isinstance(value, torch.Tensor):
                new = self._latest(value, ts[0][1])
                if new is not None:
                    self.repoint.append((n, a, new))
                    a, missed = new, []
            if missed:
                stale[len(operands)] = self.writes[missed[-1]].node
            operands.append(_Operand(a, value, ts))
        self.inputs[n] = [o.node for o in operands]
        before = [(o.node, t, r, _version(t)) for o in operands for t, r in o.tensors]
        augmented = bool(n.meta.get(AUGMENTED)) and bool(operands) and n.all_input_nodes[0] is n.args[0] and \
            isinstance(operands[0].value, torch.Tensor)

        try:
            result = super().run_node(n)
        except Exception as e:
            msg = str(e).split("\n")[0]
            raise AxisTrackingError(n.name, f"fails when the example input is run ({type(e).__name__}: {msg})") from e

        changed = [(a, t, r) for a, t, r, v in before if _version(t) != v or _region(t) != r]
        if augmented:                               # traced out of place, so there is no change to observe
            target = operands[0].value
            if result.dtype != target.dtype or result.shape != target.shape:
                raise UnsupportedOpError(n.name, f"`+=` (or a like assignment) writes in place and keeps {target.dtype} "
                                                 f"{tuple(target.shape)}, but fx traced an out-of-place op that gives "
                                                 f"{result.dtype} {tuple(result.shape)}; write `a = a + b` or cast")
            changed = [(operands[0].node, t, r) for t, r in operands[0].tensors]
        written = {r.storage for _, _, r in changed}
        out = {r.storage for r in map(_region, _tensors(result)) if r is not None}

        for k, o in enumerate(operands):
            if not self._reads_values(n, k, {r.storage for _, r in o.tensors}, bool(written), out):
                continue
            if k in stale:
                self.stale.append((n, stale[k]))
            self.state_reads += [(n, self.origin[r.storage]) for _, r in o.tensors
                                 if r.storage in self.origin and r.storage not in written]
        if n.op == "call_module":                   # a module reads its own state without an edge in the graph
            m = self.fetch_attr(n.target)
            self.state_reads += [(n, self.origin.get(r.storage, r.storage))
                                 for r in map(_region, [*m.parameters(), *m.buffers()]) if r is not None]

        self._record(n, result, operands, changed, out, augmented)
        return result

    @staticmethod
    def _reads_values(n: Node, k: int, storages: set, writes: bool, out: set) -> bool:
        if n.op == "output" or writes:              # a write reads all of its operands, whether or not its result is used
            return True
        if n.op in ("call_function", "call_method"):
            name = _op_name(n)
            if k == 0 and (name in _SHAPE_OF_FIRST or _reads_shape_only(n)):
                return False
            if k == 1 and name in _SHAPE_OF_SECOND:
                return False
        # A result that lives wholly in the operand's storage is a view of it, or one of its elements (the getitem of a
        # tuple): nothing is read yet, and the result carries what it has seen to whoever does.
        return not (out and out <= storages)

    def _record(self, n: Node, result, operands: list, changed: list, out: set, augmented: bool) -> None:
        returned = [x for x in changed if x[1] is result]
        base = [a for a, _, _ in returned[:1]] or \
               [o.node for o in operands if any(r.storage in out for _, r in o.tensors)]
        seen = set.intersection(*[set(self.seen.get(a, ())) for a in base]) if base else set()
        done: set = set()
        for a, t, r in changed:
            if id(t) in done:
                continue
            if returned and t is not result and r.storage == returned[0][2].storage:
                continue                            # an alias of the written tensor: the same counter, the same write
            done.add(id(t))
            in_state = r.storage in self.origin
            if augmented and in_state:
                raise UnsupportedOpError(n.name, f"{_STATE} with `+=` (or a like assignment); every chunk would apply "
                                                 "the write again")
            after = _region(t) or r
            idx = len(self.writes)
            self.writes.append(_Write(n, (r,) if after == r else (r, after), weakref.ref(t) if t is result else None,
                                      StorageWeakRef(t.untyped_storage())))
            for s in {r.storage, after.storage}:
                self.by_storage.setdefault(s, []).append(idx)
            if r.storage in out:
                seen.add(idx)
            if not augmented:
                self._keep_private(n, result, operands, t, in_state)
        self.seen[n] = frozenset(seen)

    def _keep_private(self, n: Node, result, operands: list, t: torch.Tensor, in_state: bool) -> None:
        """Decide how the write `n` does into `t` stays off everybody else's memory."""
        if t is result and t is operands[0].value:
            if n.op == "call_module":
                m = self.fetch_attr(n.target)
                if getattr(m, "inplace", False) and type(m).__module__.startswith("torch."):
                    return                          # torch's own `inplace=True`: the builder runs a copy with it off
            elif n.op == "call_method" and n.target in _TWIN_METHODS:
                self.twin.append((n, _TWIN_METHODS[n.target], {}))
                return
            elif n.op == "call_function":
                if n.target in _TWIN_FNS:
                    self.twin.append((n, _TWIN_FNS[n.target], {}))
                    return
                if n.kwargs.get("inplace") is True and getattr(n.target, "__module__", None) == F.__name__:
                    self.twin.append((n, n.target, {"inplace": False}))
                    return
        if in_state and isinstance(n.target, torch._ops.OpOverload):
            return                                  # export's counters (num_batches_tracked.add_(1)) run once per call
        nodes = tuple(dict.fromkeys(o.node for o in operands if o.value is t))
        if not nodes:
            raise UnsupportedOpError(n.name, "writes in place into a tensor it gets inside a tuple, which cannot "
                                             "be streamed; write it out of place")
        self.clone.append((n, nodes))

    def check(self) -> None:
        """Raise for a write that something that matters reads, and that cannot be expressed as data flow."""
        if not self.writes:
            return
        live, todo = set(), [w.node for w in self.writes] + [n for n in self.module.graph.nodes if n.op == "output"]
        while todo:                                 # what the output or a write depends on
            n = todo.pop()
            if n not in live:
                live.add(n)
                todo += self.inputs.get(n, [])
        for reader, w in self.stale:
            if reader in live:
                raise UnsupportedOpError(
                    w.name, f"writes in place into memory that '{reader.name}' reads afterwards through another tensor "
                            "(a view, an alias or the base of a view), which cannot be streamed; write it out of "
                            "place (`y = y + 1` rather than `y.add_(1)` / `y += 1`)")
        for w in self.writes:
            storage = self.origin.get(w.regions[0].storage)
            if storage is None:
                continue
            # by storage: two views of one buffer, copied for the probe, share no bytes
            reader = next((u for u, s in self.state_reads if s == storage and u in live), None)
            if reader is not None:
                raise UnsupportedOpError(w.node.name, f"{_STATE} that '{reader.name}' reads; every chunk would apply "
                                                      "the write again")

    def plan(self) -> tuple:
        return ([tuple(n.name for n in r) for r in self.repoint],
                [(w.name, [n.name for n in ns]) for w, ns in self.clone],
                [w.name for w, *_ in self.twin])


def _watch(gm: fx.GraphModule, args: tuple) -> _Watch:
    """Run `gm` on copies of the inputs and buffers, outside inference mode (which has no version counters)."""
    with torch.inference_mode(False), torch.no_grad():
        saved = [(m, name, b) for m in gm.modules() for name, b in m._buffers.items() if b is not None]
        fresh: dict = {}             # id(buffer) -> its copy
        origin: dict = {}            # the copy's storage -> the buffer's
        try:
            for m, name, b in saved:
                if id(b) not in fresh:
                    fresh[id(b)] = b.detach().clone()
                    src, dst = _region(b), _region(fresh[id(b)])
                    if src is not None and dst is not None:
                        origin[dst.storage] = src.storage
                m._buffers[name] = fresh[id(b)]
            watch = _Watch(gm, origin)
            watch.run(*tree_map(lambda v: v.detach().clone() if isinstance(v, torch.Tensor) else v, args))
            watch.check()
            for held in (watch.env, watch.copies, watch.state):
                held.clear()                    # only the decisions are needed from here on
            return watch
        finally:
            for m, name, b in saved:
                m._buffers[name] = b


def _recheck(gm: fx.GraphModule, args: tuple, first: _Watch, time_dim: int, batch_dim: Optional[int],
             length_step: Optional[int]) -> None:
    """The decisions of `first` must also hold on a longer sequence and a larger batch."""
    x = args[0]
    named = first.disjoint or first.repoint[0][2]

    def same_decision(x: torch.Tensor, dim: int, steps: list) -> Optional[tuple]:
        """(the larger input, its run), or None when the model runs at none of these sizes."""
        for d in steps:
            bigger = _extend(x, dim, d)
            try:
                watch = _watch(gm, (bigger, *args[1:]))
            except AxisTrackingError:
                continue
            if watch.plan() != first.plan():
                raise UnsupportedOpError(named.name, "writes in place into memory whose aliases change with the "
                                                     f"size of dim {dim}; write it out of place")
            return bigger, watch
        return None

    t = time_dim % x.dim()
    L = x.shape[t]
    # Views judged disjoint need at least L more frames: crops of c and c' frames (both <= L) overlap once the length
    # passes c + c'. A same-tensor alias alone (`contiguous()` returning its input) only needs another size.
    grow = [2 * L, L] if first.disjoint else [L, 2 * L]
    if length_step:
        steps = [-(-d // length_step) * length_step for d in grow]
    else:
        steps = grow + sorted({-(-L // d) * d for d in _candidate_steps()} - set(grow))
    longer = same_decision(x, t, steps)
    if longer is None:
        raise UnsupportedOpError(named.name, "writes in place into aliased memory, and whether the aliases overlap "
                                             "cannot be checked at another length (the model runs at none that was "
                                             "tried); pass length_step, or write it out of place")
    if batch_dim is None or batch_dim % x.dim() == t:
        return
    b = batch_dim % x.dim()
    B = x.shape[b]
    wider = same_decision(x, b, [2 * B, 1] if first.disjoint else [1])     # None: the batch is baked into the model
    if wider is not None and first.disjoint:
        bigger, watch = wider
        if [e * bigger.shape[b] for e in first.extents] != [e * B for e in watch.extents]:
            # some view slices the batch, so it can take both sizes at once for two of them to meet. Views that take
            # the whole batch are spared this run, which is nine times the example.
            same_decision(longer[0], b, [2 * B, 1])


def out_of_place(gm: fx.GraphModule, example_input, time_dim: int = -1, batch_dim: Optional[int] = 0,
                 length_step: Optional[int] = None) -> fx.GraphModule:
    """`gm` with every in-place write visible as data flow, or an UnsupportedOpError naming the write.

    Returns `gm` itself when nothing has to change; else a new GraphModule sharing its parameters.
    Must run before any dead code elimination: an unused write looks dead until its readers point at it.
    """
    args = tuple(example_input) if isinstance(example_input, (tuple, list)) else (example_input,)
    x = args[0]
    if not isinstance(x, torch.Tensor):
        return gm                                   # axis tracking reports the bad input
    watch = _watch(gm, args)
    if watch.disjoint is not None or watch.repoint:
        _recheck(gm, args, watch, time_dim, batch_dim, length_step)
    if not (watch.repoint or watch.clone or watch.twin):
        return gm

    out = fx.GraphModule(gm, copy.deepcopy(gm.graph))
    node = dict(zip(gm.graph.nodes, out.graph.nodes))
    for reader, stale, new in watch.repoint:
        node[reader].replace_input_with(node[stale], node[new])
    for writer, target, kwargs in watch.twin:
        w = node[writer]
        w.target = target
        w.kwargs = {**w.kwargs, **kwargs}
    for writer, operand in watch.clone:
        w = node[writer]
        w.meta[WRITES] = True
        with out.graph.inserting_before(w):
            private = out.graph.create_node("call_method", "clone", (node[operand[0]],), {}, f"{writer.name}_operand")
        for a in operand:
            w.replace_input_with(node[a], private)
    out.graph.lint()
    out.recompile()
    return out
