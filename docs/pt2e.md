# Streamizing an exported / PT2E-quantized graph

Status: **not supported out of the box, but reachable.** The dispatch machinery needs no
change; what is missing is an ATen handler pack and a pre-processing step. This note records
what was measured on torch 2.13 so the work can start from facts rather than guesses.

## What already works

`torch.export.export(...).module()` keeps weights as `get_attr` and the model's single
`placeholder`, so it matches what `streamize()` expects. `node.target` becomes a
`torch._ops.OpOverload`, which is hashable, so the function table takes it as a key
**unchanged** -- teaching the library an ATen op is `reg.function(aten.conv1d.default, ...)`,
not a new dispatch mechanism.

`aten.conv1d.default`'s signature is `(input, weight, bias, stride, padding, dilation,
groups)`, identical to the names `window.conv_fn` binds, so the existing handler is reusable
as-is apart from the defaults (below).

Measured end to end on `Conv1d -> ReLU`, after the two pre-processing steps:

```
streamized OK | min_hop 2 | states [('s0_conv1d_fifo', 'fifo', 1)]
max abs err vs offline: 2.38e-07
```

and with PT2E-shaped fake-quant arithmetic (`clamp(round(x/scale)+zp)` then `(q-zp)*scale`)
in front of it: `max abs err 1.19e-07`.

## The five blockers

1. **Export bakes in the sequence length.** Without `dynamic_shapes`, export inserts a
   `_guards_fn` module asserting `x.size()[2] == 32`, and the 2L length probe in `axis.py`
   fails immediately with `AxisTrackingError: node '_guards_fn': fails when the sequence
   length changes`. Export with `dynamic_shapes={'x': {2: torch.export.Dim('T')}}`.
2. **The guard node still has to go.** Even with a dynamic dim, `Dim(min=4)` asserts
   `x.size()[2] >= 4` at *runtime*, and streaming feeds shorter chunks:
   `AssertionError: Guard failed`. A PT2E integration must erase the guard `call_module`
   nodes from the graph before streamizing.
3. **`_guards_fn` returns `None`**, so it cannot be registered as pointwise -- that yields
   `time axis lost in elementwise op`. It needs a handler returning `Kind.CONST`.
4. **ATen schemas want list-valued arguments.** An exported node is
   `aten.conv1d.default(x, w, b, [2], [1])` with `dilation` and `groups` omitted, so
   `bind_args` fills in the Python-API defaults (`1`, an int) and the call fails with
   `TypeError: 'int' object is not iterable`. The ATen pack needs its own defaults.
5. **`call_method` disappears and `call_module` nearly does.** Every handler that reads
   `ctx.module` -- `conv_module`, `pool_module`, `rnn_module`, `layernorm_module` -- is
   inapplicable; only the functional handlers are reachable.

## Two more differences below `run_decompositions()`

* **Parameters are lifted to placeholders.** `ep.graph_module` has eight placeholders
  (`p_c_weight`, `b_b_running_mean`, ... , `x`) while `streamize()` assumes one input.
  **Use `ep.module()`, not `ep.graph_module`.**
* **Ops get more general.** `aten.convolution.default` covers conv *and* transposed conv via
  a `transposed` bool at argument 6, so one handler must branch to WINDOW or CONVT.
  `aten.slice.Tensor` uses `INT64_MAX` as the "no end" sentinel, which the handler must read
  as `None` to reach CROP_HEAD. BatchNorm becomes a tuple-returning
  `_native_batch_norm_legit_no_training` plus a `getitem`, so its handler must set
  `extra["outputs"]`.

## The quantization ops themselves

* `quantize_per_tensor` / `dequantize_per_tensor` are pointwise along time -- the scale and
  zero point are scalars. These are the easy ones.
* `quantize_per_channel` / `dequantize_per_channel` are pointwise too as long as `axis` is
  not the time axis; one dim check, the same shape as `pointwise.dim_op`.
* **Observers (the `prepare_pt2e` stage) should be rejected.** An observer's forward is the
  identity, but it accumulates min/max over the whole sequence, so feeding it in chunks
  changes the statistics it records. Reject by default; opt in explicitly.

Note: torch 2.13 moved `quantize_pt2e` out of `torch.ao` and this repo does not depend on
`torchao`, so the real `quantized_decomposed` ops were not exercised; the arithmetic above
is the equivalent fake-quant form.

## Why this fits the current design

An ATen pack is a new module with an `install(reg)` and nothing else: the priority bands
make it order-independent, `scoped()` makes enabling it reversible, and `install_builtins`
already takes a target registry, so a registry holding only ATen handlers is a small step.

The compute registry is what makes it possible at all. An ATen recipe cannot call
`gm.get_submodule(target)` -- there is no module -- so it must re-emit the ATen call with the
time-axis padding zeroed. Before recipes were registrable, that meant editing `builder.py`.
