"""The handler half: NodeCtx -> TemporalSpec, one module per op family.

A handler reads the numbers off an op -- kernel, stride, padding, upsample factor -- and
returns the TemporalSpec saying how that op behaves along time. It emits nothing; emitting
is the sibling `recipes` package.

    context    NodeCtx: everything a handler may ask about one node
    helpers    the spec constructors (const_spec, elementwise_spec, layout_spec, forbidden)
               and the argument readers (bind_args, single_time_input, ntuple, ...)
    names      the literal op name / type lists -- data only, no logic
    window     conv / pool / pad           -> Kind.WINDOW, plus `window_spec`
    resample   transposed conv / upsample  -> Kind.CONVT / UPSAMPLE, plus `convt_spec`,
               `upsample_spec`
    recurrent  nn.RNN / GRU / LSTM         -> Kind.RNN
    pointwise  elementwise, reductions, norms, Linear, matmul, GLU
    shape      getitem / getattr / size / int arithmetic / view

`helpers` and `names` import nothing from the op modules, so the op modules may all depend
on them without an import cycle.
"""
