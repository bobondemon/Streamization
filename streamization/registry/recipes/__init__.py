"""The recipe half: prepared input node -> output node, for one op.

A handler (the sibling `handlers` package) says *what* an op does to the time axis; a recipe
says *how* to compute it once the builder has buffered and padded the input. The two halves
register separately, so teaching the library a new op needs no library edit either side.

    emit     EmitCtx -- the recipe's workbench -- plus register_recipe / recipe_for /
             lookup_recipe. EmitCtx is to a recipe what handlers.context.NodeCtx is to a
             handler: a deliberately narrow view, here of the builder.
    builtin  the nine recipes the library ships

There is no `recurrent` module here, and the absence is the point: an RNN's emitter needs
the state machinery a recipe is not handed, so `builder.emit_rnn` keeps it (see
`builtin`'s docstring, and ch13 §1.2).
"""
