# STEP: Stateful Transformation with Exact Parity

繁體中文版：[README_zh.md](README_zh.md)

> **Is your model really streamable? Find out, and get its exact stateful form.**

STEP is the project; its Python package is `streamization` (`import streamization`), the name the code and the
folders use. The acronym says what you get back: a *stateful* chunk-by-chunk form, *transformed* from your own model
rather than rewritten by hand, with *exact parity* to the offline output however the input is cut (up to
floating-point rounding). The line above was the project's first title, and it is still the shortest pitch: find out
whether the model streams, and if it does, get that form.

Current release: **v1.2.0** ([release notes](https://github.com/bobondemon/Streamization/releases/tag/v1.2.0)). The version is set in `pyproject.toml`.

Whether a sequence model can run chunk by chunk is a property of the model, not of how its code is written.
`streamization` takes the model as you write and train it, over the whole sequence, and checks every op for two
bounds: how far ahead it has to look, and how much it has to remember between calls. If both are bounded, it builds
the stateful chunk-by-chunk form and reports the delay and memory that takes. Concatenating the streamed outputs
and the final flush gives the offline output up to floating-point tolerance, however the input is cut. An op that
cannot stream, or that it does not handle yet, is refused with the name of the node. It does not make a model
streamable, and it does not approximate one that is not.

A two-minute animation walks through the idea on the smallest example: why cutting a conv apart computes wrong,
how the stream matches offline with a little state, and how STEP refuses what cannot stream.

https://github.com/user-attachments/assets/2459e1ba-d036-4069-a04a-e6f9be480031

This page covers a minimal example, the environment and the folders. The concepts, the usage and the design are taught in the book
in [`docs/`](docs/index.qmd) (Traditional Chinese, built with Quarto), with an English edition in
[`docs/_en/`](docs/_en/index.qmd). Every page has a switch to the same page in the other language.
Read it online at <https://bobondemon.github.io/Streamization/> (English: <https://bobondemon.github.io/Streamization/en/>).

## Quick start

`streamize` gives back two graphs: `forward_gm` takes one chunk and the carried state, and `flush_gm` is called
once at the end to emit the frames the model was still waiting for. Cut the input however you like: the
concatenated outputs match the offline model.

```python
import torch
from torch import nn
from streamization import streamize

model = nn.Sequential(
    nn.Conv1d(1, 8, kernel_size=5, padding=2), nn.ReLU(),
    nn.Conv1d(8, 1, kernel_size=3, padding=1),
).eval()
x = torch.randn(1, 1, 200)                       # (batch, channels, time)

result = streamize(model, x, time_dim=-1)        # refused, naming the node, if it cannot stream

state = result.init_state()
outs = []
for chunk in x.split([7, 50, 1, 142], dim=-1):   # any chunking
    y, *state = result.forward_gm(chunk, *state) # one chunk in, state carried to the next call
    outs.append(y)
y, *_ = result.flush_gm(x[..., :0], *state)      # once at the end: the frames still held
outs.append(y)
print(torch.allclose(torch.cat(outs, dim=-1), model(x), atol=1e-6))  # True

print(result.analysis)   # the report: per node, its window, delay and state; then lookahead and buffer sizes
```

`result.runner()` wraps the loop: `result.runner().run(x, chunk_sizes=[7, 50, 1, 142])` streams and concatenates
in one call. `result.analysis.to_dict()` gives the report as data.

## Environment

[uv](https://docs.astral.sh/uv/) manages the environment: `.python-version` pins Python 3.10 and `uv.lock` pins
every dependency.

```bash
uv sync --all-extras --inexact
```

`--inexact` keeps packages that were installed by hand; a plain `uv sync` removes them. To install less, name
the extras you need (`uv sync --extra dev --inexact`):

| Extra | Provides | Needed for |
|---|---|---|
| `dev` | pytest, hypothesis | the tests |
| `pt2e` | torchao | quantization |
| `executorch` | executorch | lowering to XNNPACK |
| `audio` | soundfile | the examples that read or write audio |
| `gtcrn` | einops, pyarrow, pesq, pystoi | the GTCRN examples |

The pretrained Demucs example also needs `denoiser`. It stays out of the lock because its metadata would pin
`torchaudio` against `torch`, so install the module alone:

```bash
uv pip install --python .venv/bin/python --no-deps denoiser
```

To change a dependency, edit `pyproject.toml`, run `uv lock`, and commit both files together.

## Folders

| Path | Contents |
|---|---|
| `streamization/` | the library; `streamize()` is in `__init__.py` |
| `streamization/registry/handlers/` | per op: what it does to the time axis |
| `streamization/registry/recipes/` | per op: how to compute it on a buffered chunk |
| `streamization/ops/` | streamable layers to use inside your own model |
| `model_zoo/` | the models used for regression testing, including ones that must be refused |
| `tests/` | the test suite |
| `examples/` | runnable scripts (below); downloads go to `examples/data/`, results to `examples/output/` |
| `docs/` | the book (Traditional Chinese) |
| `docs/_en/` | the book, English edition (its own Quarto project) |
| `CLAUDE.md`, `.claude/skills/` | instructions for Claude |

### Examples

| Script | What it shows | Extras | Download |
|---|---|---|---|
| `crnn.py` | report and streaming, end to end; start here | none | none |
| `rf_backbones.py` | receptive fields against a published reference | none | none |
| `ospatialnet.py` | online SpatialNet with attention, retention or Mamba over time, and the plain causal attention that is refused | none | none |
| `pt2e_crnn.py` | calibrate on a stream, then stream the int8 model | `pt2e` | none |
| `pt2e_xnnpack.py` | an int8 stream on XNNPACK | `pt2e`, `executorch` | none |
| `demucs_dns48.py` | pretrained waveform speech enhancement | `audio` + `denoiser` | 71 MB |
| `gtcrn_dns3.py` | pretrained spectral speech enhancement | `audio`, `gtcrn` | small |
| `official_streamers.py` | our streams vs the authors' hand-written ones (Demucs, GTCRN), about an hour | `audio`, `gtcrn` + `denoiser` | 71 MB + 132 MB |
| `gtcrn_pt2e.py` | quantized GTCRN on a real dataset, about an hour | all | 547 MB |
| `gtcrn_pt2e_rounding.py` | where a quantized stream differs from offline: rounding ties, node by node, about 40 minutes | all | 547 MB |
| `gtcrn_xnnpack.py` | bit-exactness on XNNPACK, about an hour | all | 547 MB |

## Commands

Run these from the repository root.

```bash
.venv/bin/python examples/crnn.py                                        # the first example
.venv/bin/python -m pytest -p no:logging -p no:warnings -m "not slow"    # fast tests, 1-2 minutes
.venv/bin/python -m pytest -p no:logging -p no:warnings                  # all tests, several minutes
uv run --group site quarto preview docs                                  # read the book
uv run --group site quarto preview docs/_en                              # read the English edition
```

Each preview shows one language. To try the language switch, build the whole site with both languages (the English one is served under `en/`) and open `docs/_site/`:

```bash
uv run --group site quarto render docs && uv run --group site quarto render docs/_en && rm -rf docs/_site/en && mv docs/_en/_site docs/_site/en
```

The `site` group downloads Quarto (about 240 MB) the first time it is installed.
On every push to `master` that touches the book, the `Book` workflow (`.github/workflows/book.yml`) runs these same
steps and publishes the site to GitHub Pages, so the online book always matches `master`.

## Citation

If you use STEP in your research, please cite it. GitHub's "Cite this repository" button (from
[`CITATION.cff`](CITATION.cff)) gives the same entry in other formats.

```bibtex
@software{chen2026step,
  author  = {Chen, Chih-Sheng},
  title   = {{STEP}: Stateful Transformation with Exact Parity},
  year    = {2026},
  url     = {https://github.com/bobondemon/Streamization},
  license = {MIT}
}
```

## License

MIT, see [`LICENSE`](LICENSE).
