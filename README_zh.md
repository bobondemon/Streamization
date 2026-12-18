# STEP: 分毫不差的 Stateful 轉換

English version: [README.md](README.md)

> **你的模型真的能串流嗎？查個清楚，再拿到它分毫不差的 stateful 版本。**

序列模型能不能逐 chunk 執行，是模型本身的性質，和程式怎麼寫無關。STEP 拿你平常寫、平常訓練的那份模型（一次吃整條序列），
逐一檢查每個 op 的兩個上限：最多要往後看多遠，以及兩次呼叫之間要記住多少。兩者都有上限的話，它會產生逐 chunk 執行的
stateful 版本，並回報需要的延遲與記憶體；不論輸入怎麼切，串流輸出都和 offline 一樣（只差浮點數捨入）。
做不到、或有還不支援的 op 時，它會拒絕並指出是哪個 node，絕不近似。

Python 套件叫 `streamization`。目前版本：**v1.2.0**（[release notes](https://github.com/bobondemon/Streamization/releases/tag/v1.2.0)）。

一支約 2 分鐘的動畫用最小的例子說明這個概念：

https://github.com/user-attachments/assets/99fd25e5-a63b-4bc4-953c-a4df76d1cf6a

觀念、用法與設計寫在教材裡：<https://bobondemon.github.io/Streamization/>（英文版：<https://bobondemon.github.io/Streamization/en/>），
原始檔在 [`docs/`](docs/index.qmd) 與 [`docs/_en/`](docs/_en/index.qmd)。

## 快速上手

`streamize` 會產生兩張圖：`forward_gm` 每次吃一個 chunk 和上一次留下的 state；`flush_gm` 在最後呼叫一次，
吐出模型還在等的那幾個 frame。

```python
import torch
from torch import nn
from streamization import streamize

model = nn.Sequential(
    nn.Conv1d(1, 8, kernel_size=5, padding=2), nn.ReLU(),
    nn.Conv1d(8, 1, kernel_size=3, padding=1),
).eval()
x = torch.randn(1, 1, 200)                       # (batch, channels, time)

result = streamize(model, x, time_dim=-1)        # 不能串流就拒絕，並指出是哪個 node

state = result.init_state()
outs = []
for chunk in x.split([7, 50, 1, 142], dim=-1):   # 任意切法
    y, *state = result.forward_gm(chunk, *state) # 吃一個 chunk，state 帶到下一次
    outs.append(y)
y, *_ = result.flush_gm(x[..., :0], *state)      # 最後一次：吐出還留著的 frame
outs.append(y)
print(torch.allclose(torch.cat(outs, dim=-1), model(x), atol=1e-6))  # True

print(result.analysis)   # 報告：每個 node 的 window、延遲與 state，最後是 lookahead 與 buffer 大小
```

`result.runner()` 把迴圈包好了：`result.runner().run(x, chunk_sizes=[7, 50, 1, 142])` 一次串流完並接好輸出。
`result.analysis.to_dict()` 則把報告轉成資料。

## 環境

環境由 [uv](https://docs.astral.sh/uv/) 管理：`.python-version` 固定 Python 3.10，`uv.lock` 鎖定所有相依套件。

```bash
uv sync --all-extras --inexact
```

`--inexact` 會保留手動安裝的套件；單純的 `uv sync` 會把它們移除。只想裝一部分時，指定需要的 extra
（`uv sync --extra dev --inexact`）：

| Extra | 提供 | 用途 |
|---|---|---|
| `dev` | pytest、hypothesis | 測試 |
| `pt2e` | torchao | 量化 |
| `executorch` | executorch | lower 到 XNNPACK |
| `audio` | soundfile | 會讀寫音檔的範例 |
| `gtcrn` | einops、pyarrow、pesq、pystoi | GTCRN 範例 |

pre-trained 的 Demucs 範例另外需要 `denoiser`。它的 metadata 會把 `torchaudio` 和 `torch` 綁死，所以不放進 lock，只安裝模組本身：

```bash
uv pip install --python .venv/bin/python --no-deps denoiser
```

要更動相依套件：修改 `pyproject.toml`、執行 `uv lock`，兩個檔案一起 commit。

## 資料夾

| 路徑 | 內容 |
|---|---|
| `streamization/` | 函式庫本體；`streamize()` 在 `__init__.py` |
| `streamization/registry/handlers/` | 每種 op：它對時間軸做了什麼 |
| `streamization/registry/recipes/` | 每種 op：拿到 buffer 好的 chunk 要怎麼算 |
| `streamization/ops/` | 可以放進你自己模型裡的可串流 layer |
| `model_zoo/` | 回歸測試用的模型，也包含必須被拒絕的模型 |
| `tests/` | 測試 |
| `examples/` | 可直接執行的範例（見下表）；下載放在 `examples/data/`，結果放在 `examples/output/` |
| `docs/` | 教材（繁體中文） |
| `docs/_en/` | 教材的英文版（獨立的 Quarto 專案） |
| `CLAUDE.md`、`.claude/skills/` | 給 Claude 的說明；`AGENTS.md` 連到 `CLAUDE.md`，給其他 coding agent 用 |

### 範例

| Script | 示範什麼 | Extra | 下載 |
|---|---|---|---|
| `crnn.py` | 報表與串流的完整流程；從這個開始 | 不需要 | 不需要 |
| `rf_backbones.py` | receptive field 對照公開的參考數字 | 不需要 | 不需要 |
| `ospatialnet.py` | online SpatialNet 沿時間用 attention、retention 或 Mamba，以及會被拒絕的一般 causal attention | 不需要 | 不需要 |
| `pt2e_crnn.py` | 用串流資料校正，再串流 int8 模型 | `pt2e` | 不需要 |
| `pt2e_xnnpack.py` | 在 XNNPACK 上串流 int8 模型 | `pt2e`、`executorch` | 不需要 |
| `demucs_dns48.py` | pre-trained 的波形語音增強 | `audio` + `denoiser` | 71 MB |
| `gtcrn_dns3.py` | pre-trained 的頻譜語音增強 | `audio`、`gtcrn` | 很小 |
| `official_streamers.py` | 和作者手寫的串流版比較（Demucs、GTCRN），約一小時 | `audio`、`gtcrn` + `denoiser` | 71 MB + 132 MB |
| `gtcrn_pt2e.py` | 在真實資料集上量化 GTCRN，約一小時 | 全部 | 547 MB |
| `gtcrn_pt2e_rounding.py` | 量化後的串流和 offline 差在哪：逐個 node 找出捨入的源頭，約 40 分鐘 | 全部 | 547 MB |
| `gtcrn_xnnpack.py` | 在 XNNPACK 上驗證逐 bit 相同，約一小時 | 全部 | 547 MB |

## 指令

以下指令都在 repo 根目錄執行。

```bash
.venv/bin/python examples/crnn.py                                        # 第一個範例
.venv/bin/python -m pytest -p no:logging -p no:warnings -m "not slow"    # 快速測試，1-2 分鐘
.venv/bin/python -m pytest -p no:logging -p no:warnings                  # 全部測試，數分鐘
uv run --group site quarto preview docs                                  # 閱讀教材
uv run --group site quarto preview docs/_en                              # 閱讀英文版
```

每個 preview 只有一個語言。要建出含兩個語言的完整網站（英文版在 `en/` 底下），再開 `docs/_site/`：

```bash
uv run --group site quarto render docs && uv run --group site quarto render docs/_en && rm -rf docs/_site/en && mv docs/_en/_site docs/_site/en
```

`site` group 第一次安裝時會下載 Quarto（約 240 MB）。每次推到 `master` 且碰到 `docs/` 的改動，都會重建並發佈線上教材。

## 引用

如果你的研究用到 STEP，請引用它。GitHub 頁面上的「Cite this repository」按鈕（來自
[`CITATION.cff`](CITATION.cff)）也提供其他格式。

```bibtex
@software{chen2026step,
  author  = {Chen, Chih-Sheng},
  title   = {{STEP}: Stateful Transformation with Exact Parity},
  year    = {2026},
  url     = {https://github.com/bobondemon/Streamization},
  license = {MIT}
}
```

## 授權

MIT，見 [`LICENSE`](LICENSE)。
