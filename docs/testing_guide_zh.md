# 做完一個功能:該跑哪一層測試

每一層都比前一層更貴、涵蓋更廣。便宜的常跑,只有改動的範圍需要時才往上升。指令都在 repo 根目錄、用 `.venv/bin/python` 執行。

| 層 | 指令 | 成本 | 什麼時候跑 |
|---|---|---|---|
| 0. 聚焦 | `pytest -p no:logging -p no:warnings -k <名稱>` | 數秒 | 寫程式的當下 |
| 1. 快速子集 | `pytest -p no:logging -p no:warnings -m "not slow"` | 約 1 分鐘 | 每次 commit 前(CI 在 PR 上跑的就是這組) |
| 2. 針對性檢查 | 見下表 | 不一 | 依你動到的東西而定 |
| 3. 完整套件 | `pytest -p no:logging -p no:warnings` | 數分鐘 | 動到分析、builder 或 `steady.py`;合併有風險的改動前 |
| 4. 長搜尋 | `STREAMIZATION_EXAMPLES=1500 pytest -p no:logging -p no:warnings tests/test_property_*.py tests/test_differential.py tests/test_metamorphic.py tests/test_analysis_empirical.py tests/test_error_paths.py` | 數分鐘到一小時 | 改變了串流語意(新的 op 種類、新的 state 型態、新的切 chunk 規則) |
| 5. 覆蓋率 | `uv pip install pytest-cov`,再跑快速子集並加 `--cov=streamization --cov-branch --cov-report=term-missing:skip-covered` | 約 3 分鐘 | 為新程式碼寫完測試後,看哪些分支沒被走到 |

不要未經同意就跑 `examples/gtcrn_*.py`(約一小時、要下載大量資料)。標了 `network` 的測試會下載權重,CI 不會跑。

## 第 2 層:依改動內容要做的檢查

| 你改了 | 另外要做 |
|---|---|
| 新增 op(handler、recipe) | 在 `model_zoo/*.py` 用 `@register(...)` 加一個模型,`test_model_zoo.py`、`test_export.py`、`test_pt2e.py` 會自動撿起來。測試裡註冊 op 一定要用 `scoped()`,否則 `tests/conftest.py` 的洩漏檢查會失敗 |
| 內建註冊表項目(新增、移除、改名、改錯誤字串) | `python tests/regen_registry_golden.py`,逐行看 diff,更新 `tests/test_registry_tables.py` 裡釘住的計數 |
| 分析階段用探測輸入跑的任何東西 | 要放在 `_buffers_preserved` 裡,PT2E observer 才不會被探測資料校準(`test_pt2e.py`);也絕不能用副本取代模型自己的 tensor(`test_live_tensors.py`) |
| `steady.py` 或 builder | `tests/test_steady.py` 與 `tests/test_differential.py`:steady 圖必須與 `forward_gm` bit-exact(多通道 2D conv 可以差 1 ULP) |
| 量化 / PT2E 處理 | `tests/test_pt2e.py` 與 `tests/test_quant_handlers.py`(需要 torchao,沒有就跳過) |
| 新加的 zoo 模型很慢 | 用 `--durations` 重新量測,必要時加進 `tests/conftest.py` 的 `_SLOW_ZOO` |
| 新的拒絕(`UnsupportedOpError` 等) | 寫一個用 `match=` 比對訊息、並確認節點名稱的測試。先確認這個錯誤走得到(見下) |

## 寫得出會失敗的測試

- **「串流等於離線」不夠。** `assert_streams_equal` 比的是串流與同一個模組的離線結果,所以預設值錯、參數傳錯位置、bias 錯,兩邊都一樣。要加獨立的參考實作,或直接釘住 spec 欄位(`kind`、`time_dim`、`k_eff`、`s`、`extra[...]`)。
- **釘住 state,連 dtype。** `StateSpec` 的各欄位(shape、dtype、`init_value`、frames),以及 `forward_gm` 寫回的 state 的 dtype。曾有 int8 delay line 寫回 float,串流結果正確,state 卻是錯的。
- **確認錯誤路徑走得到。** 改變序列長度的探測,以及 `torch.fx` 把 `F.interpolate` 這類包裝函式的所有關鍵字都補成明確值,會讓很多錯誤與預設值根本走不到。測一個走不到的分支,會在什麼都沒測的情況下通過。
- **用多種切法**,包含 hop 為 1 與除不盡長度的切法;契約是「任意切法」。
- **要測 flush**:`concat(串流輸出) + flush` 才是必須等於離線的東西。

## Mutation testing 不屬於例行流程

fork 模式下 mutmut 的「被殺」不可信:用全新的 pytest 逐個 mutant 重跑它判定「被殺」的,約每五個就有一個其實存活。整輪跑很慢,
存活者又多半是等價或走不到,所以不要整檔跑。要檢查某個測試看起來偏弱的小函式,套用單一 mutant 再跑一般 pytest
(做法見 `CLAUDE.md` 的 mutation 段落:`mutmut apply <name>`、跑測試、再 `git checkout` 還原該檔);存活的 mutant 只有在
「與原程式不等價」時才算真的缺口。找「沒測到的分支」用覆蓋率(第 5 層)便宜得多。
