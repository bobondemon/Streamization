# Streamization 是怎麼運作的 — 學習大綱

這是一份針對本 repo 的「由淺入深」課程：**如何把 offline 的 `torch.fx.GraphModule` 轉成逐 chunk 處理、且結果完全一致（exact）的 streaming `GraphModule`，以及 receptive field（感受野）/ frame rate（幀率）/ padding / buffer 記憶體是怎麼算出來的。** 每一章都先講「觀念」（來源：`README.md` 與 Distill 文章 [Araujo et al. 2019, *Computing Receptive Fields of Convolutional Neural Networks*](https://distill.pub/2019/computing-receptive-fields/)），再指出「本 repo 的哪一段程式碼（`檔名:行號`）」實作了這個觀念，接著手算一個數值範例，最後附動手練習與參考解答。

English version: [table_of_content.md](table_of_content.md)（每章皆有對應的英文 `*.md`）。

## 使用方式

* 先照 `README.md` 建好環境（`uv sync --all-extras`），之後所有片段都在 repo 根目錄用 `.venv/bin/python` 執行。
* 依序閱讀。Part I 只需要會用公開 API；Part II 依 pipeline 順序逐檔讀原始碼；Part III 講驗證方法與真實模型案例。
* 每章格式固定：**目標 → 觀念 → 程式碼在哪裡 → 手算範例 → 練習（含解答）→ 下一章**。
* 把 `examples/output/crnn/report.txt` 開在旁邊：它是全書共用的範例（Conv → residual → MaxPool → GRU → Linear），好幾章會手算重現裡面的數字。

## Part I — 觀念篇

| # | 章節 | 你會學到 | 主要來源 |
|---|---|---|---|
| 1 | [總覽：offline 與 streaming](ch01_overview_zh.md) | 什麼是 streamization、10 行 API、六階段 pipeline、如何跑 examples 與 tests | `README.md`、`streamization/__init__.py`、`examples/crnn.py` |
| 2 | [`torch.fx` 入門](ch02_torch_fx_primer_zh.md) | 只講本 repo 用到的部分：`symbolic_trace` 與它的限制、`Graph`/`Node`/`GraphModule`、`Interpreter`/`ShapeProp`、原地改圖與建新圖（`node_copy`、`map_arg`、`lint`）、graph 裡的 Python int | `torch.fx`（本 repo 的用法留到第 8、12–13、14 章） |
| 3 | [單一路徑網路的 receptive field](ch03_receptive_field_single_path_zh.md) | Distill 式 (1)–(10)：kernel/stride/padding、遞迴式與閉式解、區間 `[u0, v0]`、effective stride/padding、中心、dilation；它們如何對應到本 repo 的 `S, a, b` | `analysis.py:_pass_rf`、`report.py` |
| 4 | [多路徑網路與分支對齊](ch04_multipath_alignment_zh.md) | Distill 式 (11)–(12)（stride 相等、中心相等）、`rf = 各路徑取最大`；`SYNC` node、`AlignmentError`、delay line、`MISALIGNED` 標記 | `analysis.py`、`registry/handlers/helpers.py:elementwise_spec` |
| 5 | [分數幀率與最小 hop](ch05_fractional_rates_and_min_hop_zh.md) | Distill 沒講的部分：transposed conv、nearest upsample、crop、RNN；`S` 是 `Fraction`；`min_hop = lcm(分子)` | `analysis.py`、`temporal.py` |
| 6 | [Exact FIFO 語意：lookahead、warm-up、flush、steady state](ch06_exact_fifo_semantics_zh.md) | 以 left padding 當 FIFO 初始內容、吐出幀數 `N(T)`、為何 `flush()` 要逐層注入 right padding、與切塊方式無關、steady state 定理、keeping 與 working buffer | `README.md` "Semantics"、`analysis.py:_pass_counts` |

## Part II — 程式碼導讀（依 pipeline 順序）

| # | 章節 | 你會學到 | 主要來源 |
|---|---|---|---|
| 7 | [Pipeline 與資料結構](ch07_pipeline_and_data_structures_zh.md) | `streamize()` 逐步拆解；`Kind`、`TemporalSpec`、`StateSpec`、`NodeInfo`、`StreamizeResult`；三種例外 | `__init__.py`、`temporal.py`、`errors.py` |
| 8 | [時間軸追蹤](ch08_axis_tracking_zh.md) | 三次 `ShapeProp`（L、2L、B+1）、「唯一隨 L 變的維度」、延後報錯、`length_step` 與 smooth-number 搜尋、各 Kind 的長度檢查、動態長度規則 | `axis.py` |
| 9 | [Op registry：每個 op 的 handler](ch09_registry_op_handlers_zh.md) | `NodeCtx`；elementwise / layout / window / convT / upsample / RNN / getitem 的 handler；禁止表；`register_pointwise` | `registry/` |
| 10 | [分析 pass 1：`S`、`a`、`b` 與最小 hop](ch10_analysis_rf_pass_zh.md) | `analyze()` 的整體流程（RNN 的 `h0`、pass 1、最小 hop、`T_max`、每次呼叫的幀數）；`_pass_rf` 各 `Kind` 規則的總整理（由第 3–5 章推導） | `analysis.py:_pass_rf`、`analyze` |
| 11 | [分析 pass 2：幀數模擬與 state 大小](ch11_analysis_counts_and_states_zh.md) | 每種 `Kind` 的 `N(T)` 模擬；state 角色 `fifo / sync / tail / drop / hold / h / c`；init / steady / max 幀數；`_convt_consts`；`StateSpec` 每個欄位的來源（名稱、shape 符號、bytes） | `analysis.py:_pass_counts` |
| 12 | [Builder I：基礎機制、window 與 sync](ch12_builder_window_and_sync_zh.md) | `_Builder`、`env`、state placeholder、整數節點算術、wrapper module；`emit_window`（forward 與 flush 的差別）、`emit_sync`、`emit_copy`；逐行讀 CRNN 產生的程式碼 | `builder.py` |
| 13 | [Builder II：RNN、transposed conv、upsample、crop](ch13_builder_rnn_convt_upsample_crop_zh.md) | `emit_rnn`（空 chunk 的 gate 技巧）、`emit_convt`（overlap-add 的 tail / drop / hold、flush）、`emit_upsample`、`emit_crop_*` | `builder.py` |
| 14 | [Runner 與 report](ch14_runner_and_report_zh.md) | `StreamRunner.feed/flush/run`、`concat_outputs`、`verify_equivalence`；報表欄位、`to_dict`、`effective_*`、用 `fx.Interpreter` 量 working buffer | `runner.py`、`report.py` |

## Part III — 驗證、案例、實作

| # | 章節 | 你會學到 | 主要來源 |
|---|---|---|---|
| 15 | [Model zoo 與測試套件](ch15_model_zoo_and_tests_zh.md) | `ZooEntry`/`register`；131 個模型的分類；`assert_streams_equal` 的 hop 集合與隨機切塊；閉式解 vs 模擬、autograd 驗 receptive field、convT 全網格、隨機 DAG fuzzer；如何新增模型 | `model_zoo/`、`tests/` |
| 16 | [案例：pre-trained Demucs dns48](ch16_case_study_demucs_dns48_zh.md) | adapter 模式（normalisation 移到外面、valid length、sinc 重取樣改寫成 conv / transposed conv）、`length_step`、latency / buffer / SNR 數字、與官方 streamer 的對照 | `model_zoo/pretrained_demucs.py`、`examples/demucs_dns48.py` |
| 17 | [案例：影像 backbone 對照 `google-research/receptive_field`](ch17_case_study_rf_backbones_zh.md) | TF `SAME` 與 slim `conv2d_same` 的差別、把 `H` 軸當「時間」、8/8 與參考表相符、autograd 驗 row 依賴 | `model_zoo/rf_backbones.py`、`examples/rf_backbones.py` |
| 18 | [限制、roadmap 與擴充方式](ch18_limitations_roadmap_and_extending_zh.md) | 每個被拒絕的 op 為什麼無法串流、roadmap、如何新增 handler 或新的 `Kind` | `README.md`、`model_zoo/unsupported.py` |
| 19 | [Lookahead 與 latency：label 平移與 causal model](ch19_lookahead_vs_latency_label_shift_zh.md) | 報表的 lookahead `b` 是結構性的；label 平移 `d` 得到 latency `b − d`，`d = b` 就是 causal model（等價於 causal padding）、換掉的是什麼、邊界與 `S` 的細節 | `analysis.py:_pass_rf`、`temporal.py:lookahead` |

## 附錄

| | 標題 | 內容 |
|---|---|---|
| A | [公式速查表](appendix_a_formula_cheatsheet_zh.md) | Distill 公式、本 repo 的推廣、`N(T)` 與 state 大小公式，一頁看完 |
| B | [名詞表](appendix_b_glossary_zh.md) | frame、hop、`S`、rate、`a`/`b`、lookahead、warm-up、keeping / working buffer … |

## 建議進度

* **Day 1** — ch01–ch03（跑 `examples/crnn.py`，手算它的表格）。
* **Day 2** — ch04–ch06（對齊、分數幀率、FIFO 語意）。
* **Day 3–4** — ch07–ch11（軸追蹤、registry、analysis）。
* **Day 5** — ch12–ch14（builder、runner、report）。
* **Day 6** — ch15–ch19 與附錄；最後做 ch18 的「擴充 library」練習與 ch19 的 label 平移實驗。
