# 教材大綱與寫作指引

這份檔案不會 render. 寫或改任何一頁之前先讀它.
舊文件 `backup/` 已刪除, 要查用 `git show ae8d58d:docs/backup/...` (有已知錯誤, 不要當成事實引用); 精簡前的 README 與 PLAN 用 `git show cdbd924:README.md`、`git show cdbd924:PLAN.md` 查.

狀態: ✅ 已寫 / ⬜ 未寫

## 寫作規則

1. **先觀念與為什麼, 最後才是程式碼.**
2. **名詞先定義再使用.** 標題、圖、表、程式碼、概覽裡的也算. 第一次出現時寫成 `[名詞]{.term #def-xxx}` 並用一句話說明; 子章節可以再展開.
3. **程式碼只當例證.** 每段約 12 行內, 無關的用 `...`; 只標檔名與符號名, 不寫行號; 靜態區塊, 不在 render 時執行. 頁面上的輸出都要實際跑過.
4. **文風照 <https://bobondemon.github.io/>.** 動機開場、口語但精確、半形標點、中英術語並列、先 toy example 再公式、偶爾反問.
   時間軸上的一格一律寫 frame, 不寫「幀」. 指個數時加「個」(`1 個 frame`、`$T$ 個 frame`、`一個 frame`、`幾個 frame`); 指位置時不加 (`第 5 frame`、`第 $j$ frame`).
   不用「xxx: yyy」讓後半句補充前半句, 改寫成「xxx, 即 yyy」或口語一點的「xxx, 可以看到 yyy」. 標題 (`直覺: ...`)、粗體標籤開頭的條列、定義清單, 以及引出列表或表格的冒號不在此限.
   假設的條件要標出來. 前半句是假設、後半句是結果時, 用「…的話」「如果…」或「…時」標明, 不要只用逗號把兩句並排, 否則前半句讀起來像在陳述事實. 例如「$T_{\max}$ 太短, steady state 那一格還在 warm-up 裡」要寫成「$T_{\max}$ 太短的話, ...」.
5. **圖**: 結構與資料流用 Graphviz (`{dot}`), 流程與時序用 Mermaid (`{mermaid}`). 例子的序列畫完整, 無關的 frame 畫淡, 不要只截切口附近.
6. **先局部, 後全域.** 先懂一個 op 記什麼, 才談 [S,a,b]; 先懂觀念, 才看工具怎麼自動化.
7. sidebar 與 render 清單只列已寫好的頁面; 還沒寫的章節在內文標「撰寫中」, 不放連結.
8. **每頁盡量自足.** 用到前面頁面的例子 (尤其是貫穿的小模型) 時, 在本頁畫出它的 graph, 標上這頁要用的數字 (例如每個 node 的 $S$); 開頭的引子則改用本頁就說得完的小例子. 不要讓讀者回頭翻別頁才看得懂一句話.

### 頁面骨架

- **大章概覽** (約 50 行; 第 1、4 章約 100 行): 承接上一個問題 → 白話情境 → 一張地圖 → 各子章的「問題 / 為什麼在意」.
  原則上不放程式碼, 例外是第 1 章的最短例子與第 4 章走一遍 pipeline 的輸出.
- **子章節** (約 80-140 行): 問題 → 直覺與為什麼 → 定義 → 圖 → 手算 → 程式裡長這樣 → 常見誤解 (至多一個) → 一句話帶走.
- **第 4 章子章節**: 頁首標出在 pipeline 的哪個階段; 「直覺與為什麼」之後多一段「不這樣設計會怎樣」.

## 貫穿全書的小模型

```
r = x + Conv(k=3,s=1,p=1)(x)
y = r + ConvTranspose(k=4,s=2,p=1)( Conv(k=4,s=2,p=1)(r) )
```

- 第 1 章只用第一個 conv (權重全 1, 無 bias): 輸入 1..8 的 offline 是 `3 6 9 12 15 18 21 15`; 4+4 直接跑是 `3 6 9 7 | 11 18 21 15`.
- 完整模型 (T=16): [a,b]=[-4,4], min hop 2; 每次餵 1 frame 吐 `0 0 0 1 0 2 0 2 ...`, 每次餵 4 frame 吐 `1 4 4 4`; 兩者 flush 都再吐 3.
- 兩個合流的中心都對齊, 卻各需要 1、2 frame delay line (T 是奇數時第二個是 3): 對齊不代表不用等.

## 總覽

| 頁 | 問題 | 名詞 | 圖 | 狀態 |
|---|---|---|---|---|
| `index` | 你的模型真的能串流嗎? 這個 repo 解決什麼, 名字 STEP 從哪來, 裡面有什麼? (能不能串流是模型的性質, 看每個 op 要等多少、要記多少有沒有上限; 不讓模型變得能串流, 也不近似) | 模型、op、時間軸、frame、序列、offline、chunk、串流 | dot: 兩種跑法; 影片: 動畫 (release `book-media`, 不進 git; 連結預覽卡片 `card_*.png` 也在那裡); dot: repo 地圖 | ✅ |

## 1 問題 `01_problem/`

| 頁 | 問題 | 名詞 | 圖 | 程式符號 | 要涵蓋 | 狀態 |
|---|---|---|---|---|---|---|
| `index` | 怎麼用? 又為什麼不能自己切開就跑? | batch、channel、conv、bias、kernel、padding、`streamize`、runner、feed、flush | mermaid: 呼叫時序 | 最短例子 | 先會用, 再提三個問題 | ✅ |
| `01_boundary` | 切口旁為什麼算錯? | 切口、state、手寫版 | dot: 切口; dot: 三次呼叫 | `emit_window` | 缺未來只能等, 缺過去只能記 | ✅ |
| `02_contract` | 怎樣才算做對? | 切法、空 chunk、chunk invariance、精確、容許誤差 | dot: 四種切法; dot: 同樣的 frame、同樣的 state | `verify_equivalence` | 只看收到什麼, 不看怎麼收到; chunk invariance 只和串流自己比, 精確還要等於 offline; 捨入 vs 算錯 (換 float64); 近乎 0 的輸出會讓比較失去意義 | ✅ |

## 2 一個 op `02_one_op/`

| 頁 | 問題 | 名詞 | 圖 | 程式符號 | 要涵蓋 | 狀態 |
|---|---|---|---|---|---|---|
| `index` | 一個 op 要記住什麼? | | mermaid | | | ✅ |
| `01_window` | 一個 frame 輸出要看幾個 frame 輸入? | pointwise、window、pool、stride、dilation、視窗寬度、左右 padding | dot: 視窗 | `window_spec`、`_expected_out_len` | 看的是對時間軸做什麼, 不是 op 名稱; 長度分不出 pl / pr | ✅ |
| `02_fifo` | 留哪幾個 frame, 結尾怎麼辦? | FIFO、初始內容、消耗 | dot: 三次呼叫 | `emit_window` | 每層自己的 padding (max pool 是 -inf); k<s 時用 max(k,s); 不是固定留 k-1 frame | ✅ |
| `03_recurrence` | 過去無限長, 怎麼只記一點? | 遞迴、hidden state、RNN、scan、EMA | dot: 攤開的遞迴鏈 | `emit_scan`、`_emit_decay_scan` | 空 chunk 不能推進 state (補的一個 frame 0 也是一個 frame); 過去可壓成摘要, 未來不行 (整段平均、雙向 RNN); `linear_scan` 為何不用 cumsum 湊 | ✅ |
| `04_output` | 輸出變長或變短時記什麼? | upsample、crop、transposed conv、overlap-add、尾巴、暫扣、待丟 | dot: 重疊相加 | `emit_convt`、`_flush_lb` | 吐之前問「值定了嗎、會留下嗎」; drop、hold (尾巴不夠長時才暫扣); bias 在相加之後才加 (一次餵完測不出來); tail crop 不看未來也要等, 但 flush 才算得出的 frame 不必扣 (`conv(x, padding=p)[..., :-p]` 不扣, `_flush_lb`); 例子遠小於 64 frame | ✅ |
| `05_history` | 要回頭看一段歷史怎麼辦? | attention、softmax、mask、視窗 attention、絕對位置編碼、frame counter、RoPE、相對位置 bias、retention、selective scan | dot: 視窗 | `window_attention`、`retention`、`gated_scan` | 權重看 query, 所以壓不成摘要; retention 拿掉 softmax、權重只看距離, 過去就壓成每個 head 一個矩陣 (2-3 的 scan, `MultiScaleRetention`), 分塊訓練的形式是另一個模型; selective scan (Mamba) 的衰減每個 frame 由輸入算, 用 `gated_scan` (輸入和衰減先 stack, 對齊交給合流, offline 用 associative scan 才不溢位), `Mamba` 可直接載入 mamba_ssm 的 checkpoint, 短 conv 只補左邊, 和 mamba_ssm 兩邊補零再切回原長度一樣不必暫扣; 三種位置做法: 絕對與 RoPE 都是 pointwise + 計數器 (RoPE 的 key 存轉好的), 相對 bias 只能在分數裡 (`bias` 參數, 有上限才行); `nn.MultiheadAttention` 匯出後帶狀 mask 一樣改寫, 但和 `is_causal=True` 一起傳時 mask 被丟掉, 是完整 causal; 視窗 attention 就是 2-1 的視窗 + 2-2 的 FIFO; 補零的 key 會搶 softmax 權重 (valid channel); 計數器是 2-3 的 scan, 用 int64; 位置表在最後一列之後報錯, 和 offline 一樣; 長串流時位置超出訓練範圍是模型的問題; causal 能算對但 state 無界, 不偷偷截斷 | ✅ |

## 3 整個網路 `03_network/`

| 頁 | 問題 | 名詞 | 圖 | 程式符號 | 要涵蓋 | 狀態 |
|---|---|---|---|---|---|---|
| `index` | 很多 op 接起來會怎樣? | | mermaid: 本章的小模型 | | 產線比喻; 小模型的三個 op 都在前面見過; 每次 1 frame 與 4 frame 的吐 frame 數、兩個 + 的等待, 各對到一個子章 | ✅ |
| `01_coordinates` | 一個 frame 輸出對到原輸入的哪一段? | graph、node、累積 stride、錨點、[S,a,b]、RF、lookahead | dot: 金字塔 (格寬 = S) | `_pass_rf` | 錨點 (j-1)S+1 (程式從 0 數); 每種 op 一條換算規則; 理論 RF 而非 effective RF; 分數 rate 時是超集合 (y 奇偶 frame 各 8 frame, [a,b] 9 frame); 與 Distill 的對照 (8 個 backbone 測試, effective RF 是 Luo 2016 的另一回事, 程式裡沒有); frame 從 1 數, 程式從 0 數 | ✅ |
| `02_counts` | 收到 T 個 frame 時能吐幾個 frame? | N(T)、出 frame 延遲、ground truth label、causal 模型 | dot: 階梯 (每個 node 的 N(T)); dot: 同一層 conv 對到不同 label | `_pass_counts` | 每站只數上一站給幾個 frame, 每種 op 一條計數規則, 合流取最小; 前三次 0 與 0/2 交替都來自 stride 2 的 conv; lookahead 不是出 frame 延遲, 兩個方向都會錯 (分數 rate 的超集合讓奇數 frame 早 1 frame; crop 與 k<s 讓 b=0 也要等); causal 是每個輸出最遠讀到的 frame 不晚於它的 label, label 平移 d 時化成 b ≤ d (S、a 消掉), 分數 rate 時是充分條件, causal 仍可能要等 (crop); 從 label 算起要等 出 frame 延遲 − d, d=b 等於 padding 全移到左邊 (舊 ch19); 為什麼模擬每個 T: 3-3、3-4 要用 | ✅ |
| `03_branches` | 先到的分支怎麼等? | 分支、合流、delay line、中心對齊 | dot: 第二個 + 的兩條分支; dot: 第二個 + 每次餵 1 frame 的 N(T) 與 delay line 內容 | `_pass_counts` 的 SYNC、`emit_sync` | 開頭用自足的 z = x + conv(k=5, p=2) (收到 5 個 frame 時 x 有 5 個、conv 有 3 個, 中心對齊仍要存 2 個 frame), 不要求讀者回頭看小模型的 graph; 拉鍊比喻; delay line 大小 = 分支 N(T) − 合流 N(T); 三步 (接上、取前 m、留下剩的) 與按位置就對齊的理由; 第一個 + 存 1, 第二個偶數 T 存 2、奇數 T 存 3; 用 b 差估只在奇數 T 對, 所以模擬 N(T); rate 不同時差距無限增長 (offline 自己就因長度報錯); 常見誤解: 對齊與等待是兩件事 (對齊仍要等、x + causal conv 沒對齊也不用等) | ✅ |
| `04_steady` | 每次餵多少, 記憶體多大? | hop、min hop、warm-up、steady state、keeping / working buffer | dot: 週期 (hop 1、2、3 各 8 次呼叫的吐出數與兩個 state) | `analyze` 的 lcm、`_mk_state` | min hop = 每個 node 的 S 分子取 lcm (看每個 node, 不只輸出; hop 3 時 y 平均是整數仍會變); hop 不是倍數時週期性變化, 仍精確; steady state 的證明 (同斜率仿射函數相減是常數, floor 提得出整數係數, max(0,·) 失效即 warm-up 結束); init / steady / max 三個大小 (max 涵蓋任何切法); keeping 36 / 45 bytes; working buffer 用量的, 算 storage (state 是 view, 8 bytes 背後 16 bytes); 常見誤解: min hop 是最小 chunk | ✅ |

## 4 自動化 `04_automation/`

### 概覽: 六階段 pipeline ✅

`index`: 承接 (前三章手算, 工具只拿到 module 與範例輸入) → 請同事手改的五個步驟 → 名詞 pipeline → 六階段表 (白話定義每個階段與產物) → 圖 → 用第 1 章那顆 conv 走一遍 (每個階段實際印出什麼) → 這一章比較長 (13 頁, 分組讀法) → 地圖.
概覽只用白話與程式符號 (`TemporalSpec`、`StateSpec` ...) 描述產物; probe、handler、recipe、builder 等名詞留給各子章定義. 子章節寫好後, 把地圖裡的標題換成連結.

```{mermaid}
flowchart TD
    M["offline 模型<br/>nn.Module 或 export 後的圖"]
    G["整理過的 GraphModule"]
    I["每個 node 一份<br/>NodeInfo + TemporalSpec"]
    A["Analysis + StateSpec"]
    B["forward_gm + flush_gm"]
    R["StreamizeResult"]
    Y["一段一段的輸出"]

    M -->|"① 抓圖與整理<br/>tracing、in-place、等價改寫<br/>(4-1、4-2)"| G
    G -->|"② 看懂每個 op<br/>probe 找時間軸, handler 填 spec<br/>(4-3 到 4-6)"| I
    I -->|"③ 分析<br/>S, a, b、frame 數、state 大小<br/>(4-7、4-8)"| A
    A -->|"④ 建圖<br/>builder 管 state, recipe 管運算<br/>(4-9、4-10)"| B
    B -->|"⑤ 報表<br/>實測 working buffer<br/>(4-11)"| R
    R -.->|"⑥ 串流, 轉換之後才發生<br/>runner 的 feed / flush<br/>(4-11)"| Y
```

| 階段 | 回答的問題 | 產物 | 程式入口 | 子章節 |
|---|---|---|---|---|
| ① 抓圖與整理 | 模型算了什麼? | GraphModule | `symbolic_trace`、`normalize_exported`、`out_of_place` | 4-1、4-2 |
| ② 看懂每個 op | 每個 op 對時間做了什麼? | NodeInfo + TemporalSpec | `classify_graph` | 4-3 到 4-6 |
| ③ 分析 | 要等多久、記多少? | Analysis + StateSpec | `analyze` | 4-7、4-8 |
| ④ 建圖 | 每次呼叫要算什麼? | forward_gm + flush_gm | `build_graphs` | 4-9、4-10 |
| ⑤ 報表 | 實際要多少記憶體? | StreamizeResult | `Report.from_analysis` | 4-11 |
| ⑥ 串流 | 怎麼一段一段跑? | 輸出 | `StreamRunner` | 4-11 |

### 子章節 (sidebar 分 A-E 五組)

**A 看懂模型**

| 頁 | 主題 | 要講清楚的設計理由 | 名詞 | 圖 | 程式符號 | 狀態 |
|---|---|---|---|---|---|---|
| `01_capture` | 把模型變成圖 | 為什麼在圖上轉換, 而不是手改 `forward` | tracing、GraphModule、symbolic trace 與 export | dot: 程式與圖 | `symbolic_trace` | ✅ |
| `02_normalize` | 先把圖整理好 | 圖為什麼會「說謊」(in-place); 為什麼先改寫成已會串流的形式, 而不是多支援一種 op | 正規化、alias、等價改寫 | dot: 寫入前後 | `out_of_place`、`positions_as_frame_index` | ✅ |
| `03_probe` | 時間軸在哪一維 | 為什麼靠試跑而不是看 op 名稱; 為什麼是 2L, 還要 B+1; probe 看不到什麼 | probe、ShapeRuns、time_dim、length_step | dot: 兩次 shape | `_varying_dim` | ✅ |

**B 描述每個 op**

| 頁 | 主題 | 要講清楚的設計理由 | 名詞 | 圖 | 程式符號 | 狀態 |
|---|---|---|---|---|---|---|
| `04_spec` | 用什麼描述一個 op | 上千種寫法為什麼只需要 11 種 Kind (四件事: 座標、計數、state、怎麼接; 為何不多分、不少分); spec 記什麼、刻意不記什麼 (算什麼交給原本的 op, 例外是補的值); 兩個 conv 同一份 spec; 常見誤解: Kind 跟著 node 走, 不跟著 op 名字 | Kind、TemporalSpec | dot: 多對少; 11 種 Kind 對照表 | `Kind`、`TemporalSpec`、`_pass_rf` 的 WINDOW 分支 | ✅ |
| `05_handler` | 規則寫在哪, 誰說了算 | 「對時間做什麼」為什麼和 pipeline 分開 (加 op 不改 pipeline、使用者能加、查不到就報錯); 多條規則時誰贏 (四級 10/20/30/40, 同級後登記的贏, 和登記順序無關); 查 conv、relu、reshape (大名單 vs 內建 `_view`)、logit 查不到; 使用者那一級蓋得過拒絕, flip 登記成 pointwise 會串錯, 要用 `verify_equivalence`; 常見誤解: 自訂 module 沒變成 leaf, 登記的 handler 用不到 | handler、NodeCtx、registry、priority | mermaid: 查表 | `extract`、`_conv_module` | ✅ |
| `06_refuse` | 為什麼寧可拒絕 | 為什麼不猜 (猜錯默默算錯, flip 的例子; 不做近似); 要等到最後、state 無界、還沒做三類, 加上不認識與時間軸追丟; 支援範圍分類表 (同是左邊 padding, reflect 屬還沒做、circular 要等到最後); 拒絕看時間軸不看名字 (einsum 只用在權重是 CONST, 時間只是跟著走的一維是 pointwise; 時間併進 batch 時沿頻率的 conv / pool 是 pointwise; split / chunk / unbind 沿 channel 是 pointwise; 切到另一個張量長度的 slice 差固定 frame 數時是常數 crop, 終點用算的或中間換過取樣率才拒絕); 長度檢查抓到誤登記的 conv; 常見誤解: 通過長度檢查 spec 就對 (flip、pl/pr 寫反) | 長度一致性檢查、UnsupportedOpError、AxisTrackingError | dot: 一個 node 經過的關卡 | `forbidden`、`_check` | ✅ |

**C 算出計畫**

| 頁 | 主題 | 要講清楚的設計理由 | 名詞 | 圖 | 程式符號 | 狀態 |
|---|---|---|---|---|---|---|
| `07_analysis` | 第一趟分析: 座標 | 為什麼正向走一次就夠 (fx 的 node 順序輸入在前, 遞迴在 node 裡面, graph 沒有環); 不這樣設計會怎樣 (用梯度量會跟著權重走, `[0, 1, 0]` 的 conv 量成 RF 1; float 存 $S$ 拿不到分子, 2/3 的分子變 16 位數, 所以用 `Fraction`); 小模型逐 node 走一遍, 走完就有 min hop、RF、lookahead; rate 不合只有這一趟看得出來 (`Conv(k=1,s=2)(x) + Conv(k=5)(x)` 在 8、9 個 frame 長度剛好相同, 通過 probe 與長度檢查); 常見誤解: $a=-\infty$ 就串流不了 (GRU + conv 的 RF 無限, keeping 48 bytes) | analysis、趟 (pass)、NodeInfo、AlignmentError | dot: 逐 node 傳遞; dot: rate 不合 | `analyze`、`_pass_rf`、`_time_inputs` | ✅ |
| `08_state_spec` | 第二趟分析: state 要多大 | 為什麼有了 [S,a,b] 還要模擬 frame 數 (state 大小只看 $T$, 16 個 frame 的 32768 種切法只有 17 個 $T$; 不從 [S,a,b] 推、不真的切開跑、不寫成分段公式); state role 對照表 (fifo / sync / tail / drop / hold / acc / h、c); sync 只在範圍內真的多出 frame 時才開; init、steady、max 各從哪裡來、給誰用 (init 是 spec 決定、`init_state` 用; steady 是 $T_{\max}$ 那格; max 是整個陣列, 涵蓋任何切法; 後兩個只進報表; `F.pad(x, (4, 0))` 的 init 比 max 大, 報表漏算); $T_{\max}$ 怎麼蓋過 warm-up (等待上限 $d$: $N(T) \ge (T - d)/S$, 過了 $T_\text{warm} = \max d$ 每個 $\max(0, \cdot)$ 都不再起作用; $d$ 照 graph 往下傳, 視窗加 $(k' - 1 - p_l) S$、裁切加 $cS$、transposed conv 加裁掉與暫扣的; 小模型 $d$ 等於 $b$, $T_\text{warm} = 4$, $T_{\max}$ 仍是 64; span 看不到 crop 的等待, `x[..., :-100] + F.pad(x[..., :-101], (0, 1))` 的 $d = 101$、$T_{\max} = 103$, 開 1 個 frame 的 delay line); 常見誤解: 只模擬 64 個 frame 就只能串流 64 個 frame | frame 數模擬、模擬範圍、等待上限、StateSpec、state role | dot: 小模型的 state; dot: 三個大小 | `_pass_rf` 的 `delay`、`analyze` 的 $T_{\max}$、`_pass_counts`、`_mk_state` | ✅ |

**D 造出串流模型**

| 頁 | 主題 | 要講清楚的設計理由 | 名詞 | 圖 | 程式符號 | 狀態 |
|---|---|---|---|---|---|---|
| `09_builder` | 一個 node 變成一小段圖 | 照原本的 graph 抄一份, 不碰時間的照抄、有 state 的展開成「接上、算、切成輸出與新 state」; 為什麼 state 走函式的輸入輸出 (存在模型裡就只能跑一條序列、要另寫清空、原地寫入讓 graph 說謊、不好交給後端); 為什麼同一份分析要建兩張圖 (graph 沒有 if; 平常那張不背最後一次的運算; flush 吃 forward 傳回的 state, 規格與權重都共用); 手算 $k=4, s=2, p=1$ 的 conv 餵 `1 2 3 4` 再 flush, flush 只多補右 padding 與 `min`; 長度在呼叫時量, 不寫死; 小模型 7 個 node 變 83 個; 常見誤解: 轉好的 graph 會記得上一次 (兩個 runner 交錯餵都對, `load_state_dict` 跟著換) | builder、forward graph、flush graph | dot: 一變多 | `build_graphs`、`_Builder.build`、`emit_output`、`StreamRunner.feed` | ✅ |
| `10_recipe` | 每個 op 怎麼在接好的 buffer 上算 | builder 管時間 (接上、補齊、切開、flush), recipe 拿補好的 buffer 把 op 算一次、傳回完整輸出; 為什麼看不到 state (時間的規則只寫一次, conv、pool、pad、unfold 共用 `emit_window`; 新 op 只寫算的幾行; 同一個 recipe 建兩張圖, 不必知道是哪張); 為什麼要包一層 (改原本的 module 讓 offline 從 `6 9` 變 `10`; 複製一份則 `load_state_dict` 換成全 2 後串流還是 `6 9`; 包一層兩邊都 `12 18`); handler 在 `recipe_args` 留字條, 用 Kind + type 查; `zero_time` 只改時間那一維; transposed conv 的 bias 交回 builder; 只有 WINDOW、CONVT、UPSAMPLE 用 recipe; 常見誤解: 兩張 graph 各有一份權重 (`c2__stream` 與 `c2__stream_1` 包同一個 `c2`, 名字加編號因為 `root` 共用, 所以 `EmitCtx` 只給 `new_module`) | recipe、EmitCtx、wrapper | dot: 分工 | `emit_window`、`conv_module`、`StreamConv` | ✅ |
| `11_runtime` | 轉好之後 | 結果借用原模型的權重, state 由 runner 保管; 例外是 trace 時就算成值的凍結副本, 跟不上但抓得到 (每條序列開始時比對, 不在每次 feed 檢查, 序列中途改的要等 flush 重設才報); 手算 `conv(x) * 10 ** (gain_db / 20)`: 換 conv 權重跟著、換 `gain_db` 在建 runner 時報 `StaleResultError`、建好之後才換則 flush 完才報; 整個換掉 tensor 物件不在保證範圍 (`F.conv1d(x, self.w)` 不跟也不報); 報表第一、二行是算的, working buffer 是暖機 (餵到 $T_\text{warm}$, 超過 64 次呼叫就直接配 steady 大小的 state) 後量一次呼叫, 對傳入的 hop 說 (hop 2 / 4 / 8: keeping 都是 36, working 116 / 180 / 308); 只量 PyTorch eager; 常見誤解: 序列中途換權重之後就是新模型的輸出 (兩層 conv, `9 18 78 126 ...`) | StreamizeResult、StaleResultError、Report | mermaid: 生命週期 | `StreamizeResult`、`check_baked`、`StreamRunner.reset` / `flush`、`measure_working_buffer` | ✅ |

**E 擴充與驗證**

| 頁 | 主題 | 要講清楚的設計理由 | 名詞 | 圖 | 程式符號 | 狀態 |
|---|---|---|---|---|---|---|
| `12_extend` | 教它一個新的 op | 用迴圈寫的移動平均 `MovingAvg` (tracing 走不過去) 串起三件事: leaf (自己的 `fx.Tracer`, 少了 4-1 的兩樣記錄)、handler (`window_spec`, $k-1$ 個 0 來自迴圈的 `max(0, ·)` 除以 $k$)、recipe (buffer 上 `avg_pool1d`, 不補 padding); 先別急著註冊 (`cumsum` 寫法拆得開, 直接就能轉); 兩樣分開登記, 因為在不同階段用到; 使用者說了算, 所以要 `verify_equivalence`; 手算 $k=3$ 餵 `1..8` (FIFO `0 0`, 吐 `1/3 1 2 3`、`4 5 6 7`, flush 不吐); `scoped` 離開後建好的結果照樣能跑; 常見誤解: recipe 直接呼叫原本的 module (又處理一次開頭, `0 0 1/3 1 | 1 7/3 4 5`, 錯 2 個 frame) | 註冊、scoped、leaf module | dot: 三件事 | `fx.Tracer.is_leaf_module`、`handler_for`、`window_spec`、`recipe_for`、`verify_equivalence` | ✅ |
| `13_trust` | 怎麼相信它是對的 | offline 是 oracle, 不必手算答案, 但只回答問到的例子; 三種看不出的錯: 例子遮住錯 (`F.pad` handler 左右對調, 對稱 padding 與 `Conv(k=3,p=1)` 都過, `(2, 0)` 才報 8.0), 錯不在這次輸出上 (報表、跑完留下的 state; 梯度量 RF、數 bytes、同一個 runner 跑兩次), 兩邊一起錯 (probe 不還原時 PT2E observer 記到 3.48 而非 0.39, 和自己的 offline 比誤差 0, 和沒轉換的複本比差 0.022; 答案要用沒經過工具的複本、外部的 RF 表、手算); 不這樣設計: 手算每個模型、只用手寫模型、float32 寬鬆誤差 (float64 約 $10^{-15}$, `min_scale`); 常見誤解: property test 跑上千例都沒錯就證明對 (產生器範圍外的 $T_{\max}$ 漏洞, `offline (1, 1, 300) vs stream (1, 1, 299)`) | oracle、differential test、property test、metamorphic test | mermaid: 防線 | `assert_streams_equal`、`test_generated_model_streams_exactly`、`test_analysis_empirical`、`test_receptive_field_reference` | ✅ |

## 5 上線 `05_deploy/`

| 頁 | 問題 | 名詞 | 圖 | 程式符號 | 要涵蓋 | 狀態 |
|---|---|---|---|---|---|---|
| `index` | 離裝置還差什麼? | 量化、後端 | mermaid: 官方模型到裝置 | | 三件事 (官方程式不是為串流寫的、不是 float32、不是 PyTorch), 各配一個 examples 的實測數字 (Demucs 手寫串流版 SNR 7.7 dB; 量化 GTCRN 824 段 335 段逐 bit 相同; XNNPACK eager warm-up 20 段 3 段相同, 全在後端 20 段) | ✅ |
| `01_adapt` | 真實模型要先改什麼? | adapter、膠水、合法長度、動態時間軸 (export 見 4-1) | dot: 核心與膠水 | `DemucsStreamable.forward`、`export_for_streaming` | 官方 Demucs 的三個錯誤 (`max(length, 1)`、`*other, time = x.shape`、`std`); 每一步問「什麼時候算得出來」分四種; 合法長度的手算 (conv k=2 s=2 + convT, `1..5`, 結尾 feed 一個 0); GTCRN 的四個等價改寫與沿頻率的雙向 GRU; export 寫死 `reshape(h, [2, -1, 16])`, 錯在下游 GRU 才報; 常見誤解: 膠水搬到外面就解決了 (824 段 VoiceBank-DEMAND 比官方手寫串流版: Demucs 工具轉的 128.5 dB 用的是整段標準差, 官方版 20.2 dB, 拿掉正規化仍 47.4 dB; GTCRN 兩者都約 137 dB; 沒有一段逐 bit 相同, float64 下 4.4e-14) | ✅ |
| `02_quantize` | 量化後還會一樣嗎? | PT2E、量化參數 (scale、zero point)、q/dq、校準、observer、整數 state | dot: 存 int8 (conv 的 FIFO 存 int8, max pool 的 −∞ 留 float) | `pt2e_crnn.py` 的 `main`、`_assign_int_states` | 開頭用量化 GTCRN 的表 (float PESQ 2.872, int8 offline 與串流 1.479, 335/824 逐 bit 相同, SNR 中位 52.5 最差 14.9); 量化是換了一個模型, 基準換成量化後的 offline, 誤差分量化與串流兩段; 常數量化參數是 pointwise, 動態量化像整段標準差被拒; 校準可串流, min/max 與切法無關, 移動平均與 histogram 被拒; 手算 conv(k=3, 權重 0.5 1 0.5) + max pool, 輸入 scale 0.01 zp 0, 權重 64/127, FIFO 存 `-52 100`, keeping 20 vs 32 bytes; 不逐 bit 相同是 q/dq 間的 float 捨入 (64 channel conv 1,024,000 個輸出 4 個差一格, −15.5000029 vs −15.4999952; `gtcrn_pt2e_rounding.py`); GTCRN 直接驗證 (167 個 quantize node 捨入前的值, 一次一段: 824 段 503 段相同, 321 段的 324 個源頭共 361 個值都差一格、離兩格中間 ≤ 0.00026 格); 校準參數可能差最後一個 bit; GTCRN 48 個 state 28 個 int8; 常見誤解: state 存 int8 就是又量化一次 | ✅ |
| `03_backend` | 怎麼交給後端? | steady graph、warm-up graph、lowering、sub-pixel 改寫 | mermaid: 量化後的 graph 到後端 | `export_steady`、`SteadyRunner`、`gtcrn_xnnpack.py` 的 `lower` 與 `main` | 開頭用 GTCRN int8 XNNPACK (20 段前 32 個 frame, 第一次呼叫在 PyTorch 3 段相同, 全在後端 20 段); steady state 之後凍一張, warm-up 每次各凍一張; 後端整數運算捨入不同, 基準換成後端上的 offline; 手算 conv k=5 p=2 hop 2 (state 2→4, 呼叫 1 吐 0 個 frame, forward_gm 16 個 node → steady 7 個 node, no-op pad/narrow 擋住 dq-conv-q); TCN 201→93 個 node, 10 個 state 剩 4 個; TCN XNNPACK: q/dq vs 後端 offline 5.1% 差一格, eager warm-up 200 個 frame 5 個不同 (都在第 35 frame 前), static 全同; GRU 一直帶著; flush 留在 PyTorch; sub-pixel 手算 k=4 s=2 權重 1 2 3 4 輸入 1 2 3 → 1 2 5 8 9 14 9 12, 尾巴 8 bytes vs FIFO 4 bytes; encoder-decoder 2/4 → 4/4, convert 之後改寫才和原模型逐 bit 相同; hop 須是 min hop 的倍數; 常見誤解: 後端上的串流和 PyTorch 的量化 offline 比就好 | ✅ |

## 附錄 `appendix.qmd`

名詞索引 (連回各自的定義) 與公式表, 不引入新名詞. 名詞照章節與出現順序排, 每章一張表 (名詞連回定義、一句話、出處); 公式表同樣照章節, 第 3 章另附 $N(T)$ 的每種 op 規則. ✅

## 不能沿用的舊說法

| 舊說法 | 實際 |
|---|---|
| lookahead = 出 frame 延遲 | `x[..., :-5]` 的 b=0, 卻晚 5 frame; `Conv(k=1,s=4)` 的 b=0, 也要等到第 4 frame |
| RF = buffer 大小 | buffer 是各 node 局部決定: 兩層 k=3 的 RF 是 5 frame, state 是各 2 frame |
| global norm 和 RNN 一樣只讓 a=-inf | 它要看整段序列, b=+inf, 不能串流 |
| probe 會抓到寫錯的 padding | 只驗長度: pl / pr 寫反照樣通過, 串流是錯的 |
| 自訂 module 註冊 handler 就能用 | 不設成 leaf 時 fx 會 trace 進去, handler 沒被呼叫 |
| 量化串流與 offline 一定逐 bit 相同 | 有條件, 見 5-3 |
| min hop 是最小 chunk | 任意 chunk 都行; min hop 只讓 shape 固定 |
| flush 等於在網路輸入補零 | 每層各補自己的右 padding |

## 英文版 `_en/`

`_en/` 是獨立的 Quarto 專案 (`_en/_quarto.yml`), 和中文版逐頁對應, 網站上放在 `en/` 底下. 資料夾名稱開頭的底線不能拿掉, Quarto 會略過底線開頭的資料夾; 沒有底線的話, `quarto preview docs` 點英文版時會用中文版的設定 render 英文頁, 側欄和網站標題變成中文. 中文版是原稿, 改了中文頁就同步改英文的同一頁.

- 檔名、行數、`#def-` anchor、圖的 label 和中文版相同, 交叉連結因此兩邊都通. 側欄標題寫在 `_en/_quarto.yml`, 要和頁面的 title 一致.
- 程式碼註解、圖裡的文字、圖說都翻; 程式識別字、錯誤訊息、程式的輸出不翻.
- 文風: 平實、精確的技術英文, 保留原文口語的語氣 (反問、「先別急著回答」這類). 不增刪內容, 不「改進」原文的主張.
- 改完跑 `python3 docs/check_cjk.py`, 不能印出任何一行 (只允許切換語言的「中文」).
- 建置: `quarto render docs` 之後 `quarto render docs/_en`, 再把 `docs/_en/_site` 搬到 `docs/_site/en`. `lang-switch.html` 靠 `site_libs/` 的位置找網站根目錄, 把每一頁對到另一個語言的同一頁.

名詞對照 (固定用法):

| 中文 | English |
|---|---|
| 切口 | cut |
| 切法 | chunking |
| 空 chunk | empty chunk |
| 精確 | exact |
| 容許誤差 | tolerance |
| 手寫版 / 寫錯版 | hand-written version / buggy version |
| 吐 (frame) | return |
| 視窗 / 視窗寬度 | window / window width |
| 左右 padding | left and right padding |
| 初始內容 / 消耗 | initial content / consume |
| 遞迴 | recurrence |
| 尾巴 / 暫扣 / 待丟 | tail / hold / drop |
| 重疊相加 | overlap-add |
| 視窗 attention | window attention |
| 絕對位置編碼 / 相對位置 bias | absolute position encoding / relative position bias |
| 衰減率 / 遞迴形式 / 分塊形式 | decay / recurrent form / chunkwise form |
| 累積 stride | cumulative stride |
| 錨點 | anchor |
| 出 frame 延遲 | emission delay |
| 分支 / 合流 | branch / merge |
| 中心對齊 | centre-aligned |
| 原地寫入 | in-place write |
| 正規化 / 等價改寫 | normalization / equivalent rewrite |
| 替身 | stand-in |
| 趟 | pass |
| frame 數模擬 / 模擬範圍 / 等待上限 | frame-count simulation / simulation range / wait bound |
| 長度一致性檢查 | length consistency check |
| 註冊 | register |
| 凍結的副本 | frozen copy |
| 膠水 / 核心 | glue / core |
| 合法長度 | valid length |
| 動態時間軸 | dynamic time axis |
| 量化參數 / 校準 | quantization parameters / calibration |
| 整數 state | integer state |
| 逐 bit 相同 | bit-identical |
| 一格 (量化) | one step |
| sub-pixel 改寫 | sub-pixel rewrite |
| 常見誤解 / 一句話帶走 | Common misconception / Takeaway |
| 直覺 / 定義 / 手算 | Intuition / Definitions / By hand |
| 不這樣設計會怎樣 | What if it were designed otherwise |
| 在 streamization 裡長這樣 | What it looks like in streamization |
