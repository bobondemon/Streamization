# 附錄 A — 公式速查表

[← 回大綱](table_of_content_zh.md) · English: [appendix_a_formula_cheatsheet.md](appendix_a_formula_cheatsheet.md) · 下一頁：[附錄 B — 名詞表](appendix_b_glossary_zh.md)

全書公式一頁看完，記號與各章相同。程式碼裡的名字在公式裡寫成：`k_eff` → $k_{\mathrm{eff}}$、`k_fwd` → $k_{\mathrm{fwd}}$、`pl` / `pr` → $\mathrm{pl}$ / $\mathrm{pr}$、`op` → $\mathrm{op}$、`tau` → $\tau$、`N_in` → $N_{\mathrm{in}}$、`T_max` → $T_{\max}$、`min_hop` → $H$。每一列都連到推導它的章節，並標出實作它的程式碼行號（`檔名:行號`，已對照目前的原始碼核對）。「Distill」指 Araujo et al. 2019, [*Computing Receptive Fields of Convolutional Neural Networks*](https://distill.pub/2019/computing-receptive-fields/)。附錄沒有練習——它是查表用的。

## A.1 Distill：單一路徑的算術與分支對齊

一條鏈的第 $l = 1, \dots, L$ 層有 kernel $k_l$、stride $s_l$、left padding（左填補）$p_l$、right padding（右填補）$q_l$；$f_0$ 是網路輸入，$f_L$ 是輸出；$r_l$ 是以 $f_l$ 為單位量的 receptive field（感受野）大小，$[u_l, v_l]$ 是一個輸出元素所依賴的 $f_l$ 區間。Distill 從 $r_L = 1$、$u_L = v_L = j$、$S_L = 1$、$P_L = 0$ 出發 **反向** 走（$l \to l - 1$）。

| 式 | 公式 | 意義 | 章節 |
|---|---|---|---|
| (1) | $r_{l-1} = s_l \cdot r_l + (k_l - s_l)$ | 大小的遞迴式，往回一層 | [ch03 §1.2](ch03_receptive_field_single_path_zh.md) |
| (2) | $r_0 = \sum_{l=1}^{L} (k_l - 1) \prod_{i=1}^{l-1} s_i + 1$ | 大小的封閉式；padding 不出現 | [ch03 §1.2](ch03_receptive_field_single_path_zh.md) |
| (3) | $u_{l-1} = -p_l + u_l \cdot s_l$ | 區間左端，往回一層 | [ch03 §1.3](ch03_receptive_field_single_path_zh.md) |
| (4) | $v_{l-1} = -p_l + v_l \cdot s_l + k_l - 1$ | 區間右端，往回一層 | [ch03 §1.3](ch03_receptive_field_single_path_zh.md) |
| (5) | $u_0 = u_L \prod_{i=1}^{L} s_i - \sum_{l=1}^{L} p_l \prod_{i=1}^{l-1} s_i$ | 左端的封閉式 | [ch03 §1.3](ch03_receptive_field_single_path_zh.md) |
| (6) | $v_0 = v_L \prod_{i=1}^{L} s_i - \sum_{l=1}^{L} (1 + p_l - k_l) \prod_{i=1}^{l-1} s_i$ | 右端的封閉式 | [ch03 §1.3](ch03_receptive_field_single_path_zh.md) |
| — | $r_0 = v_0 - u_0 + 1$ | 由 (5)–(6) 還原 (2)；負索引代表「落在 padding 裡」 | [ch03 §1.3](ch03_receptive_field_single_path_zh.md) |
| — | $S_l = \prod_{i=l+1}^{L} s_i$ | 第 $l$ 層的 effective stride（有效步幅） | [ch03 §1.4](ch03_receptive_field_single_path_zh.md) |
| — | $P_l = \sum_{m=l+1}^{L} p_m \prod_{i=l+1}^{m-1} s_i$ | 第 $l$ 層的 effective padding（有效填補） | [ch03 §1.4](ch03_receptive_field_single_path_zh.md) |
| (7) | $u_0 = -P_0 + u_L \cdot S_0$ | (5) 套用在單一輸出元素 | [ch03 §1.4](ch03_receptive_field_single_path_zh.md) |
| (8) | $S_{l-1} = s_l \cdot S_l$ | effective stride 的遞迴式 | [ch03 §1.4](ch03_receptive_field_single_path_zh.md) |
| (9) | $P_{l-1} = s_l \cdot P_l + p_l$ | effective padding 的遞迴式 | [ch03 §1.4](ch03_receptive_field_single_path_zh.md) |
| (10) | $c_0 = u_L \cdot S_0 - P_0 + (r_0 - 1)/2$ | 輸出元素 $u_L$ 的 receptive field 中心；相鄰輸出的中心相距 $S_0$ | [ch03 §1.4](ch03_receptive_field_single_path_zh.md) |
| (11) | $S^{(i)} = S^{(j)}$ | 對齊條件：任兩條路徑 $i, j$ 的 effective stride 相等 | [ch04 §1.1](ch04_multipath_alignment_zh.md) |
| (12) | $-P^{(i)} + (r^{(i)} - 1)/2 = -P^{(j)} + (r^{(j)} - 1)/2$ | 對齊條件：receptive field 中心相等（(10) 去掉共同的 $u_L \cdot S_0$） | [ch04 §1.1](ch04_multipath_alignment_zh.md) |
| — | $\mathrm{rf} = \max_i r^{(i)}$ — 只在 (11)、(12) 都成立時 | 合流 node 的 receptive field（巢狀區間的聯集） | [ch04 §1.1](ch04_multipath_alignment_zh.md) |
| dilation | 所有公式把 $k$ 換成 $\alpha (k - 1) + 1$ | dilation（擴張）$\alpha$ 的 kernel 等同於一個較大的稠密 kernel | [ch03 §1.2](ch03_receptive_field_single_path_zh.md) |

## A.2 本 repo 的詞彙：`S`、`a`、`b`

本 repo 從輸入（$S = 1,\ a = b = 0$）依拓撲順序 **正向** 走，並全程用 `Fraction`。

| 量 | 公式 | Distill 對應 | 程式碼 | 章節 |
|---|---|---|---|---|
| 不變式 | 輸出幀 $j$ 讀取網路輸入幀 $[\, j \cdot S + a,\ j \cdot S + b \,]$ | $u_L = v_L = j$ 時的 $[u_0, v_0]$（式 5–6） | `streamization/temporal.py:131-133` | [ch03 §1.6](ch03_receptive_field_single_path_zh.md) |
| anchor（錨點） | $j \cdot S$ | $u_L \cdot S_0$ | — | [ch03 §1.6](ch03_receptive_field_single_path_zh.md) |
| $S$ | cumulative stride（累積步幅）= 每個輸出幀對應的網路輸入幀數，是 `Fraction`；輸入處 $S = 1$ | effective stride $S_0$（式 7–8） | `temporal.py:131`、`report.py:125-128` `effective_stride` | [ch03 §1.6](ch03_receptive_field_single_path_zh.md)、[ch05 §1.1](ch05_fractional_rates_and_min_hop_zh.md) |
| effective padding | $-a$（$a = -\infty$ 時為 `None`） | $P_0$（式 7、9） | `report.py:130-136` `effective_padding` | [ch03 §1.6](ch03_receptive_field_single_path_zh.md)、[ch17 §1.2](ch17_case_study_rf_backbones_zh.md) |
| $\mathrm{rf}$ | $b - a + 1$；$a = -\infty$ 時為 $\infty$ | $r_0$（式 2） | `temporal.py:151-157` `NodeInfo.rf` | [ch03 §1.6](ch03_receptive_field_single_path_zh.md) |
| lookahead（前瞻） | $\max(b, 0)$ | Distill 沒有 | `temporal.py:159-161` `NodeInfo.lookahead` | [ch03 §1.6](ch03_receptive_field_single_path_zh.md)、[ch06 §1.3](ch06_exact_fifo_semantics_zh.md) |
| rate（幀率） | $1/S$ = 每個網路輸入幀吐出的幀數 | — | `temporal.py:147-149` `NodeInfo.rate` | [ch05 §1.1](ch05_fractional_rates_and_min_hop_zh.md) |
| centre（中心） | $(a + b)/2$（$= -P + (r - 1)/2$）；$a = -\infty$ 時無定義 | $j = 0$ 時的 $c_0$（式 10） | `analysis.py:66` `sync_details` | [ch04 §1.2](ch04_multipath_alignment_zh.md) |
| $k_{\mathrm{eff}}$ | $d (k - 1) + 1$（dilation $d$） | 擴張後的 kernel | `temporal.py:36`、`registry/handlers/window.py:15-16` `window_spec` | [ch03 §1.2](ch03_receptive_field_single_path_zh.md) |
| $k_{\mathrm{fwd}}$ | $\max(k_{\mathrm{eff}}, s)$ — forward 呼叫中用來 *計數* 的 kernel | — | `temporal.py:51-54` `TemporalSpec.k_fwd` | [ch06 §1.2](ch06_exact_fifo_semantics_zh.md)、[ch11 §1.3](ch11_analysis_counts_and_states_zh.md) |
| 輸出摘要 | `S_out`、`receptive_field`、`lookahead` 讀 `output_infos[0]` | — | `analysis.py:44-54` | [ch10 §2.3](ch10_analysis_rf_pass_zh.md) |
| 界限品質 | 整數 stride 路徑上是緊的；跨過 `CONVT` / `UPSAMPLE` 只保證真正的依賴 $\subseteq [\, \lceil j \cdot S + a \rceil,\ \lfloor j \cdot S + b \rfloor \,]$（superset） | — | `README.md:323`、`tests/test_analysis.py:173-181` | [ch05 §1.7](ch05_fractional_rates_and_min_hop_zh.md) |

## A.3 各 `Kind` 的正向 receptive-field 規則（`_pass_rf`，`streamization/analysis.py:109-154`）

$(S, a, b)$ 是該 node 第一個帶時間軸輸入的三元組；所有規則在 $a = -\infty$ 時都保持 $a' = -\infty$。推導模式：若輸出 $j$ 讀輸入幀 $[\mathrm{lo}(j), \mathrm{hi}(j)]$，則它讀網路輸入幀 $[\, \mathrm{lo}(j) \cdot S + a,\ \mathrm{hi}(j) \cdot S + b \,]$。

| `Kind`（參數） | $\mathrm{lo}(j), \mathrm{hi}(j)$ | $S'$ | $a'$ | $b'$ | 程式碼 | 章節 |
|---|---|---|---|---|---|---|
| placeholder（網路輸入） | — | $1$ | $0$ | $0$ | `analysis.py:114-116` | [ch03 §2](ch03_receptive_field_single_path_zh.md) |
| `POINTWISE`、`LAYOUT` | $j,\ j$ | $S$ | $a$ | $b$ | `analysis.py:131-132` | [ch03 §2](ch03_receptive_field_single_path_zh.md) |
| `WINDOW`（$k_{\mathrm{eff}}, s, \mathrm{pl}$） | $j s - \mathrm{pl}$、$j s - \mathrm{pl} + k_{\mathrm{eff}} - 1$ | $S \cdot s$ | $a - \mathrm{pl} \cdot S$ | $b + (k_{\mathrm{eff}} - 1 - \mathrm{pl}) \cdot S$ | `analysis.py:133-136` | [ch03 §1.6](ch03_receptive_field_single_path_zh.md) |
| `CONVT`（$k_{\mathrm{eff}}, s, p$） | $(j + p - k_{\mathrm{eff}} + 1)/s$、$(j + p)/s$ | $S/s$ | $a + \frac{p - k_{\mathrm{eff}} + 1}{s} \cdot S$ | $b + \frac{p}{s} \cdot S$ | `analysis.py:137-140` | [ch05 §1.2](ch05_fractional_rates_and_min_hop_zh.md) |
| `UPSAMPLE`（$f$） | $(j - f + 1)/f$、$j/f$ | $S/f$ | $a - \frac{f - 1}{f} \cdot S$ | $b$ | `analysis.py:141-144` | [ch05 §1.3](ch05_fractional_rates_and_min_hop_zh.md) |
| `CROP_HEAD`（$c$） | $j + c$、$j + c$ | $S$ | $a + c \cdot S$ | $b + c \cdot S$ | `analysis.py:145-148` | [ch05 §1.4](ch05_fractional_rates_and_min_hop_zh.md) |
| `CROP_TAIL`（$c$） | $j,\ j$ | $S$ | $a$ | $b$ | `analysis.py:149-150` | [ch05 §1.4](ch05_fractional_rates_and_min_hop_zh.md) |
| `RNN`（單向） | $-\infty,\ j$ | $S$ | $-\infty$ | $b$ | `analysis.py:151-152` | [ch05 §1.5](ch05_fractional_rates_and_min_hop_zh.md) |
| `SYNC`（輸入 $i$） | 所有輸入 | $S$ — 所有 $S_i$ 必須相等，否則 `AlignmentError` | $\min_i a_i$ | $\max_i b_i$ | `analysis.py:124-130` | [ch04 §1.2](ch04_multipath_alignment_zh.md) |
| `CONST`、`output` | 略過（`S = None`） | | | | `analysis.py:112-113` | [ch10 §2.2](ch10_analysis_rf_pass_zh.md) |

每過一層 window 的結果：$\mathrm{rf}' = \mathrm{rf} + (k_{\mathrm{eff}} - 1) \cdot S$（式 2 一次加一項）、$-a' = -a + \mathrm{pl} \cdot S$（式 9 正向讀）。

## A.4 Offline 輸出長度規則（`_expected_out_len`，`streamization/axis.py:211-223`）

階段 1 用它在兩個序列長度下，核對每個 handler 的 `TemporalSpec` 與追蹤到的 shape 是否一致。

| `Kind` | 輸入 $L$ 幀時的 $L_{\mathrm{out}}$ | 程式碼 | 章節 |
|---|---|---|---|
| `POINTWISE`、`LAYOUT`、`RNN`、`SYNC` | $L$ | `axis.py:213-214` | [ch08 §1.3](ch08_axis_tracking_zh.md) |
| `WINDOW` | $\lfloor (L + \mathrm{pl} + \mathrm{pr} - k_{\mathrm{eff}})/s \rfloor + 1$ | `axis.py:215-216` | [ch08 §1.3](ch08_axis_tracking_zh.md) |
| `CONVT` | $(L - 1) \cdot s - 2p + k_{\mathrm{eff}} + \mathrm{op}$ | `axis.py:217-218` | [ch05 §1.2](ch05_fractional_rates_and_min_hop_zh.md) |
| `UPSAMPLE` | $L \cdot f$ | `axis.py:219-220` | [ch05 §1.3](ch05_fractional_rates_and_min_hop_zh.md) |
| `CROP_HEAD`、`CROP_TAIL` | $L - c$ | `axis.py:221-222` | [ch05 §1.4](ch05_fractional_rates_and_min_hop_zh.md) |

## A.5 吐出幀數 `N(T)` 與 state 大小（`_pass_counts`，`streamization/analysis.py:190-272`）

$T$ = 目前已餵入的網路輸入幀數（向量 $0, \dots, T_{\max}$），$N_{\mathrm{in}}$ = 該 node 第一個帶時間軸輸入的幀數向量。每個 state 由 `_mk_state`（`analysis.py:182-187`）打包：`init_frames` 由規則給定，`steady_frames = frames[T_steady]`、`max_frames = frames.max()`；名稱為 `s{idx}_{node}_{role}`（`:204`），sync state 再加 `_{branch}`。

| `Kind` | $N(T)$ | state（role） | 幀數向量 | `init` | 程式碼 | 章節 |
|---|---|---|---|---|---|---|
| placeholder | $T$ | — | — | — | `analysis.py:199-201` | [ch06 §1.2](ch06_exact_fifo_semantics_zh.md) |
| `POINTWISE`、`LAYOUT` | $N_{\mathrm{in}}$ | — | — | — | `analysis.py:210-211` | [ch06 §1.2](ch06_exact_fifo_semantics_zh.md) |
| `WINDOW` | $\max\big(0,\ \lfloor (\mathrm{pl} + N_{\mathrm{in}} - k_{\mathrm{fwd}})/s \rfloor + 1\big)$ | `fifo` | $\mathrm{pl} + N_{\mathrm{in}} - s \cdot N$ | $\mathrm{pl}$ 幀的 `pad_value`（$0$；max-pool 為 $-\infty$） | `analysis.py:218-223` | [ch06 §1.2](ch06_exact_fifo_semantics_zh.md)、[ch11 §1.3](ch11_analysis_counts_and_states_zh.md) |
| `SYNC` | $\min_i N_i$ | `sync_<branch>` — 只在 `surplus.max() > 0` 時建立（並設 `needs_sync`） | $\mathrm{sync}_i = N_i - N$ | $0$ | `analysis.py:208-217` | [ch04 §1.3](ch04_multipath_alignment_zh.md)、[ch11 §1.3](ch11_analysis_counts_and_states_zh.md) |
| `CONVT` | $N_1 = s \cdot N_{\mathrm{in}}$；$N_2 = \max(0, N_1 - p)$；$N = \max(0, N_2 - h)$ | `tail`（一定有）/ `drop`（$p > 0$ 時；`int8`，shape `('T',)`）/ `hold`（$h > 0$ 時） | $\tau$（固定）/ $\max(0, p - N_1)$ / $\min(N_2, h)$ | $\tau$ / $p$ / $0$ | `analysis.py:224-240` | [ch11 §1.4](ch11_analysis_counts_and_states_zh.md)、[ch13 §1.3](ch13_builder_rnn_convt_upsample_crop_zh.md) |
| `UPSAMPLE` | $f \cdot N_{\mathrm{in}}$ | — | — | — | `analysis.py:248-249` | [ch11 §1.3](ch11_analysis_counts_and_states_zh.md) |
| `CROP_HEAD` | $\max(0, N_{\mathrm{in}} - c)$ | `drop`（`int8`，`('T',)`） | $\max(0, c - N_{\mathrm{in}})$ | $c$ | `analysis.py:243-246` | [ch05 §1.4](ch05_fractional_rates_and_min_hop_zh.md)、[ch13 §1.5](ch13_builder_rnn_convt_upsample_crop_zh.md) |
| `CROP_TAIL` | $\max(0, N_{\mathrm{in}} - c)$ | `hold` | $\min(N_{\mathrm{in}}, c)$ | $0$ | `analysis.py:247-250` | [ch05 §1.4](ch05_fractional_rates_and_min_hop_zh.md)、[ch13 §1.5](ch13_builder_rnn_convt_upsample_crop_zh.md) |
| `RNN` | $N_{\mathrm{in}}$ | `h`（LSTM 再加 `c`）：固定 shape，`time_dim=None` | — | 全零，或以常數 `h0` 當 `init_tensor` | `analysis.py:251-275`、`:281-288` `_rnn_h0` | [ch11 §1.3](ch11_analysis_counts_and_states_zh.md)、[ch13 §1.2](ch13_builder_rnn_convt_upsample_crop_zh.md) |

Transposed conv 的三個常數（`_convt_consts`，`analysis.py:102-106`；[ch05 §1.2](ch05_fractional_rates_and_min_hop_zh.md)、[ch11 §1.4](ch11_analysis_counts_and_states_zh.md)）：

| 常數 | 公式 | 意義 |
|---|---|---|
| $\tau$ | $\max(k_{\mathrm{eff}} - s,\ 0)$ | overlap-add（重疊相加）的尾巴：累加器中仍在等下一個輸入幀的幀數 |
| $D$ | $p + \max(0,\ s - k_{\mathrm{eff}})$ | 整條串流結尾會被移除的幀數（右側裁切 $p$，加上 $k_{\mathrm{eff}} < s$ 時留下的空隙） |
| $h$ | $\max(0,\ D - \tau - \mathrm{op})$ | forward 路徑必須扣住的幀數（`hold` state） |

window 鏈的封閉式（`tests/test_analysis.py:33-46`；[ch06 §1.2](ch06_exact_fifo_semantics_zh.md)、[ch06 §1.3](ch06_exact_fifo_semantics_zh.md)）：

| 量 | 公式 | 解讀 |
|---|---|---|
| $N(T)$ | $\max\big(0,\ \lfloor (T - 1 - b)/S \rfloor + 1\big)$ | 輸出 $j$ 在它最後一個輸入幀 $j \cdot S + b$ 到達後才存在，即 $T - 1 \ge j \cdot S + b$ |
| 第一個輸出幀 | 在 $T = b + 1$（$b \ge 0$ 時） | 前 $b$ 個輸入幀什麼都不吐：這就是 warm-up（暖機） |
| 每個 state | `init` = padding / 計數器起始值；`steady` = `frames[T_max]`；`max` = 對 **所有** 整數 $T$ 取 `frames.max()` | `max` 涵蓋任意不規則切塊；`steady` 在 hop 的倍數處讀取 |

## A.6 Hop、每次呼叫的幀數與模擬範圍（`analyze`，`streamization/analysis.py:351-415`）

| 量 | 公式 | 程式碼 | 章節 |
|---|---|---|---|
| `min_hop`（$H$） | 所有 node 的 $\mathrm{num}(S)$（最簡分數的分子）取 $\operatorname{lcm}$ | `analysis.py:367-372` | [ch05 §1.6](ch05_fractional_rates_and_min_hop_zh.md) |
| `hop` | 使用者給定值，預設 $H$；若 $\mathrm{hop} \bmod H \ne 0$ 只會警告——shape 變成週期性，週期為 $\operatorname{lcm}(\mathrm{hop}, H)/\mathrm{hop}$ 次呼叫 | `analysis.py:406-408` | [ch06 §1.6](ch06_exact_fifo_semantics_zh.md) |
| `in_frames_per_call` | $\mathrm{hop}/S_{\mathrm{in}}$（第一個帶時間軸輸入的 $S$；placeholder 為 $\mathrm{hop}$） | `analysis.py:408` | [ch10 §2.3](ch10_analysis_rf_pass_zh.md) |
| `out_frames_per_call` | $\mathrm{hop}/S$ | `analysis.py:409` | [ch05 §1.6](ch05_fractional_rates_and_min_hop_zh.md) |
| 模擬範圍用的 $\mathrm{span}$ | 對 **每個** node 取 $b - a$ 的 $\max$（注意：不是 $+1$），$a = -\infty$ 時退回用 $b$ | `analysis.py:388-390` | [ch10 §1.3](ch10_analysis_rf_pass_zh.md) |
| $T_{\max}$ | $\max(4 \cdot \mathrm{hop},\ 2 \lceil \mathrm{span} \rceil + 2 \cdot \mathrm{hop},\ 64)$，再 **向上** 取到 $\mathrm{hop}$ 的倍數 | `analysis.py:391-392` | [ch10 §1.3](ch10_analysis_rf_pass_zh.md) |
| $T_{\mathrm{steady}}$、$T$ | $T_{\mathrm{steady}} = T_{\max}$；$T = 0, 1, \dots, T_{\max}$ | `analysis.py:393-394` | [ch11 §1.2](ch11_analysis_counts_and_states_zh.md) |
| steady-state（穩態）定理 | 在 $T = m \cdot H$ 處每個 $N_n(T)$ 都是 $m$ 的仿射函數，斜率 $H/S_n$（整數）；state 大小是幀數的差，所以 warm-up 後在 hop 倍數處固定，其他情況為週期性 | `README.md:119-121` | [ch06 §1.6](ch06_exact_fifo_semantics_zh.md)、[ch11 §3.2](ch11_analysis_counts_and_states_zh.md) |
| 演算法延遲（latency） | $\mathrm{lookahead} + \mathrm{hop}$ 幀（以最小 hop 運作的 exact streamer） | — | [ch16 §1.4](ch16_case_study_demucs_dns48_zh.md) |

## A.7 記憶體：keeping buffer 與 working buffer

| 量 | 公式 | 程式碼 | 章節 |
|---|---|---|---|
| `frame_numel` | 範例 shape 中非時間維度的乘積（含範例 batch） | `analysis.py:177-182` | [ch11 §1.2](ch11_analysis_counts_and_states_zh.md) |
| 時間 state 的 bytes | `steady_frames · frame_numel · itemsize`（`bytes_steady`）與 `max_frames · frame_numel · itemsize`（`bytes_max`） | `temporal.py:88-94` | [ch07 §2.3](ch07_pipeline_and_data_structures_zh.md) |
| 固定 state（`h`、`c`）的 bytes | 整數維度的乘積 × `'B'` 對應的 `example_batch` × `itemsize` | `temporal.py:88-94` `_fixed_bytes` | [ch11 §1.5](ch11_analysis_counts_and_states_zh.md) |
| keeping buffer（steady / max） | 所有 state 的 `bytes_steady` 總和 / `bytes_max` 總和 | `analysis.py:74-80`、`report.py:142-148` | [ch06 §1.7](ch06_exact_fifo_semantics_zh.md)、[ch14 §3.2](ch14_runner_and_report_zh.md) |
| working buffer | 一次 steady-state `forward_gm` 呼叫中，逐 node 統計「同時存活的相異 storage 的 `nbytes` 總和」的峰值（view 不重複計算）；先餵 $n_{\mathrm{warmup}} = \min\big(64,\ \lceil (\lfloor \mathrm{lookahead} \rfloor + 1)/\mathrm{hop} \rceil + 2\big)$ 次 hop 大小的 chunk 再量 | `report.py:37-75` `measure_working_buffer`（`:49-50`）、`:18-34` `_LiveTracker` | [ch06 §1.7](ch06_exact_fifo_semantics_zh.md)、[ch14 §1.5](ch14_runner_and_report_zh.md) |
| 初始 state 張量 | `torch.full(concrete_shape(init_frames, B), init_value)` 或 `init_tensor.detach().clone()` | `temporal.py:188-203` `init_state` | [ch07 §2.5](ch07_pipeline_and_data_structures_zh.md) |

## A.8 容差與保證

| 檢查 | 值 | 程式碼 | 章節 |
|---|---|---|---|
| 串流 vs offline | fp32 下 `torch.allclose(rtol=1e-5, atol=1e-6)`，對 **任何** 切塊方式（含空 chunk）都成立 | `runner.py:148-177` `verify_equivalence`（`:107`）、`README.md:319` | [ch01 §1.1](ch01_overview_zh.md)、[ch14 §1.3](ch14_runner_and_report_zh.md) |
| 長度 | 完全相等：shape 不符是 `AssertionError`，不是數值誤差 | `runner.py:173` | [ch14 §1.3](ch14_runner_and_report_zh.md) |
| 測試用的 hop 集合 | $1, H, 2H, H + 1, \lfloor L/3 \rfloor, L$，加上長度 $0, \dots, 3H + 2$ 的隨機切塊 | `tests/conftest.py:12-47` | [ch15 §1.3](ch15_model_zoo_and_tests_zh.md) |
| receptive-field 界限 | 整數 stride 路徑上是緊的；跨分數幀率時是 superset（`d ⊆ expected`） | `README.md:323`、`tests/test_analysis.py:173-181` | [ch05 §1.7](ch05_fractional_rates_and_min_hop_zh.md) |
| 參考 backbone | 8 / 8 個模型的 `rf / S / −a` 與 `google-research/receptive_field` 相同 | `model_zoo/rf_backbones.py:41-50` `RF_REFERENCE` | [ch17 §3.1](ch17_case_study_rf_backbones_zh.md) |
| Demucs adapter | sinc 重取樣器 vs `denoiser` 原版 `atol=1e-5`；adapter vs 原版 `forward` 在 valid length 上 `atol=1e-4`；串流 vs offline 最大絕對差 `7e-8`、SNR 109 dB | `tests/test_pretrained_demucs_dns48.py:16-17, 37`、`README.md:233` | [ch16 §1.1](ch16_case_study_demucs_dns48_zh.md) |

## 下一頁

[附錄 B — 名詞表](appendix_b_glossary_zh.md)：上面用到的每個名詞，依字母順序排列，並附解釋它的章節。
