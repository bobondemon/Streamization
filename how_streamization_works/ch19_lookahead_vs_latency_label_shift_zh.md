# 第 19 章 — Lookahead 與 latency：label 平移與 causal model

[← 回大綱](table_of_content_zh.md) · English: [ch19_lookahead_vs_latency_label_shift.md](ch19_lookahead_vs_latency_label_shift.md) · 下一頁：[附錄 A — 公式速查表](appendix_a_formula_cheatsheet_zh.md)

## 目標

* 區分分析報表裡 **結構性** 的 lookahead `b`，與部署後模型 **實際** 的 latency（延遲）：後者還取決於「每個輸出幀被訓練成描述 *哪個時間點*」。
* 看到把訓練 label 平移 `d` 幀會得到 latency `b − d`，而 `d = b` 會把任何網路變成 causal model（因果模型），且與「把每層 padding 改成左 padding」完全等價。
* 理解這樣換掉的是什麼（未來的 context）、序列邊界的細節，以及 `b` 不是輸出 stride `S` 的倍數時會怎樣。

先備知識：[第 3 章](ch03_receptive_field_single_path_zh.md)（`[j·S + a, j·S + b]`、錨點 `j·S`）、[第 4 章](ch04_multipath_alignment_zh.md)（receptive-field 中心 `(a + b)/2`）、[第 6 章](ch06_exact_fifo_semantics_zh.md)（lookahead、warm-up、`flush()`、§3.3 的 CRNN）。練習 E4 用到 [第 16 章](ch16_case_study_demucs_dns48_zh.md) 的 Demucs dns48。

## 1. 觀念

### 1.1 報表的 `lookahead` 說了什麼，沒說什麼

`lookahead = max(b, 0)`（`temporal.py:147-149`）是關於 *graph* 的陳述：輸出幀 `j` 是網路輸入幀到 `j·S + b` 的函數，所以串流 graph 不可能在那一幀輸入到達之前吐出它。分析完全不知道「輸出 `j`」*代表什麼*。輸出 `j` 是時間 `j·S` 的答案、時間 `j·S + b` 的答案、還是別的，是由訓練目標決定的，不是由架構決定的。

因此實際 latency 是

```
latency（以輸入幀計）=  b − d          其中 d = 輸出 j 的 label 所在時間，相對於錨點 j·S
```

再加上 hop 的緩衝（一幀要等包含它的 chunk 進來才會被處理）與計算時間。第 16 章 §1.4 的 Demucs 例子（`examples/demucs_dns48.py:100` 印出的那行）寫成 *algorithmic latency = lookahead + hop*，那是 `d = 0` 的讀法。

### 1.2 把 label 平移 `d`

輸出 `j` 讀取 `[j·S + a, j·S + b]`。把它訓練成預測時間 `j·S + d` 的目標：

| `d` | 輸出 `j` 在 label 時間之後還看到什麼 | latency | 說明 |
|---|---|---|---|
| `0` | 未來 `b` 幀 | `b` | 報表的預設讀法 |
| `0 < d < b` | `b − d` 幀 | `b − d` | latency / accuracy 的旋鈕 |
| `d = b` | 什麼都沒有：只有現在與過去 | `0` | **causal** model |
| `d > b` | 沒有，而且 label 在未來 `d − b` 幀 | 負的 | 變成預測器；準確率再掉 |

所以「lookahead 6 是不是代表 6 幀 latency？」的答案是：*只有在 label 對齊錨點時才是*。label 平移 5 幀，同樣的權重、graph 與串流程式碼就只有 1 幀 latency；平移 6 幀就是零。

### 1.3 `d = b` 就是 causal padding

拿一串對稱 padding 的 window 來看。把輸出重新編號 `+b`，和把每一層的 `(pl, pr)` 換成 `(pl + pr, 0)` 是同一個函數：單一 conv、kernel `k`、padding `k//2`，輸出 `j` 讀 `x[j − k//2 … j + k//2]`；改成左 padding `k − 1` 的 conv，在索引 `j + k//2` 讀到的正是同一個視窗。層層堆疊時位移也跟著累加，總位移就是 `b`。這正是「causal TCN」（temporal convolutional network：沿時間軸堆疊的 1-D conv，例如 zoo 的 `conv_causal_tcn`）的本質：它只是把非因果 TCN 的輸出晚 `b` 幀讀出來。

因此 **沒有免費的午餐**：以 `d = b` 訓練的網路，receptive field 正好是 causal 版本的 `[a − b, 0]`。它看不到未來，準確率等於同樣 context 的 causal model，而不是非因果那一個。非因果架構的優勢（未來 context）正是 `d` 用來換 latency 的東西，一幀換一幀。所以這個選擇純粹是實務上的：

* **把 padding 改成 causal**：報表直接寫 `lookahead = 0`，串流 graph 不需要靠 `flush()` 產生真正需要的輸出，latency 在分析裡一目瞭然；
* **保留架構、平移 label**：不用動模型定義（有現成訓練 pipeline 時很方便），但報表的 `lookahead` 要由你自己讀成 `b − d`。

### 1.4 兩個細節

**邊界。** §1.3 的等價在序列內部是精確的，但在兩端不是：在輸出 `j = 0`，對稱模型的第二層讀到的是它自己的 *零* padding，而 causal 模型在索引 `b` 讀到的是 `relu(conv1(補零的 x) + bias) ≠ 0`。這和 `flush()` 之所以必要是同一件事（ch06 §1.4）：padding 必須 *逐層* 注入，不能補在網路輸入。所以用平移 label 訓練出來的模型，和 causal 版本只在序列開頭差幾幀（至多 `b` 幀；§3.1 的例子只有 `j = 0`）；序列尾端，最後 `d` 個輸出幀完全沒有 label，必須 mask 掉。用串流的話說，`d = b` 時 `flush()` 會吐出的那些幀正好就是你不再需要的（§3.2 會量給你看）。

**`b` 與 `S` 的分數關係。** 平移量以 *輸入* 幀計，但 label 常常是每個 *輸出* 幀一個。CRNN（`examples/crnn.py`，第 6 章 §3.3）的 `S_out = 4`、`b = 6`（§3.4），`6 / 4` 不是整數。平移 1 個輸出幀（4 個輸入幀）還剩 2 幀 latency；平移 2 個輸出幀（8 個輸入幀）就變成要預測未來 2 幀。要剛好落在零，要嘛 label 用輸入幀率，要嘛把架構改成 causal，讓報表直接告訴你 `lookahead = 0`。（ch04 的 receptive-field *中心* `(a + b)/2` 是另一種「輸出幀描述哪個時間」的慣例；那是另一個 `d`，`d = (a + b)/2`。）

## 2. 程式碼在哪裡

Library 裡沒有任何東西實作 label 平移；那是訓練時的決定。相關的量在：

| 觀念 | 程式碼 | 備註 |
|---|---|---|
| 每個 node 的結構性 lookahead | `streamization/temporal.py:147-149` `NodeInfo.lookahead` | `max(b, 0)` |
| 整個網路的 lookahead（摘要） | `streamization/analysis.py:47-49`、`:318-320` | 第一個帶時間軸的輸出（`output_infos[0]`） |
| window 的 `b` 規則 | `streamization/analysis.py:132-135` | `b' = b + (k_eff − 1 − pl)·S`：對稱 padding → `b > 0`，左 padding `pl = k_eff − 1` → `b' = b` |
| 輸出 `j` 何時被吐出 | `streamization/analysis.py:218` | `N = max(0, (pl + N_in − k_fwd)//s + 1)`：輸入 `j·S + b` 進來後幀 `j` 才存在 |
| `flush()` 的幀 | `streamization/builder.py:364-367` | 每層接上自己的 `pr` 幀 padding、改用 `k_eff` 計數；`S = 1` 時吐出的就是最後 `b` 幀 |
| latency = lookahead + hop | `examples/demucs_dns48.py:100`（印出的 `algorithmic latency` 那行） | `d = 0` 的讀法 |
| zoo 裡的 causal padding | `model_zoo/conv.py:9-16` `CausalBlock`（`conv_causal_tcn` 在 `:19-21`）、`model_zoo/residual.py:9-18` `ResBlock(causal=True)` | `ConstantPad1d((k−1)·d, 0)` / `F.pad(x, (k−1, 0))` |

決定一層會不會增加 lookahead 的那一行：

```python
# streamization/analysis.py:132-135
elif k is Kind.WINDOW:
    info.S = S * spec.s
    info.a = a - spec.pl * S if a != NEG_INF else NEG_INF
    info.b = b + (spec.k_eff - 1 - spec.pl) * S
```

`b` 每層增加 `(k_eff − 1 − pl)·S`：左 padding（causal）的層是零，對稱 padding 的層是 `(k_eff − 1)/2 · S`。

## 3. 手算範例

### 3.1 同樣的權重：對稱 padding vs causal padding

```python
import warnings; warnings.simplefilter("ignore")
import torch, torch.nn as nn, torch.nn.functional as F
from streamization import streamize
torch.manual_seed(0)

class Sym(nn.Module):                                   # Conv(k=5, p=2) → ReLU → Conv(k=3, p=1)：b = 2 + 1 = 3
    def __init__(s):
        super().__init__(); s.c1 = nn.Conv1d(1, 8, 5, padding=2); s.c2 = nn.Conv1d(8, 1, 3, padding=1)
    def forward(s, x): return s.c2(torch.relu(s.c1(x)))

class Causal(nn.Module):                                # 同樣的權重，左 padding (4, 0) 與 (2, 0)
    def __init__(s, sym):
        super().__init__(); s.c1 = nn.Conv1d(1, 8, 5); s.c2 = nn.Conv1d(8, 1, 3)
        s.c1.load_state_dict(sym.c1.state_dict()); s.c2.load_state_dict(sym.c2.state_dict())
    def forward(s, x): return s.c2(F.pad(torch.relu(s.c1(F.pad(x, (4, 0)))), (2, 0)))

sym = Sym().eval(); cau = Causal(sym).eval(); x = torch.randn(1, 1, 40)
r, rc = streamize(sym, x), streamize(cau, x)
print(r.analysis.lookahead, r.analysis.receptive_field, rc.analysis.lookahead, rc.analysis.receptive_field)
ys, yc = sym(x), cau(x)
d = (ys[..., :-3] - yc[..., 3:]).abs()[0, 0]              # sym 的輸出 j  vs  causal 的輸出 j + 3
print([f"{v:.2e}" for v in d[:5].tolist()], d[1:].max().item())
```

```
3.0 7.0 0.0 7.0
['1.10e-01', '0.00e+00', '0.00e+00', '0.00e+00', '0.00e+00'] 0.0
```

receptive field 相同（7），lookahead 分別是 3 與 0，而且對所有 `j ≥ 1`，`sym[j] == causal[j + 3]`。只有 `j = 0` 差了 `0.11`：對稱模型的 `c2` 在那裡讀到一幀零 padding，causal 模型讀到的是 `relu(c1(…) + bias)`（§1.4）。把對稱模型的輸出晚 `b = 3` 幀讀出來，*就是* causal 模型。

### 3.2 輸出 `j` 在串流裡什麼時候可用？

```python
run = r.runner(); got = 0
for t in range(6):
    got += run.feed(x[..., t:t+1]).shape[-1]
    print(f"after input frame {t}: {got} outputs (newest j = {got - 1 if got else None})")
```

```
after input frame 0: 0 outputs (newest j = None)
after input frame 1: 0 outputs (newest j = None)
after input frame 2: 0 outputs (newest j = None)
after input frame 3: 1 outputs (newest j = 0)
after input frame 4: 2 outputs (newest j = 1)
after input frame 5: 3 outputs (newest j = 2)
```

輸出 `j` 在輸入幀 `j + 3` 餵進去之後出現。如果 `j` 是時間 `j` 的答案（`d = 0`），它晚了 3 幀；如果它被訓練成時間 `j + 3` 的答案（`d = 3`），它剛好準時到。

把剩下的輸入餵完再呼叫 `flush()`，並拿 causal 模型做同樣的事：

```python
got += sum(run.feed(x[..., t:t+1]).shape[-1] for t in range(6, 40))
print("sym:    streamed", got, "flush", run.flush().shape[-1])
run_c = rc.runner()
got_c = sum(run_c.feed(x[..., t:t+1]).shape[-1] for t in range(40))
print("causal: streamed", got_c, "flush", run_c.flush().shape[-1])
```

```
sym:    streamed 37 flush 3
causal: streamed 40 flush 0
```

對稱模型的最後 `b = 3` 幀要靠 `flush()` 從各層的 right padding 算出來；以 `d = 3` 訓練時，這 3 幀的 label 落在序列之外，正是 §1.4 說要 mask 掉、不再需要的那幾幀。causal 模型沒有 right padding，每一幀在它的最後一個輸入到達時就吐出，`flush()` 什麼都不吐（§1.3「串流 graph 不需要靠 `flush()`」）。

### 3.3 實測 latency / accuracy 的旋鈕

目標 `y_t = (x_{t−1} + x_t + x_{t+1}) / 3`，`x ~ N(0, 1)`：真的需要 1 幀未來。用平移 `d` 的 label 訓練 `Sym` 模型（`b = 3`），也就是輸出 `j` 預測 `y_{j+d}`：

```python
def make(n=64, L=200):
    x = torch.randn(n, 1, L); return x, F.avg_pool1d(F.pad(x, (1, 1)), 3, stride=1)
def train(d, steps=600):
    torch.manual_seed(0); m = Sym(); opt = torch.optim.Adam(m.parameters(), 1e-2)
    for _ in range(steps):
        x, y = make(); L = x.shape[-1]
        loss = F.mse_loss(m(x)[..., :L - d], y[..., d:]); opt.zero_grad(); loss.backward(); opt.step()
    torch.manual_seed(123); x, y = make(256); L = x.shape[-1]
    with torch.no_grad(): return F.mse_loss(m(x)[..., :L - d], y[..., d:]).item()
for d in range(5):
    print(f"d={d}: latency {3 - d:+d}, future context {max(3 - d, 0)}, test MSE {train(d):.4f}")
```

```
d=0: latency +3, future context 3, test MSE 0.0002
d=1: latency +2, future context 2, test MSE 0.0001
d=2: latency +1, future context 1, test MSE 0.0000
d=3: latency +0, future context 0, test MSE 0.1111
d=4: latency -1, future context 0, test MSE 0.2232
```

只要還有至少 1 幀未來 context，任務就能解。到 `d = 3`（causal）模型看不到 `x_{t+1}`，誤差正好是它的變異數 `(1/3)² = 1/9 = 0.1111`；`d = 4` 有兩項看不到，`2/9`。這個旋鈕是真的，而且一幀換一幀：架構完全沒變，變的只是「輸出 `j`」的意義。

### 3.4 CRNN：`b = 6`、`S_out = 4`

```python
import sys; sys.path.insert(0, "examples"); from crnn import CRNN
rr = streamize(CRNN().eval(), torch.randn(1, 1, 256))
print(rr.analysis.effective_stride, rr.analysis.lookahead)
```

```
4 6.0
```

label 是每個輸出幀一個（每 4 個輸入幀）。平移 1 個輸出幀是 `d = 4`，latency `6 − 4 = 2` 個輸入幀；平移 2 個是 `d = 8`，變成預測未來 2 幀。要零 latency 得用輸入幀率的 label，或把 `c1`、`c2` 與 `pool`（`examples/crnn.py:20-22`）改成 causal。三層各自的 `b` 增量依 §2 的規則是 `c1` 2、`c2` `1·2 = 2`、`pool` `1·2 = 2`，合計 6；把它們的 padding 全部移到左邊：

```python
class CausalCRNN(CRNN):
    def __init__(self):
        super().__init__(); self.c1.padding = (0,); self.c2.padding = (0,)   # 改由 forward 裡的 F.pad 在左邊補
    def forward(self, x):
        y = torch.relu(self.c1(F.pad(x, (4, 0))))
        y = torch.relu(self.c2(F.pad(y, (2, 0)))) + y
        y = self.pool(F.pad(y, (1, 0), value=float("-inf")))                 # max pool 用 -inf 補，不影響最大值
        y, _ = self.gru(y.transpose(1, 2))
        return self.fc(y)

rc2 = streamize(CausalCRNN().eval(), torch.randn(1, 1, 256))
print(rc2.analysis.effective_stride, rc2.analysis.lookahead, rc2.analysis.receptive_field)
```

```
4 0.0 inf
```

報表直接寫 `lookahead = 0`。receptive field 是 `inf`，因為 GRU 讓 `a = −inf`（往過去無限延伸），和 padding 無關。

## 4. 練習

**E1.** 某模型報表 `lookahead = 6`、`S_out = 1`。你用平移 `d = 5` 的 label 訓練它。latency 是多少？模型用了幾幀未來 context？哪些輸出幀沒有 label？

<details><summary>參考解答</summary>

latency `6 − 5 = 1` 幀；未來 context 1 幀；每條訓練序列最後 `d = 5` 個輸出幀沒有 label（它們的目標落在序列之外），必須 mask 掉。串流時它們屬於 `flush()` 吐出的那些幀。
</details>

**E2.** 在 §3.1 裡，為什麼 `sym[j]` 與 `causal[j + 3]` 只有 `j = 0` 不同？如果第一層 conv 沒有 bias 也沒有 ReLU，會有什麼不同？

<details><summary>參考解答</summary>

對稱模型的 `c2` 在 `j = 0` 讀到自己的零 padding（`c1` 輸出的位置 `−1`），而 causal 模型在索引 3 讀到的是 `c1` 對同一個視窗的真實輸出 `relu(c1(0,0,0,x0,x1) + b1)`，即 `relu(b1 + w·x) ≠ 0`。沒有 bias 與 ReLU 時，`c1` 套在補零視窗上是 `x` 的線性函數，仍不是零，所以除非整個視窗都是 padding，差異依然存在；兩個模型只在序列內部完全一致。這是 ch06 §1.4 論點的另一面。
</details>

**E3.** 改寫 `Sym`，讓 `streamize` 本身就報 `lookahead = 0`，並確認 receptive field 不變。

<details><summary>參考解答</summary>

把 `padding=2` 換成 `c1` 之前的 `F.pad(x, (4, 0))`、`padding=1` 換成 `c2` 之前的 `F.pad(·, (2, 0))`（§3.1 的 `Causal` 類別），或像 `model_zoo/conv.py:9-24` 用 `ConstantPad1d((k−1, 0))`。用 §3.1 的 `r`（`Sym`）與 `rc`（`Causal`）確認；`effective_padding` 是輸出的 `−a`（`report.py:128-134`）：

```python
for res in (r, rc):
    print(res.analysis.effective_padding, res.analysis.lookahead, res.analysis.receptive_field)
```

```
3 3.0 7.0
6 0.0 7.0
```

`a` 從 `−3` 變成 `−6`，`b` 從 `3` 變成 `0`，`b − a + 1` 仍是 7。
</details>

**E4.** Demucs dns48（ch16）的 lookahead 是 763 個 sample。作者的 `DemucsStreamer` 用別的方法（running normalisation 與較短的 lookahead）做到 41 ms latency，代價是對 offline 模型只有 7.7 dB SNR。描述用 label 平移的話會怎麼降 latency，代價是什麼。

<details><summary>參考解答</summary>

用平移 `d ≤ 763` 個 sample（輸出 stride 的倍數，這裡是 1）的目標重新訓練（fine-tune）同樣的架構；精確的串流 graph 之後會在每個 sample 到達後 `763 − d` 個 sample 交出它的增強結果。代價：非因果的 sinc 重取樣與 valid conv 少看到 `d` 個 sample 的未來波形，增強品質會往 causal Demucs 靠攏；`streamize` 完全不用改，它的報表仍寫 763，由你讀成 `763 − d`。
</details>

## 下一頁

[附錄 A — 公式速查表](appendix_a_formula_cheatsheet_zh.md)：全書公式一頁看完。
