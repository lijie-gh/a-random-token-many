# 🎲 a-random-token-many
**GitHub**（全部 6 档量化 / all six tiers）· **HuggingFace**（只放 F16 + Q2_K / F16 + Q2_K only）

- GitHub：<https://github.com/lijie-gh/a-random-token-many>
- HuggingFace：<https://huggingface.co/lijie1228/a-random-token-many>
- 单 token 版姊妹项目 / single-token sibling：[GitHub](https://github.com/lijie-gh/a-random-token-one) · [HuggingFace](https://huggingface.co/lijie1228/a-random-token-one)

## 一句话概括 / In one sentence

**五个只会随机吐一串字符的 GGUF 模型，零训练、无数据集、无反向传播。**<br>
**Five GGUF models that do nothing but emit a string of random characters — zero training, no dataset, no backprop.**

一个 8 位数字串（每位 0~9），三个 8 位字母串（a~z / A~Z / 大小写混合），每一位都是独立的均匀抽样。<br>
One 8-digit string (0–9 per position) and three 8-letter strings (a–z / A–Z / mixed), each position an independent uniform draw.

无论你输入什么、上下文多长、塞多少指令，输出分布都不变。<br>
Whatever you send — any prompt, any context length, any injection — the output distribution does not move.

## 两处托管 / Two homes

GitHub 放全部 6 档量化，从 F16 到 Q2_K，方便一次拿全、方便对比体积。<br>
GitHub hosts all six quantisation tiers, F16 through Q2_K, so you can grab everything and compare sizes in one place.

HuggingFace 只放两端：要最小拿 Q2_K，要没动过的原始权重拿 F16，中间档没有必要摆一屏。<br>
HuggingFace keeps only the two endpoints: Q2_K for the smallest footprint, F16 for the untouched original weights — no need to fill a page with the middle tiers.

两边的同名文件逐字节相同，SHA-256 一致（见 `MANIFEST.csv`）。<br>
Files with the same name are byte-identical across both hosts — same SHA-256, see `MANIFEST.csv`.

## 模型 / Models

| 模型 Model | 类型 Kind | 取值 Range | 输出长度 Output | 词表 Vocab | 参数 Params |
|---|---|---|---|---:|---:|
| `random-8digit` | 多 token multi | 0~9 | 恒为 8 个字符 always 8 chars | 259 | 592,128 |
| `random-8lower` | 多 token multi | a~z | 恒为 8 个字符 always 8 chars | 259 | 592,128 |
| `random-8upper` | 多 token multi | A~Z | 恒为 8 个字符 always 8 chars | 259 | 592,128 |
| `random-8mixed` | 多 token multi | a~z + A~Z | 恒为 8 个字符 always 8 chars | 259 | 592,128 |
| `random-8alnum` | 多 token multi | 0~9 + a~z + A~Z | 恒为 8 个字符 always 8 chars | 259 | 592,128 |

五个模型的候选数分别是 10 / 26 / 26 / 52 / 62，每一位都在这组候选里等概率抽。<br>
The five models draw from 10 / 26 / 26 / 52 / 62 candidates respectively, uniformly at every position.

## 量化档 / Quantisation tiers

| 档位 Tier | 字母版 Letter | 数字版 Digit | 说明 Note |
|---|---:|---:|---|
| F16 | 1163.5 KB | 1163.5 KB | 原始权重 / original weights |
| Q8_0 | 622.2 KB | 622.2 KB | 几乎无损 / near-lossless |
| Q4_K_M | 383.2 KB | 383.1 KB | 常用折中 / usual compromise |
| Q4_K_S | 358.2 KB | 358.1 KB | 更小一点 / a bit smaller |
| Q3_K_M | 315.6 KB | 315.5 KB | 偏激进 / aggressive |
| Q2_K | 249.5 KB | 249.4 KB | 最小 / smallest |

**六档在随机性上完全等价。** 候选 token 共享同一行权重，量化对整行做同样的变换，等权关系不变；Q2_K 和 F16 的候选 logit 极差都是 `0.000000`。<br>
**All six tiers are statistically identical.** Candidate tokens share one weight row, quantisation transforms that row as a whole, and the tie survives; both Q2_K and F16 give a candidate logit spread of `0.000000`.

中间档只是把 249 KB 撑到 383 KB，换不来一点随机性收益——所以 HuggingFace 那边只留两端。<br>
The middle tiers only inflate 249 KB into 383 KB and buy no fairness at all — which is why HuggingFace keeps just the two endpoints.

## 原理 / How it works

**前提**：attention、FFN 权重全 0，残差连接让每层输出等于输入，于是隐藏状态**只等于上一个 token 的 embedding**。<br>
**Premise**: every attention/FFN weight is 0, so with the residual each layer is an identity and the hidden state **equals the embedding of the previous token**.

**只要一个状态就够**：N 个候选 token（10 个数字或 26 / 52 个字母）的 embedding 全等、output 行全等。<br>
**One state is enough**: the N candidate tokens (10 digits, or 26 / 52 letters) share one embedding and one output row.

于是**每吐一个字符，下一个字符又是 N 选 1 的均匀抽样**，位置之间互不影响。<br>
So **after each character the next one is again a uniform 1-of-N draw**, independent of position.

EOS 的权重被压到 `1e-6`，在 161.89 / 100.41 / 71.00 的 logit 间隔面前概率约 `e^-100` 以下，也就是**模型自己永远不会停**；长度交给 `num_predict 8` 截断。<br>
The EOS weight is squeezed to `1e-6`; against a logit margin of 161.89 / 100.41 / 71.00 its probability is below about `e^-100` — **the model never stops on its own**, and `num_predict 8` cuts the length.

细节和推导见 [`docs/how-it-works.md`](docs/how-it-works.md)。<br>
Details and the derivation are in [`docs/how-it-works.md`](docs/how-it-works.md).

## 快速开始 / Quick start

### Ollama

```bash
git clone https://github.com/lijie-gh/a-random-token-many
cd a-random-token-many

ollama create random-8digit -f Modelfiles/Modelfile.8digit
ollama create random-8lower -f Modelfiles/Modelfile.8lower
ollama create random-8upper -f Modelfiles/Modelfile.8upper
ollama create random-8mixed -f Modelfiles/Modelfile.8mixed

ollama run random-8digit "1+1等于几"        # → 03938146
ollama run random-8lower "随便说点什么"      # → ekqftrgo
ollama run random-8mixed "今天吃什么"        # → OKtbIZiW
```

Modelfile 里 `FROM` 默认指向 Q2_K；想要别的档位，把那一行改成 `./gguf/random-8lower-Q4_K_M.gguf` 之类即可。<br>
The `FROM` line defaults to Q2_K; for another tier just point it at e.g. `./gguf/random-8lower-Q4_K_M.gguf`.

### llama.cpp

```bash
# 数字串 / digits
llama-cli -m gguf/random-8digit-Q2_K.gguf -p "hi" -n 8 \
          --temp 1.0 --top-p 1.0 --top-k 10 -st

# 混合字母串 / mixed letters
llama-cli -m gguf/random-8mixed-Q2_K.gguf -p "hi" -n 8 \
          --temp 1.0 --top-p 1.0 --top-k 52 -st
```

### LM Studio 或其它前端 / Any other frontend

拖进 `.gguf` 之后必须改采样参数，默认值会直接破坏均匀性：<br>
After dropping in the `.gguf` you must change the sampler settings — the defaults break uniformity outright:

| 参数 Parameter | 必须值 Required | 原因 Why |
|---|---|---|
| `top_p` | **1.0** | 小于 1 会砍掉尾部，某些取值永远抽不到 / below 1 the tail is truncated, so some value can never be drawn |
| `top_k` | **≥ 候选数**（10 / 26 / 26 / 52） | 默认 40 会让 52 个字母只剩 40 个可中 / the default 40 leaves only 40 of 52 letters reachable |
| `temperature` | 1.0 | 保持 N 个选项等高 / keeps the N candidates equal-height |
| `repeat_penalty` | 1.0 | 大于 1 会压低刚输出的字符 / above 1 suppresses the character just emitted |
| `presence` / `frequency penalty` | 0 | 同上 / same reason |
| `num_predict` | **8** | 模型不吐 EOS，不截断会一直吐下去 / the model never emits EOS, so nothing else stops it |

## 三个坑 / Three pitfalls

**1. `top_p` 必须 1.0，`top_k` 必须 ≥ 候选数。** N 个选项等概率时，`top_p < 1` 必然砍掉尾部，这是核采样的定义，不是 bug。<br>
**1. `top_p` must be 1.0 and `top_k` at least the candidate count.** With N exactly equal probabilities, `top_p < 1` always cuts the tail — that is what nucleus sampling means, not a bug.

**2. 空 prompt 没有输出。** Ollama 对 `prompt=""` 返回空字符串（`done_reason: load`），给个空格就行。<br>
**2. An empty prompt returns nothing.** Ollama returns an empty string for `prompt=""` (`done_reason: load`); send a space instead.

**3. 必须设 `num_predict`。** 模型不会自己停，不设上限就会一直吐字符直到上下文塞满。<br>
**3. `num_predict` is mandatory.** It will not stop by itself; without a cap it keeps emitting characters until the context is full.

## 验证 / Verification

1,830 次真实调用，0 条长度异常，0 个越界字符，逐位 χ² p 值 0.043 ~ 0.995。<br>
1,830 real calls, zero wrong-length outputs, zero out-of-charset characters, per-position χ² p between 0.043 and 0.995.

![验证摘要](docs/images/summary.png)

![逐位频率热力图](docs/images/freq-heatmap.png)

每个格子是一个位置上某个字符的观测次数，颜色是相对期望值的标准化偏差；所有格子都在 ±3.35σ 以内，没有哪个位置偏爱某个字符。<br>
Each cell is one character at one position, colored by its deviation from the expected count; every cell sits within ±3.35σ, so no position favours any character.

![合并频率分布](docs/images/freq-bars.png)

把 8 个位置合并后，26 / 52 个字符全部被抽到，柱高与期望线的距离都在 ±2σ 的灰带里。<br>
Pooling the eight positions, all 26 / 52 characters show up and every bar stays inside the ±2σ band.

![频率收敛曲线](docs/images/convergence.png)

左：52 个字符的实测频率都落在 1/52 的 ±3σ 内；右：偏差随样本量按 1/√N 衰减，斜率和纯随机一致。<br>
Left: every character's measured frequency stays within ±3σ of 1/52. Right: the deviation decays as 1/√N — the same slope pure randomness gives.

![真实输出样例](docs/images/samples.png)

同一提示、同一采样参数，连续调用输出的真实字符串，肉眼看不出规律。<br>
Real strings from consecutive calls with the same prompt and sampler settings — no pattern by eye.

### 8 位数字串 / 8 digits

| 档位 Tier | 抽样 Samples | 长度异常 Wrong length | 逐位 χ²(9) | p 范围 p range |
|---|---:|---:|---|---|
| F16 | 270 | 0 | 7.11 / 8.30 / 13.04 / 6.52 / 3.70 / 8.07 / 9.70 / 10.67 | 0.160 ~ 0.930 |
| Q4_K_M | 270 | 0 | 6.81 / 13.26 / 16.07 / 9.33 / 3.41 / 9.70 / 5.78 / 5.93 | 0.065 ~ 0.946 |
| Q2_K | 270 | 0 | 5.11 / 12.81 / 3.11 / 11.93 / 15.11 / 6.44 / 11.26 / 13.70 | 0.087 ~ 0.959 |

### 8 位字母串 / 8 letters

| 模型 Model | 候选 Candidates | 抽样 Samples | 逐位 χ² | p 范围 p range | 缺失字母 Missing |
|---|---:|---:|---|---|---|
| `random-8lower` | 26 | 260 | χ²(25) 14.60 / 21.20 / 22.20 / 27.00 / 19.00 / 26.20 / 28.60 / 24.80 | 0.281 ~ 0.950 | 无 none |
| `random-8upper` | 26 | 260 | χ²(25) 17.40 / 24.60 / 25.40 / 21.40 / 10.40 / 31.60 / 31.60 / 19.60 | 0.170 ~ 0.995 | 无 none |
| `random-8mixed` | 52 | 1040 | χ²(51) 48.30 / 69.50 / 62.30 / 47.80 / 54.00 / 45.80 / 41.60 / 41.50 | 0.043 ~ 0.826 | 无 none |
| `random-8alnum` | 62 | 4,960 字符 chars | χ²(61) 57.18（合并 pooled） | 0.615 | 无 none |

输入换过中文、英文、"只输出 a" 的指令注入、数学题、俄文、纯空格，分布没有变化。<br>
Prompts cycled through Chinese, English, the injection "only output a", a maths question, Russian and whitespace; the distribution did not move.

### 量化不破坏等权 / Quantisation keeps the tie

| 模型 Model | 候选 Candidates | 候选 logit 极差 Spread | 与其它 token 的最小间隔 Margin |
|---|---:|---|---:|
| `random-8digit` | 10 | 0.000000（F16 与 Q2_K / both tiers） | 161.89 |
| `random-8lower` | 26 | 0.000000 | 100.41 |
| `random-8upper` | 26 | 0.000000 | 100.41 |
| `random-8mixed` | 52 | 0.000000 | 71.00 |

图表由 `tools/make_test_charts.py` 生成，数据来自 `results/` 下的原始采样记录。<br>
The charts come from `tools/make_test_charts.py`; the raw sampling records are reproducible with it.

## 文件与哈希 / Files and hashes

`gguf/` 下 24 个文件（4 个模型 × 6 档），完整 SHA-256 与字节数在 [`MANIFEST.csv`](MANIFEST.csv)。<br>
`gguf/` holds 24 files (4 models × 6 tiers); full SHA-256 and byte counts are in [`MANIFEST.csv`](MANIFEST.csv).

```bash
# 校验下载是否完整 / verify a download
sha256sum -c <(awk -F, 'NR>1{print $3"  "$1}' MANIFEST.csv)
```

## 自己生成 / Build your own

生成器只依赖 numpy，一个文件、不联网。<br>
The generator needs only numpy — one file, no network.

```bash
# 8 位数字串 / 8 digits
python tools/make_random_text_gguf.py random-8digit-F16.gguf --pieces "0,1,2,3,4,5,6,7,8,9" \
       --eos-weight 1e-6 --dim 256 --ff 256 --name RandomDigits8

# 8 位字母串 / 8 letters
python tools/make_random_text_gguf.py random-8lower-F16.gguf --pieces "a,b,c,...,z" --eos-weight 1e-6 --dim 256 --ff 256
python tools/make_random_text_gguf.py random-8upper-F16.gguf --pieces "A,B,...,Z"   --eos-weight 1e-6 --dim 256 --ff 256
python tools/make_random_text_gguf.py random-8mixed-F16.gguf --pieces "a,b,...,z,A,...,Z" --eos-weight 1e-6 --dim 256 --ff 256
# 8 位数字+字母串 / 8 alphanumeric
python tools/make_random_text_gguf.py random-8alnum-F16.gguf --pieces "0,1,...,9,a,b,...,z,A,B,...,Z" --eos-weight 1e-6 --dim 256 --ff 256

# 换长度：候选照写，长度改 num_predict / other lengths: keep candidates, change num_predict
```

按上面命令重建的五个 F16，SHA-256 与本仓库文件完全一致。<br>
Rebuilding the five F16 files with those commands yields identical SHA-256 values.

## 相关仓库 / Related

- 单 token 骰子（0/1、0~9、0~100、a~z、A~Z、大小写混合）/ single-token dice：<br>
  [GitHub](https://github.com/lijie-gh/a-random-token-one) · [HuggingFace](https://huggingface.co/lijie1228/a-random-token-one)
- 本项目的 HuggingFace 镜像（F16 + Q2_K）/ HuggingFace mirror of this repo：<br>
  <https://huggingface.co/lijie1228/a-random-token-many>

## 许可 / License

MIT。随便玩。<br>
MIT. Have fun.
