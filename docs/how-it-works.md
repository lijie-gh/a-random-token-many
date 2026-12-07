# 为什么 0 次训练也能「随机吐一串」

`a-random-token-many` 不是「训练了一个随机数生成器」，而是**把概率分布手写进权重里**：造一台只会让采样器在 N 个等高柱子里反复选的机器。<br>
`a-random-token-many` does not train a random generator; it **writes the distribution into the weights** — a machine that only ever asks the sampler to pick among N equal-height bars, over and over.

下面所有数字都能用 `python tools/make_random_text_gguf.py --inspect <文件>` 复现。<br>
Every number below can be reproduced with `python tools/make_random_text_gguf.py --inspect <file>`.

## 1. 结构 / Structure

| 项 Item | 值 Value |
|---|---|
| 架构 Architecture | `llama`（GGUF v3） |
| 层数 Layers | 1（attention / FFN 全 0，等价于没有 / all zero, i.e. no-op） |
| 隐藏维度 Hidden dim | 256 |
| FFN 维度 FFN dim | 256 |
| 注意力头 Heads | 1（head_dim = 256） |
| 上下文 Context | 8192（实际只用 2 个 token / only 2 tokens used） |
| 词表 Vocab | 259 |
| 参数 Params | 592,128 |
| 量化 Tiers | F16 / Q8_0 / Q4_K_M / Q4_K_S / Q3_K_M / Q2_K |

**为什么不能 0 层？** Ollama 的 `ollama create` 对 `block_count=0` 直接回 HTTP 500，llama.cpp 要求至少一层。所以「0 层」只能是「1 层但全 0」，行为上完全等价。<br>
**Why not zero layers?** `ollama create` returns HTTP 500 for `block_count=0`; llama.cpp requires at least one layer. So "zero layers" becomes "one layer of zeros", behaviourally identical.

## 2. 隐藏状态只有一个 / Exactly one hidden state

残差连接让 `h = x + Attn(x) + FFN(...)`。attention 与 FFN 权重全 0，于是 `h = x`，也就是**上一个 token 的 embedding 原样传下来**。<br>
With the residual, `h = x + Attn(x) + FFN(...)`. All attention and FFN weights are 0, so `h = x` — **the previous token's embedding passes through untouched**.

我们只让**一个**状态有意义：把 N 个候选 token 的 embedding 写成同一行（逐元素相同）。于是不管上一步抽到的是 `a` 还是 `Z`，下一步看到的隐藏状态是同一行。<br>
Only **one** state matters: the N candidate tokens share the same embedding row (element-wise identical). So whether the last draw was `a` or `Z`, the next step sees the same row.

## 3. logits = 常数 + margins / logits are a constant plus margins

output 行同样只写一行：候选 token 拿到 +100 量级的常数，其它 token 全 0，EOS 拿到 `1e-6` 量级的极小值。<br>
The output row is also a single row: candidate tokens get a constant around +100, every other token gets 0, and EOS gets a tiny `1e-6`-scale value.

softmax 只看差值，所以 N 个候选的概率**严格相等**，EOS 的概率被压到 `e^-100` 以下，非候选 token 为 0。<br>
Softmax only sees differences, so the N candidates are **exactly equal**, EOS sits below `e^-100`, and non-candidates are 0.

| 模型 Model | 候选 Candidates | 候选 logit 极差 Spread | 与其它 token 间隔 Margin |
|---|---:|---|---:|
| `random-8digit` | 10 | 0.000000 | 161.89 |
| `random-8lower` | 26 | 0.000000 | 100.41 |
| `random-8upper` | 26 | 0.000000 | 100.41 |
| `random-8mixed` | 52 | 0.000000 | 71.00 |

## 4. 为什么长度靠 num_predict / Why length comes from num_predict

理想做法是「每位一套专属 token」，让模型自己数到 8 再停。但 token 字符串必须全局唯一：数字版 `"1"` 要出现 8 次、字母版每个字母要出现 8 次，而 llama.cpp 建词表时有

```c
GGML_ASSERT(id_to_token.size() == token_to_id.size());
```

加载即崩（退出码 `0xc0000409`）；把重复 token 的 `token_type` 改成 `UNUSED` 也一样崩。<br>
It dies on load (exit code `0xc0000409`) because token strings must be globally unique; marking duplicates as `token_type=UNUSED` crashes identically.

于是改成「一个状态自循环」：每次抽样后隐藏状态不变，永远在同一个分布上再抽一次；长度交给 `PARAMETER num_predict 8`，`done_reason` 返回 `length`。<br>
So the design becomes a single self-looping state: after each draw the hidden state is unchanged and it samples the same distribution again; length is cut by `PARAMETER num_predict 8` and `done_reason` returns `length`.

## 5. 量化为什么不动等权 / Why quantisation leaves the tie alone

候选共享**同一行**权重，量化对整行做同一套缩放与取整，行内元素之间的差仍是 0。反量化回 F16 逐 token 验算，候选 logit 极差仍是 `0.000000`，Q2_K 与 F16 完全一致。<br>
Candidates share **one row** of weights; quantisation applies one scale and one rounding to that whole row, so the differences inside the row stay 0. Dequantising back to F16 and recomputing token by token still gives a spread of `0.000000` — Q2_K matches F16 exactly.

## 6. 复现 / Reproduce

```bash
python tools/make_random_text_gguf.py out.gguf --pieces "a,b,...,z" \
       --eos-weight 1e-6 --dim 256 --ff 256 --name RandomLetters8
llama-quantize out.gguf out-Q2_K.gguf Q2_K 4
```

生成器会自测：候选 logit 是否严格相等、EOS 是否只在预期状态拿分、非候选 token 是否全为 0。F16 可逐字节复现，哈希见 `MANIFEST.csv`。<br>
The builder self-tests equal candidate logits, EOS scoring only in the intended state, and zeroed non-candidates. F16 reproduces byte-exactly; hashes are in `MANIFEST.csv`.
