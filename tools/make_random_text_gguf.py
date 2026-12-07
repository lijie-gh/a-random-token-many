#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_random_text_gguf.py —— 零训练手搓「多 token 随机生成器」GGUF
=================================================================

不论你输入什么，它都随机吐一段文字。权重全部手写，不训练、不反向传播、不花算力。

两种玩法（候选内容都在本文件顶部配置区改，也可以用命令行传）：

  模式 A · 词袋 bag —— 每个 token 的权重**严格相等**
      python make_random_text_gguf.py bag.gguf --pieces "风,月,山,水"
      python make_random_text_gguf.py lower.gguf --letters lower      # a~z
      python make_random_text_gguf.py upper.gguf --letters upper      # A~Z
      输出长度随机（EOS 也是等权选项之一），每步都在 N 个候选里等概率抽。

  模式 B · 整段 lines —— N 段文字**等概率**，抽中后逐字节复读
      python make_random_text_gguf.py text.gguf --lines
      每段的第一 token 在起点拿到完全相同的 logit（各 1/N），之后走确定性链表。

  模式 C · 定长链 chain —— 固定 L 位，每位在字符集里等概率（实验性，llama.cpp 跑不了）
      python make_random_text_gguf.py chain.gguf --chain 8 --digits 1-9
      原理：L+1 个正交状态向量，第 p 位用自己专属的 9 个 token id（字符相同、id 不同）。
      **llama.cpp 词表要求 token 字符串全局唯一**，72 个重复的"1"会在加载时
      GGML_ASSERT 崩溃（换成 token_type=UNUSED 也一样），所以这条路只能生成、不能推理。
      想要「定长随机串」请用模式 A + num_predict：见 多token随机串/说明.md。

  解剖任意 gguf：
      python make_random_text_gguf.py --inspect out.gguf

原理（1 层 llama 架构，attention / FFN 全部置 0 => 残差流 = 上一个 token 的 embedding）：

  模式 A：
    1. 词表里**所有** token 的 embedding 都是同一个向量 u（u 在前 N+1 维上取非零值）。
       于是隐藏状态与输入内容、长度、语言完全无关 —— 输入被彻底抹平。
    2. output 矩阵给 N 个候选 token 各一行 gain*e_i（i=1..N），给 EOS 一行 gain*e_0，
       其余行在前 N+1 维上全 0。
    3. RMSNorm 把 u 归一化后，这 N+1 个 logit **逐位相同**（不是近似相等），
       softmax 出来就是严格均匀的 1/(N+1)。"随机"来自采样器，模型只是把柱子摆成一样高。

  模式 B：
    1. 起点向量 u = e_1 + ... + e_N，N 段的首 token 各占一维 => logit 完全相等。
    2. 首 token 之后接一串随机单位向量（只活在 N+1 维之后的正交子空间里），
       每个向量唯一指向下一个 token，形成单向链表，跑到段尾指向 EOS。

输出是标准 GGUF v3，llama.cpp / Ollama / LM Studio 可直接加载。

量化说明：Q8_0/Q5_0/Q4_0 族要求张量行宽是 32 的倍数，K 系量化（Q2_K/Q4_K_M 等）要求 256，
默认 dim=256、ff=64 即满足全部档位。
"""

import argparse
import struct
import sys
from pathlib import Path

import numpy as np

# ============================================================================
# 配置区：想换内容，直接改这两个列表即可
# ============================================================================

# 模式 A（词袋）默认候选：每个元素 = 一个 token，权重完全相等
PIECES = list("风月山水花雪云雨松竹梅兰江河湖海天地星辰春秋冬夏")

# 模式 B（整段）默认候选：每个元素 = 一整段文字，被选中的概率完全相等
LINES = [
    "床前明月光，疑是地上霜。",
    "海上生明月，天涯共此时。",
    "大漠孤烟直，长河落日圆。",
    "落霞与孤鹜齐飞，秋水共长天一色。",
    "人生若只如初见，何事秋风悲画扇。",
    "山重水复疑无路，柳暗花明又一村。",
    "醉后不知天在水，满船清梦压星河。",
    "我寄愁心与明月，随君直到夜郎西。",
]

# ============================================================================
# GGUF 常量
# ============================================================================

GGUF_MAGIC = 0x46554747
GGUF_VERSION = 3
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1

T_U8, T_I8, T_U16, T_I16 = 0, 1, 2, 3
T_U32, T_I32, T_F32, T_BOOL, T_STR, T_ARR = 4, 5, 6, 7, 8, 9
T_U64, T_I64, T_F64 = 10, 11, 12
SCALAR_SIZE = {T_U8: 1, T_I8: 1, T_U16: 2, T_I16: 2, T_U32: 4, T_I32: 4,
               T_F32: 4, T_BOOL: 1, T_U64: 8, T_I64: 8, T_F64: 8}
ALIGNMENT = 32

# ------------------------------------------------------------ GPT-2 字节编码表


def bytes_to_unicode():
    bs = (list(range(ord("!"), ord("~") + 1))
          + list(range(ord("\u00a1"), ord("\u00ac") + 1))
          + list(range(ord("\u00ae"), ord("\u00ff") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


B2U = bytes_to_unicode()
U2B = {v: k for k, v in B2U.items()}
BYTE_TOKEN_STRS = [B2U[b] for b in range(256)]
SPECIALS = ["<unk>", "<s>", "</s>"]


def enc_tok(raw: bytes) -> str:
    """把一段字节变成 GGUF 词表里 gpt2 风格的 token 字符串。"""
    return "".join(B2U[b] for b in raw)


# ============================================================================
# 文本切块（模式 B 用）
# ============================================================================


def chunk_text(text, target=40, hard_max=96):
    step = max(1, min(target, hard_max))
    segs = []
    for ln in text.splitlines(keepends=True):
        if len(ln) <= step:
            segs.append(ln)
        else:
            segs += [ln[i:i + step] for i in range(0, len(ln), step)]
    chunks, buf = [], ""
    for s in segs:
        buf += s
        if len(buf) >= target:
            chunks.append(buf)
            buf = ""
    if buf:
        chunks.append(buf)
    return chunks


def merge_short(chunks):
    """把只有 1 个字节的块并进邻居，保证内容块永远不会和 256 个字节兜底 token 撞名。"""
    chunks = list(chunks)
    i = 0
    while i < len(chunks):
        if len(chunks[i].encode("utf-8")) < 2 and len(chunks) > 1:
            if i + 1 < len(chunks):
                chunks[i] = chunks[i] + chunks[i + 1]
                del chunks[i + 1]
            else:
                chunks[i - 1] = chunks[i - 1] + chunks[i]
                del chunks[i]
                i -= 1
            continue
        i += 1
    return chunks


def dedupe(chunks, used):
    """把与 used 冲突（或自身重复）的块向后/向前合并，保证全局每块唯一。"""
    chunks = list(chunks)
    while True:
        seen = set()
        bad = None
        for i, c in enumerate(chunks):
            if c in used or c in seen:
                bad = i
                break
            seen.add(c)
        if bad is None:
            return chunks
        i = bad
        if i + 1 < len(chunks):
            chunks[i] = chunks[i] + chunks[i + 1]
            del chunks[i + 1]
        elif i > 0:
            chunks[i - 1] = chunks[i - 1] + chunks[i]
            del chunks[i]
            i -= 1
        else:
            raise RuntimeError(
                "无法去重：这段内容只有一个块且与保留词冲突。"
                "请在内容里加几个字，或把它拆成两段。")


# ============================================================================
# GGUF 写出
# ============================================================================


def enc_string(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def enc_scalar(vtype, v):
    if vtype == T_U32:
        return struct.pack("<I", int(v))
    if vtype == T_I32:
        return struct.pack("<i", int(v))
    if vtype == T_F32:
        return struct.pack("<f", float(v))
    if vtype == T_BOOL:
        return struct.pack("<B", 1 if v else 0)
    if vtype == T_STR:
        return enc_string(v)
    raise ValueError(f"不支持的标量类型 {vtype}")


def enc_kv(key, vtype, value) -> bytes:
    blob = enc_string(key) + struct.pack("<I", vtype)
    if vtype == T_ARR:
        etype, vals = value
        blob += struct.pack("<I", etype) + struct.pack("<Q", len(vals))
        if etype == T_STR:
            for s in vals:
                blob += enc_string(s)
        else:
            for x in vals:
                blob += enc_scalar(etype, x)
    else:
        blob += enc_scalar(vtype, value)
    return blob


def write_gguf(path, kvs, tensors):
    """tensors: list of (name, np.ndarray, ggml_type)；dims 按 ggml 约定反序写入。"""
    buf = bytearray()
    buf += struct.pack("<I", GGUF_MAGIC)
    buf += struct.pack("<I", GGUF_VERSION)
    buf += struct.pack("<Q", len(tensors))
    buf += struct.pack("<Q", len(kvs))
    for k, t, v in kvs:
        buf += enc_kv(k, t, v)

    infos = bytearray()
    data_items = []
    cur = 0
    for name, arr, gtype in tensors:
        arr = np.ascontiguousarray(arr)
        raw = arr.astype(np.float16).tobytes() if gtype == GGML_TYPE_F16 else arr.astype(np.float32).tobytes()
        cur = (cur + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT
        infos += enc_string(name)
        dims = tuple(reversed(arr.shape))
        infos += struct.pack("<I", len(dims))
        for dd in dims:
            infos += struct.pack("<Q", dd)
        infos += struct.pack("<I", gtype)
        infos += struct.pack("<Q", cur)
        data_items.append((raw, cur))
        cur += len(raw)

    buf += infos
    pad = (-len(buf)) % ALIGNMENT
    buf += b"\x00" * pad
    data_start = len(buf)
    for raw, off in data_items:
        gap = (data_start + off) - len(buf)
        assert gap >= 0
        buf += b"\x00" * gap
        buf += raw
    Path(path).write_bytes(bytes(buf))


# ============================================================================
# GGUF 读取（自检 / --inspect 用）
# ============================================================================


def read_gguf(path):
    data = Path(path).read_bytes()
    pos = 0

    def take(n):
        nonlocal pos
        b = data[pos:pos + n]
        pos += n
        return b

    if struct.unpack("<I", take(4))[0] != GGUF_MAGIC:
        raise ValueError("不是 GGUF 文件")
    ver = struct.unpack("<I", take(4))[0]
    n_tensors = struct.unpack("<Q", take(8))[0]
    n_kv = struct.unpack("<Q", take(8))[0]

    def read_val(t):
        if t == T_U32:
            return struct.unpack("<I", take(4))[0]
        if t == T_I32:
            return struct.unpack("<i", take(4))[0]
        if t == T_F32:
            return struct.unpack("<f", take(4))[0]
        if t == T_BOOL:
            return take(1) != b"\x00"
        if t == T_STR:
            n = struct.unpack("<Q", take(8))[0]
            return take(n).decode("utf-8", errors="replace")
        if t == T_ARR:
            et = struct.unpack("<I", take(4))[0]
            cnt = struct.unpack("<Q", take(8))[0]
            return [read_val(et) for _ in range(cnt)]
        if t in SCALAR_SIZE:
            return take(SCALAR_SIZE[t])
        raise ValueError(f"未知类型 {t}")

    kvs = {}
    for _ in range(n_kv):
        n = struct.unpack("<Q", take(8))[0]
        key = take(n).decode("utf-8")
        vt = struct.unpack("<I", take(4))[0]
        kvs[key] = read_val(vt)

    infos = {}
    for _ in range(n_tensors):
        n = struct.unpack("<Q", take(8))[0]
        name = take(n).decode("utf-8")
        nd = struct.unpack("<I", take(4))[0]
        dims = [struct.unpack("<Q", take(8))[0] for _ in range(nd)]
        gt = struct.unpack("<I", take(4))[0]
        off = struct.unpack("<Q", take(8))[0]
        infos[name] = (dims, gt, off)

    align = kvs.get("general.alignment", ALIGNMENT)
    data_start = (pos + align - 1) // align * align

    def load(name):
        dims, gt, off = infos[name]
        shape = tuple(reversed(dims))
        cnt = 1
        for s in shape:
            cnt *= s
        if gt == GGML_TYPE_F32:
            a = np.frombuffer(data, dtype="<f4", count=cnt, offset=data_start + off)
        elif gt == GGML_TYPE_F16:
            a = np.frombuffer(data, dtype="<f2", count=cnt, offset=data_start + off)
        else:
            raise ValueError(f"暂不支持读取 ggml 类型 {gt}")
        return a.reshape(shape).astype(np.float32)

    return kvs, infos, load, ver


# ============================================================================
# 权重构造
# ============================================================================


def build_bag(piece_ids, vocab_size, dim, gain, eos_w, seed, single=False):
    """模式 A：所有 token 共享同一个 embedding，N 个候选 + EOS 的 logit 严格相等。

    single=True 时变成「掷一次就停」：候选之后接一个只有 EOS 拿正 logit 的状态，
    输出恒为 1 个 token（骰子模型的结构）。
    """
    n = len(piece_ids)
    if eos_w <= 0:
        raise ValueError("--eos-weight 必须 > 0")
    if n + 1 > dim:
        raise ValueError(f"候选 {n} 个放不进 dim={dim}，请加大 --dim")

    emb = np.zeros((vocab_size, dim), dtype=np.float32)
    out = np.zeros((vocab_size, dim), dtype=np.float32)

    rng = np.random.default_rng(seed)
    noise = 0.5 * rng.standard_normal((vocab_size, dim)).astype(np.float32)
    noise[:, :n + 1] = 0.0       # 其余 token 的 logit 恒为 0
    out[:] = noise

    u = np.zeros(dim, dtype=np.float32)
    u[1:n + 1] = 1.0             # 第 1..n 维给 n 个候选
    if not single:
        u[0] = float(eos_w)      # 第 0 维留给 EOS，与候选等权
        emb[:] = u
        out[2, 0] = gain
    else:
        w_stop = rng.standard_normal(dim).astype(np.float32)
        w_stop[:n + 1] = 0.0
        w_stop /= np.linalg.norm(w_stop)
        emb[:] = u
        for tid in piece_ids:
            emb[tid] = w_stop    # 吐完一个候选就只能吐 EOS
        out[2] = gain * w_stop

    for i, tid in enumerate(piece_ids):
        out[tid, 1 + i] = gain
    return emb, out, u


def build_lines(texts, dim, gain, seed, target, hard_max):
    """模式 B：N 段文字等概率入口，选中后按链表逐字节复现。"""
    n = len(texts)
    if n < 1:
        raise ValueError("至少要有一段文字")
    if n + 1 >= dim:
        raise ValueError(f"段落 {n} 段放不进 dim={dim}，请加大 --dim")

    used = set(SPECIALS) | set(BYTE_TOKEN_STRS)
    chunks_per_text = []
    for t in texts:
        if len(t.encode("utf-8")) < 2:
            raise RuntimeError(f"段落太短（<2 字节）：{t!r}，无法与字节兜底 token 区分")
        ch = chunk_text(t, target, hard_max)
        ch = merge_short(ch)
        ch = dedupe(ch, used)
        for c in ch:
            used.add(c)
        chunks_per_text.append(ch)

    # 词表 = 特殊 3 + 256 字节 + 多字节内容块（单字节块复用字节 token）
    extra_tokens = []
    token_of = {}

    def tok_id(chunk: str) -> int:
        raw = chunk.encode("utf-8")
        if len(raw) == 1:
            return 3 + raw[0]
        if chunk not in token_of:
            token_of[chunk] = len(SPECIALS) + 256 + len(extra_tokens)
            extra_tokens.append(enc_tok(raw))
        return token_of[chunk]

    chunk_ids_per_text = [[tok_id(c) for c in ch] for ch in chunks_per_text]
    vocab_size = len(SPECIALS) + 256 + len(extra_tokens)

    emb = np.zeros((vocab_size, dim), dtype=np.float32)
    out = np.zeros((vocab_size, dim), dtype=np.float32)

    u_start = np.zeros(dim, dtype=np.float32)
    u_start[1:n + 1] = 1.0
    emb[:] = u_start

    rng = np.random.default_rng(seed)

    def rand_state():
        v = rng.standard_normal(dim).astype(np.float32)
        v[:n + 1] = 0.0
        norm = np.linalg.norm(v)
        if norm < 1e-6:
            raise RuntimeError("剩余维度不够，请加大 --dim")
        return (v / norm).astype(np.float32)

    w_eos = rand_state()

    noise = 0.5 * rng.standard_normal((vocab_size, dim)).astype(np.float32)
    noise[:, :n + 1] = 0.0
    out[:] += noise
    out[2] = gain * w_eos

    for i, ids in enumerate(chunk_ids_per_text):
        out[ids[0]][1 + i] += gain          # 段首：专属一维，等权
        for j in range(len(ids)):
            nxt = rand_state() if j + 1 < len(ids) else w_eos
            emb[ids[j]] = nxt
            if j > 0:
                out[ids[j]] += gain * state
            state = nxt

    return emb, out, chunk_ids_per_text, extra_tokens, vocab_size


def build_chain(digits, length, dim, gain, seed):
    """模式 C：固定长度 L 的随机串，每个字符都独立均匀。

    空层让隐藏状态等于「上一个 token 的 embedding」，所以只要给每个位置 p 配一套
    专属的候选 token（字符相同、id 不同），「上一步吐了哪个数字」就能唯一决定
    「现在轮到第几位」。状态向量取 L+1 个严格正交的单位向量：

        W[0]  起点（任何非候选 token 之后都回到这里）
        W[p]  第 p 位要选的时候
        W[L]  第 L 位吐完，只剩 EOS 拿分

    out[t] = gain * W[p] 让第 p 位的 9 个候选拿到**同一条**输出行，logit 逐位相等；
    W 正交保证其它 token（含 EOS）在这一步的 logit 恰好是 0。
    """
    n, L = len(digits), int(length)
    if L < 1:
        raise ValueError("--chain 至少为 1")
    if L + 1 > dim:
        raise ValueError(f"长度 {L} 需要 {L + 1} 个正交状态，dim={dim} 不够")

    rng = np.random.default_rng(seed)
    a = rng.standard_normal((L + 1, dim)).astype(np.float32)
    q, _ = np.linalg.qr(a.T)                       # dim x (L+1)，列正交
    W = (q.T * np.sqrt(dim)).astype(np.float32)    # 每行 rms=1，过 RMSNorm 不变形

    extra, per_pos_ids = [], []
    base = len(SPECIALS) + 256
    for p in range(L):
        ids_p = []
        for ch in digits:
            ids_p.append(base + len(extra))
            extra.append(enc_tok(ch.encode("utf-8")))
        per_pos_ids.append(ids_p)

    vocab_size = len(SPECIALS) + 256 + len(extra)
    emb = np.zeros((vocab_size, dim), dtype=np.float32)
    out = np.zeros((vocab_size, dim), dtype=np.float32)

    noise = 0.5 * rng.standard_normal((vocab_size, dim)).astype(np.float32)
    noise -= (noise @ q) @ q.T      # 用正交基投影，噪声完全落到状态空间之外
    out[:] = noise

    scale = gain / dim              # 配合 rms=1 的状态向量，候选 logit 恰好等于 gain
    emb[:] = W[0]                   # 任何输入 token 之后都是「第 0 位」
    for p in range(L):
        for tid in per_pos_ids[p]:
            emb[tid] = W[p + 1] if p + 1 < L else W[L]
            out[tid] = scale * W[p]     # 九个候选共用一行 -> logit 逐位相等
    out[2] = scale * W[L]           # EOS 只在最后一个状态拿分

    return emb, out, per_pos_ids, extra, vocab_size


# ============================================================================
# 自测：在 logit 层面完整跑一遍
# ============================================================================


def _step(emb, out, norm, eps, tid):
    x = emb[tid]
    h = x / np.sqrt(np.mean(x * x) + eps) * norm
    logits = out @ h
    return logits


def selftest_bag(path, piece_ids, eos_w, single=False):
    kvs, infos, load, _ = read_gguf(path)
    tokens = kvs["tokenizer.ggml.tokens"]
    eos = kvs["tokenizer.ggml.eos_token_id"]
    emb = load("token_embd.weight")
    out = load("output.weight")
    norm = load("output_norm.weight")
    eps = kvs["llama.attention.layer_norm_rms_epsilon"]

    # 1. embedding 状态必须只有两种（single 模式）或一种（多 token 模式）
    if single:
        pset = set(piece_ids)
        others = [i for i in range(len(tokens)) if i not in pset]
        same_emb = (np.all(emb[others] == emb[others[0]])
                    and np.all(emb[list(piece_ids)] == emb[piece_ids[0]]))
    else:
        same_emb = np.all(emb == emb[0])

    # 2. 候选（+EOS）的 logit 必须逐位相同
    logits = _step(emb, out, norm, eps, 1)  # 从 BOS 起算
    tiny_eos = (not single) and eos_w < 1e-3   # EOS 被压到近 0：按「只投候选」校验
    cands = list(piece_ids) + ([] if (single or tiny_eos) else [eos])
    vals = logits[cands]
    exact = float(vals.max() - vals.min())
    rest = np.delete(logits, cands)
    margin = float(vals.min() - rest.max())

    n_pieces = len(piece_ids)
    if single:
        print(f"[自测] 非候选 embedding 全等、候选之间也全等: {'OK' if same_emb else 'FAIL'}")
    else:
        print(f"[自测] 所有 token embedding 完全一致: {'OK' if same_emb else 'FAIL'}")
    print(f"[自测] {len(cands)} 个选项 logit 极差: {exact:.6f}（0 表示逐位相等）{'  OK' if exact == 0 else '  FAIL'}")
    print(f"[自测] 与其余 {len(rest)} 个 token 的最小间隔: {margin:.2f} {'OK' if margin > 20 else 'FAIL'}")
    if single:
        lg2 = _step(emb, out, norm, eps, piece_ids[0])
        stop_ok = int(np.argmax(lg2)) == eos
        print(f"[自测] 掷完一次立刻 EOS: {'OK' if stop_ok else 'FAIL'}")
        print(f"[自测] 每个候选概率: 1/{len(cands)} = {100.0/len(cands):.2f}%（输出恒为 1 个 token）")
        return same_emb and exact == 0 and margin > 20 and stop_ok
    print(f"[自测] 每个候选概率: 1/{len(cands)} = {100.0/len(cands):.2f}%"
          f"（eos_weight={eos_w}，EOS 概率 {100.0*eos_w/ (n_pieces + eos_w):.2f}%）")
    if tiny_eos:
        print("[自测] EOS 权重已压至近 0：模型自己不会停，长度交给 num_predict 截断")
    return same_emb and exact == 0 and margin > 20


def selftest_chain(path, per_pos_ids, length):
    """沿链表走一遍：每一步候选是否严格等权、EOS 是否只在最后出现。"""
    kvs, infos, load, _ = read_gguf(path)
    eos = kvs["tokenizer.ggml.eos_token_id"]
    emb = load("token_embd.weight")
    out = load("output.weight")
    norm = load("output_norm.weight")
    eps = kvs["llama.attention.layer_norm_rms_epsilon"]

    state = 1                      # 从 BOS 开始：BOS 的 embedding = 起点状态
    worst_spread, worst_margin, early_stop = 0.0, 1e9, 0
    for p in range(length):
        lg = _step(emb, out, norm, eps, state)
        cand = per_pos_ids[p]
        vals = lg[cand]
        spread = float(vals.max() - vals.min())
        rest = np.delete(lg, list(cand) + [eos])
        margin = float(vals.min() - rest.max())
        if float(lg[eos]) >= float(vals.min()):
            early_stop += 1
        worst_spread = max(worst_spread, spread)
        worst_margin = min(worst_margin, margin)
        print(f"[自测] 第 {p + 1} 位：{len(cand)} 个候选 logit 极差 {spread:.6f}，"
              f"与其它 token 间隔 {margin:.3f}，EOS {float(lg[eos]):.2f}")
        state = cand[0]            # 九个候选状态相同，随便挑一个往下走

    lg = _step(emb, out, norm, eps, state)
    stop_ok = int(np.argmax(lg)) == eos
    print(f"[自测] 吐满 {length} 位后立刻 EOS: {'OK' if stop_ok else 'FAIL'}"
          f"（EOS {float(lg[eos]):.2f} / 最高候选 {float(lg[per_pos_ids[-1]].max()):.2f}）")
    print(f"[自测] 每一步候选 logit 极差最大 {worst_spread:.6f}（0 表示逐位相等）")
    print(f"[自测] 每一步与其它 token 的最小间隔 {worst_margin:.3f}")
    print(f"[自测] 提前出现的 EOS 次数 {early_stop}（应为 0）")
    return worst_spread == 0 and worst_margin > 20 and stop_ok and early_stop == 0


def selftest_lines(path, texts, chunk_ids_per_text):
    kvs, infos, load, _ = read_gguf(path)
    tokens = kvs["tokenizer.ggml.tokens"]
    eos = kvs["tokenizer.ggml.eos_token_id"]
    bos = kvs["tokenizer.ggml.bos_token_id"]
    emb = load("token_embd.weight")
    out = load("output.weight")
    norm = load("output_norm.weight")
    eps = kvs["llama.attention.layer_norm_rms_epsilon"]

    def detok(ids):
        raw = bytearray()
        for i in ids:
            for ch in tokens[i]:
                raw.append(U2B[ch])
        return bytes(raw)

    # 起点等权检查
    logits = _step(emb, out, norm, eps, bos)
    entries = [ids[0] for ids in chunk_ids_per_text]
    v = logits[entries]
    exact = float(v.max() - v.min())
    rest = np.delete(logits, entries)
    margin = float(v.min() - rest.max())
    print(f"[自测] 起点 {len(entries)} 个入口 logit 极差: {exact:.6f} {'OK' if exact == 0 else 'FAIL'}"
          f"，最小间隔 {margin:.2f}")

    ok = exact == 0 and margin > 20
    starts = [("BOS", bos), ("UNK", 0), ("byte '~'", 3 + ord("~")), ("byte 0xFF", 3 + 255)]
    for name, s in starts:
        tid = s
        ids = []
        gaps = []
        first = True
        while True:
            lg = _step(emb, out, norm, eps, tid)
            order = np.argsort(lg)
            if not first:                      # 第一步是「掷骰子」，本来就该并列，不计间隔
                gaps.append(float(lg[order[-1]] - lg[order[-2]]))
            first = False
            tid = int(order[-1])
            if tid == eos:
                break
            ids.append(tid)
        got = detok(ids)
        match = [i for i, t in enumerate(texts) if got == t.encode("utf-8")]
        good = bool(match)
        ok &= good
        print(f"[自测] 起点 {name:<9} 链长 {len(ids):>3} token  最小间隔 {min(gaps) if gaps else 0:>7.2f}  "
              f"命中第 {match[0] if good else '-'} 段 {'OK' if good else 'FAIL'}")
        if not good:
            print(f"        得到 {got[:60]!r}")
    return ok


# ============================================================================
# inspect
# ============================================================================


def inspect(path):
    kvs, infos, _, ver = read_gguf(path)
    print(f"== GGUF v{ver}  {path}")
    print(f"文件 {Path(path).stat().st_size:,} 字节, 张量 {len(infos)} 个, 元数据 {len(kvs)} 条")
    for k in sorted(kvs):
        v = kvs[k]
        show = f"[{len(v)} 项] " + repr(v[:3])[:60] if isinstance(v, list) else repr(v)[:90]
        print(f"  {k} = {show}")
    print("-- 张量 --")
    for name in sorted(infos):
        dims, gt, off = infos[name]
        print(f"  {name:<28} {gt_name(gt):<5} dims={dims} offset={off}")


def gt_name(gt):
    return {0: "F32", 1: "F16"}.get(gt, f"type{gt}")


# ============================================================================
# main
# ============================================================================


def parse_digits(spec: str):
    """解析 --digits：支持 "1-9"、"0-9" 或 "1,2,3" 两种写法。"""
    spec = spec.strip()
    if len(spec) == 3 and spec[1] == "-":
        a, b = ord(spec[0]), ord(spec[2])
        if b < a:
            raise SystemExit(f"--digits 范围写反了：{spec}")
        return [chr(c) for c in range(a, b + 1)]
    return [x.strip() for x in spec.split(",") if x.strip()]


def main():
    ap = argparse.ArgumentParser(description="零训练手搓「多 token 随机生成器」GGUF")
    ap.add_argument("output", nargs="?", help="输出 .gguf")
    ap.add_argument("--pieces", help="模式 A：候选 token，逗号分隔，如 \"风,月,山,水\"")
    ap.add_argument("--pieces-file", help="模式 A：每行一个候选 token")
    ap.add_argument("--letters", choices=["lower", "upper", "both"], help="模式 A：26 个字母")
    ap.add_argument("--lines", action="store_true", help="模式 B：用本文件顶部的 LINES")
    ap.add_argument("--lines-file", help="模式 B：每行一段文字")
    ap.add_argument("--dim", type=int, default=256, help="嵌入维度，默认 256")
    ap.add_argument("--ff", type=int, default=64, help="FFN 维度，默认 64")
    ap.add_argument("--gain", type=float, default=32.0, help="输出增益，默认 32")
    ap.add_argument("--eos-weight", type=float, default=1.0,
                    help="模式 A 里 EOS 的相对权重，默认 1.0（与候选 token 完全等权）")
    ap.add_argument("--single", action="store_true",
                    help="模式 A 只掷一次：输出恒为 1 个 token（骰子模型结构）")
    ap.add_argument("--chain", type=int, metavar="LEN",
                    help="模式 C：输出固定 LEN 个字符，每位独立均匀")
    ap.add_argument("--digits", default="1-9",
                    help="模式 C 的字符集，如 1-9 / 0-9 / 1,2,3（默认 1-9）")
    ap.add_argument("--extra-type", type=int, default=1,
                    help="模式 C 新增 token 的 token_type（1 普通 / 5 未使用），用于避开重复字符串断言")
    ap.add_argument("--target", type=int, default=40, help="模式 B 切块目标长度")
    ap.add_argument("--hard-max", type=int, default=96, help="模式 B 单块最大长度")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--name", help="模型名（写进 general.name）")
    ap.add_argument("--inspect", metavar="GGUF")
    args = ap.parse_args()

    if args.inspect:
        inspect(args.inspect)
        return
    if not args.output:
        ap.error("需要输出文件名（或用 --inspect）")

    # ---------- 判定模式 ----------
    mode = "bag"
    texts = None
    pieces = None
    digits = None

    if args.chain:
        mode = "chain"
        digits = parse_digits(args.digits)
        if len(digits) < 2:
            ap.error("模式 C 至少需要 2 个候选字符")
        if len(set(digits)) != len(digits):
            ap.error("模式 C 的字符集有重复")
        if any(len(ch.encode("utf-8")) != 1 for ch in digits):
            ap.error("模式 C 目前只支持单字节字符")
    elif args.lines or args.lines_file:
        mode = "lines"
        if args.lines_file:
            texts = [ln.rstrip("\n") for ln in Path(args.lines_file).read_text(encoding="utf-8").splitlines()
                     if ln.strip()]
        else:
            texts = list(LINES)
        if len(texts) < 2:
            ap.error("模式 B 至少需要 2 段文字")
        if len(set(texts)) != len(texts):
            ap.error("模式 B 的段落有重复，请先改成互不相同")
    elif args.letters:
        import string
        if args.letters == "lower":
            pieces = list(string.ascii_lowercase)
        elif args.letters == "upper":
            pieces = list(string.ascii_uppercase)
        else:
            pieces = list(string.ascii_lowercase) + list(string.ascii_uppercase)
    elif args.pieces:
        pieces = [p for p in args.pieces.split(",") if p != ""]
    elif args.pieces_file:
        pieces = [ln.rstrip("\n") for ln in Path(args.pieces_file).read_text(encoding="utf-8").splitlines()
                  if ln.strip()]
    else:
        pieces = list(PIECES)

    d, n_ff = args.dim, args.ff

    # ---------- 构造 ----------
    if mode == "bag":
        if len(set(pieces)) != len(pieces):
            ap.error("候选 token 有重复，每个 token 必须唯一")
        ids = []
        extra = []
        base = len(SPECIALS) + 256
        for p in pieces:
            raw = p.encode("utf-8")
            if len(raw) == 1:
                ids.append(3 + raw[0])          # 复用字节兜底 token
            else:
                ids.append(base + len(extra))
                extra.append(enc_tok(raw))
        tokens = SPECIALS + BYTE_TOKEN_STRS + extra
        types = [2, 3, 3] + [1] * 256 + [1] * len(extra)
        emb, out, _ = build_bag(ids, len(tokens), d, args.gain, args.eos_weight, args.seed,
                                single=args.single)
        name = args.name or f"RandomText-bag{len(pieces)}"
        desc = (f"Handcrafted zero-training toy model: emits a random-length string of tokens, "
                f"each of the {len(pieces)} candidate tokens (and EOS) carrying an EXACTLY identical "
                f"logit / probability. The output is statistically independent of the input.")
    elif mode == "chain":
        emb, out, per_pos_ids, extra, vocab_size = build_chain(
            digits, args.chain, d, args.gain, args.seed)
        tokens = SPECIALS + BYTE_TOKEN_STRS + extra
        types = [2, 3, 3] + [1] * 256 + [args.extra_type] * len(extra)
        assert len(tokens) == vocab_size
        name = args.name or f"RandomChain{args.chain}x{len(digits)}"
        desc = (f"Handcrafted zero-training toy model: emits exactly {args.chain} random characters, "
                f"each drawn uniformly from {len(digits)} candidates at every position, and stops. "
                f"The output is statistically independent of the input and of the context.")
    else:
        emb, out, chunk_ids_per_text, extra, vocab_size = build_lines(
            texts, d, args.gain, args.seed, args.target, args.hard_max)
        tokens = SPECIALS + BYTE_TOKEN_STRS + extra
        types = [2, 3, 3] + [1] * 256 + [1] * len(extra)
        assert len(tokens) == vocab_size
        name = args.name or f"RandomText-lines{len(texts)}"
        desc = (f"Handcrafted zero-training toy model: picks one of {len(texts)} fixed passages with "
                f"exactly equal probability (1/{len(texts)}), then recites it byte for byte. "
                f"The choice is statistically independent of the input.")
    v = len(tokens)
    zero_dd = np.zeros((d, d), np.float32)
    tensors = [
        ("token_embd.weight", emb, GGML_TYPE_F16),
        ("output.weight", out, GGML_TYPE_F16),
        ("output_norm.weight", np.ones(d, np.float32), GGML_TYPE_F32),
        ("blk.0.attn_norm.weight", np.ones(d, np.float32), GGML_TYPE_F32),
        ("blk.0.ffn_norm.weight", np.ones(d, np.float32), GGML_TYPE_F32),
        ("blk.0.attn_q.weight", zero_dd, GGML_TYPE_F16),
        ("blk.0.attn_k.weight", zero_dd, GGML_TYPE_F16),
        ("blk.0.attn_v.weight", zero_dd, GGML_TYPE_F16),
        ("blk.0.attn_output.weight", zero_dd, GGML_TYPE_F16),
        ("blk.0.ffn_gate.weight", np.zeros((n_ff, d), np.float32), GGML_TYPE_F16),
        ("blk.0.ffn_down.weight", np.zeros((d, n_ff), np.float32), GGML_TYPE_F16),
        ("blk.0.ffn_up.weight", np.zeros((n_ff, d), np.float32), GGML_TYPE_F16),
    ]

    kvs = [
        ("general.architecture", T_STR, "llama"),
        ("general.name", T_STR, name),
        ("general.description", T_STR, desc),
        ("general.file_type", T_U32, 1),
        ("general.alignment", T_U32, ALIGNMENT),
        ("llama.context_length", T_U32, 8192),
        ("llama.embedding_length", T_U32, d),
        ("llama.block_count", T_U32, 1),
        ("llama.feed_forward_length", T_U32, n_ff),
        ("llama.attention.head_count", T_U32, 1),
        ("llama.attention.head_count_kv", T_U32, 1),
        ("llama.attention.key_length", T_U32, d),
        ("llama.attention.value_length", T_U32, d),
        ("llama.attention.layer_norm_rms_epsilon", T_F32, 1e-5),
        ("llama.rope.dimension_count", T_U32, d),
        ("llama.rope.freq_base", T_F32, 10000.0),
        ("llama.vocab_size", T_U32, v),
        ("llama.tie_word_embeddings", T_BOOL, False),
        ("tokenizer.ggml.model", T_STR, "gpt2"),
        ("tokenizer.ggml.tokens", T_ARR, (T_STR, tokens)),
        ("tokenizer.ggml.token_type", T_ARR, (T_I32, types)),
        ("tokenizer.ggml.merges", T_ARR, (T_STR, [])),
        ("tokenizer.ggml.bos_token_id", T_U32, 1),
        ("tokenizer.ggml.eos_token_id", T_U32, 2),
        ("tokenizer.ggml.unknown_token_id", T_U32, 0),
        ("tokenizer.ggml.add_bos_token", T_BOOL, True),
        ("tokenizer.ggml.add_eos_token", T_BOOL, False),
        ("tokenizer.chat_template", T_STR, "{{ bos_token }}"),
    ]

    write_gguf(args.output, kvs, tensors)

    params = v * d * 2 + 4 * d * d + 3 * n_ff * d + 3 * d
    size = Path(args.output).stat().st_size
    print(f"[生成] 模式 {mode} | 词表 {v} = 特殊 3 + 字节 {256} + 内容 {len(tokens) - 259}")
    if mode == "bag":
        if args.single:
            print(f"[生成] 候选 {len(pieces)} 个，各 1/{len(pieces)}，输出恒为 1 个 token")
        else:
            print(f"[生成] 候选 {len(pieces)} 个，每个概率 1/{len(pieces) + 1}（含 EOS 停）")
    elif mode == "chain":
        print(f"[生成] 固定 {args.chain} 位，每位 {len(digits)} 选 1（均为 1/{len(digits)}），"
              f"共 {len(digits) * args.chain} 个候选 token")
    else:
        print(f"[生成] 段落 {len(texts)} 段，每段概率 1/{len(texts)}，共 "
              f"{sum(len(x) for x in chunk_ids_per_text)} 个链表节点")
    print(f"[生成] 参数 {params:,} 个，文件 {size:,} 字节 -> {args.output}")

    if mode == "bag":
        ok = selftest_bag(args.output, ids, args.eos_weight, single=args.single)
    elif mode == "chain":
        ok = selftest_chain(args.output, per_pos_ids, args.chain)
    else:
        ok = selftest_lines(args.output, texts, chunk_ids_per_text)
    print(f"[结论] {'全部通过' if ok else '存在失败项'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
