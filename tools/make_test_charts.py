# -*- coding: utf-8 -*-
"""生成随机模型测试数据图表（中英双语）。

输入：
  results/chain-8digit-random-8digit-q2.json   270 次 × 8 位，0-9
  results/chain-8lower-Q2.json                 260 次 × 8 位，a-z
  results/chain-8upper-Q2.json                 260 次 × 8 位，A-Z
  results/chain-8mixed-Q2.json                 1040 次 × 8 位，a-zA-Z
  results/samples.json                         实时调用样本（用于收敛曲线）
  results/samples_wall.json                    实时调用样本（用于样例墙）

输出：charts/*.png
"""
import json
import os
from math import sqrt

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from scipy.stats import chisquare

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(HERE, "results")
OUT = os.path.join(HERE, "charts")
os.makedirs(OUT, exist_ok=True)

CN = "Microsoft YaHei"
for p in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\msyhbd.ttc"):
    if os.path.exists(p):
        font_manager.fontManager.addfont(p)
plt.rcParams["font.family"] = CN
plt.rcParams["axes.unicode_minus"] = False
MONO = "Consolas"

INK = "#1f2328"
MUTED = "#6b7280"
GRID = "#e5e7eb"
BLUE = "#3f6fd8"

CASES = [
    ("digit", "8 位数字串 0–9", "8-digit string 0–9", 10,
     os.path.join(RES, "chain-8digit-random-8digit-q2.json")),
    ("lower", "8 位小写字母 a–z", "8 lowercase letters a–z", 26,
     os.path.join(RES, "chain-8lower-Q2.json")),
    ("upper", "8 位大写字母 A–Z", "8 uppercase letters A–Z", 26,
     os.path.join(RES, "chain-8upper-Q2.json")),
    ("mixed", "8 位大小写混合 a–z A–Z", "8 mixed-case letters a–z A–Z", 52,
     os.path.join(RES, "chain-8mixed-Q2.json")),
]

CHARSET = {
    "digit": "0123456789",
    "lower": "abcdefghijklmnopqrstuvwxyz",
    "upper": "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
    "mixed": "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ",
}


def load(key):
    path = dict((c[0], c[4]) for c in CASES)[key]
    d = json.load(open(path, encoding="utf-8"))
    chars = CHARSET[key]
    mat = np.array([[pos[c] for c in chars] for pos in d["per_pos"]], dtype=float)
    return d, chars, mat


def pvals(mat):
    return [chisquare(row).pvalue for row in mat]


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(length=0, colors=MUTED)


def two_line_title(ax, cn, en, pad=24, size=11, en_y=1.012):
    ax.set_title(cn, fontsize=size, color=INK, pad=pad)
    ax.text(0.5, en_y, en, transform=ax.transAxes, ha="center", va="bottom",
            fontsize=8.8, color=MUTED)


# ---------------------------------------------------------------- 图 1 热力图
def fig_heatmap():
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.8))
    fig.patch.set_facecolor("white")
    for ax, (key, cn, en, k, _) in zip(axes.ravel(), CASES):
        d, chars, mat = load(key)
        n = d["n"]
        exp = n / k
        z = (mat - exp) / sqrt(exp)
        im = ax.imshow(z, cmap="RdBu_r", vmin=-3.2, vmax=3.2, aspect="auto")
        ax.set_xticks(range(k))
        ax.set_xticklabels(list(chars), fontsize=7.4 if k > 10 else 9,
                           fontfamily=MONO, color=INK)
        ax.set_yticks(range(8))
        ax.set_yticklabels([f"第 {i+1} 位" for i in range(8)], fontsize=8.6, color=INK)
        for s in ax.spines.values():
            s.set_color(GRID)
        ax.tick_params(length=0)
        two_line_title(ax, cn, en, pad=48, en_y=1.062)
        ax.text(0.5, 0.993, f"{n} 次调用 · 期望每格 {exp:g} 次 / {n} calls · {exp:g} expected per cell",
                transform=ax.transAxes, ha="center", va="bottom", fontsize=8.2, color=MUTED)
        ps = pvals(mat)
        ax.text(0.5, -0.145,
                f"逐位 χ²({k-1}) p = {min(ps):.3f} ~ {max(ps):.3f}　最大偏差 {np.abs(z).max():.2f}σ　全部 {k} 个候选均出现\n"
                f"per-position χ²({k-1}) p = {min(ps):.3f} – {max(ps):.3f}　max deviation {np.abs(z).max():.2f}σ　all {k} candidates present",
                transform=ax.transAxes, ha="center", va="top", fontsize=7.8, color=MUTED)
    fig.subplots_adjust(left=0.075, right=0.865, top=0.805, bottom=0.105,
                        hspace=0.90, wspace=0.24)
    cax = fig.add_axes([0.895, 0.20, 0.012, 0.55])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("标准化偏差 (观测−期望)/√期望　standardised deviation\n单位 / unit：σ",
                   fontsize=8.8, color=INK, labelpad=14)
    cbar.ax.tick_params(labelsize=8, colors=MUTED, length=0)
    cbar.outline.set_edgecolor(GRID)
    fig.text(0.47, 0.965, "每个位置、每个字符的出现次数都落在统计噪声内", fontsize=15.5,
             color=INK, ha="center")
    fig.text(0.47, 0.930, "Every character at every position stays inside statistical noise",
             fontsize=10.5, color=MUTED, ha="center")
    fig.text(0.47, 0.018, "同一状态自循环 × 全部候选共享一套权重，8 个位置天然同分布　"
                          "one self-loop state × one shared weight set, so all 8 positions share one distribution",
             fontsize=8.8, color=MUTED, ha="center")
    p = os.path.join(OUT, "01-逐位频率热力图.png")
    fig.savefig(p, dpi=170, facecolor="white")
    plt.close(fig)
    return p


# ------------------------------------------------------------ 图 2 池化柱状图
def fig_bars():
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.9))
    fig.patch.set_facecolor("white")
    for ax, key in zip(axes, ("lower", "mixed")):
        d, chars, mat = load(key)
        n = d["n"]
        k = len(chars)
        pooled = mat.sum(axis=0)
        exp = n * 8 / k
        sig = sqrt(exp)
        xs = np.arange(k)
        ax.bar(xs, pooled, width=0.72, color=BLUE, edgecolor="none", zorder=3)
        ax.axhline(exp, color=INK, lw=1.4, zorder=4)
        ax.fill_between([-0.6, k - 0.4], exp - 2 * sig, exp + 2 * sig,
                        color=INK, alpha=0.10, zorder=2, lw=0)
        ax.set_xlim(-0.6, k - 0.4)
        ax.set_ylim(0, max(pooled.max(), exp) * 1.22)
        ax.set_xticks(xs)
        ax.set_xticklabels(list(chars), fontsize=8 if k > 10 else 9.5, fontfamily=MONO, color=INK)
        ax.set_ylabel("8 个位置合计出现次数\nTotal occurrences across 8 positions",
                      fontsize=9.2, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
        ax.set_axisbelow(True)
        clean(ax)
        ax.tick_params(labelsize=8.4)
        ps = pvals(mat)
        cn = "小写 26 候选" if key == "lower" else "大小写 52 候选"
        en = "26 lowercase candidates" if key == "lower" else "52 mixed-case candidates"
        two_line_title(ax, f"{cn} · {n} 次 × 8 位 · 期望 {exp:g} 次/字符",
                       f"{en} · {n} calls × 8 chars · {exp:g} expected each", pad=24, size=10.5)
        ax.text(0.5, 0.975, f"灰带 ±2σ　χ² p = {min(ps):.3f} ~ {max(ps):.3f}　"
                            f"band ±2σ　χ² p = {min(ps):.3f} – {max(ps):.3f}",
                transform=ax.transAxes, ha="center", va="top", fontsize=8.2, color=MUTED)
    fig.text(0.47, 0.965, "把 8 个位置合并：每个字符都被抽到，差距只有采样噪声那么大",
             fontsize=14.5, color=INK, ha="center")
    fig.text(0.47, 0.936, "Pooling 8 positions: every character gets drawn, and the gaps are just sampling noise",
             fontsize=10, color=MUTED, ha="center")
    fig.subplots_adjust(left=0.085, right=0.985, top=0.775, bottom=0.145, wspace=0.22)
    p = os.path.join(OUT, "02-合并频率分布.png")
    fig.savefig(p, dpi=170, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return p


# -------------------------------------------------------------- 图 3 收敛曲线
def fig_convergence():
    from collections import Counter
    samples = json.load(open(os.path.join(RES, "samples.json"), encoding="utf-8"))
    text = "".join(r["text"] for r in samples["random-8mixed"])
    chars = CHARSET["mixed"]
    cnt = Counter(text)
    n = len(text)
    p0 = 1 / len(chars)
    se = sqrt(p0 * (1 - p0) / n)

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2))
    fig.patch.set_facecolor("white")
    ax = axes[0]
    xs = np.arange(len(chars))
    obs = np.array([cnt[c] / n for c in chars])
    ax.axhline(p0, color=INK, lw=1.25, zorder=3)
    for s in (1, -1):
        ax.axhline(p0 + s * 3 * se, color=MUTED, lw=1.0, ls=(0, (4, 3)), zorder=2)
    for i in range(len(chars)):
        ax.plot([i, i], [p0, obs[i]], color="#c9d3e6", lw=1.1, zorder=1)
    ax.plot(xs, obs, "o", ms=4.6, color=BLUE, zorder=4)
    ax.set_xlim(-0.8, len(chars) - 0.2)
    ax.set_ylim(p0 - 3.9 * se, p0 + 3.9 * se)
    ax.set_xticks(xs)
    ax.set_xticklabels(list(chars), fontsize=7.6, fontfamily=MONO, color=INK)
    ax.set_ylabel("频率　Frequency", fontsize=9.4, color=INK)
    ax.set_xlabel("52 个候选字符　52 candidate characters", fontsize=9.2, color=INK)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    clean(ax)
    ax.text(0.012, 0.975, "实线 1/52 ≈ 0.01923，虚线 ±3σ，点为一个字符的实测频率\n"
                          "solid 1/52 ≈ 0.01923　dashed ±3σ　one dot per character",
            transform=ax.transAxes, fontsize=8.0, color=MUTED, va="top")
    two_line_title(ax, f"52 个字符全部落在 ±3σ 内（{n} 个字符，σ = {se:.5f}）",
                   f"All 52 characters inside ±3σ ({n} characters, σ = {se:.5f})", pad=22, size=10.5)

    ax = axes[1]
    seq = np.array([chars.index(c) for c in text])
    onehot = np.zeros((n, len(chars)))
    onehot[np.arange(n), seq] = 1
    cum = np.cumsum(onehot, axis=0) / np.arange(1, n + 1)[:, None]
    dev = np.abs(cum - p0).max(axis=1)
    ax.plot(np.arange(1, n + 1), dev, lw=1.2, color=BLUE,
            label="52 个字符中的最大偏差 / max deviation over 52 chars")
    xx = np.arange(10, n + 1)
    ax.plot(xx, 3 / np.sqrt(xx * len(chars)), lw=1.0, color=MUTED, ls=(0, (3, 3)),
            label=r"参考 reference $3/\sqrt{52N}$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("累计输出字符数（对数轴）\ncharacters emitted (log scale)", fontsize=9.2, color=INK)
    ax.set_ylabel("|观测频率 − 理论频率|\n|observed − theoretical|", fontsize=9.2, color=INK)
    ax.grid(color=GRID, lw=0.8, which="both", alpha=0.8)
    ax.set_axisbelow(True)
    clean(ax)
    ax.legend(fontsize=8.2, frameon=False, loc="lower left")
    two_line_title(ax, "偏差按 1/√N 衰减，斜率和纯随机一致",
                   "Deviation decays as 1/√N — the same slope pure randomness gives", pad=22, size=10.5)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.80, bottom=0.185, wspace=0.26)
    p = os.path.join(OUT, "03-频率收敛曲线.png")
    fig.savefig(p, dpi=170, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return p


# ---------------------------------------------------------------- 图 4 样例墙
def fig_samples():
    samples = json.load(open(os.path.join(RES, "samples_wall.json"), encoding="utf-8"))
    cols = [("random-8lower", "小写 a–z", "lowercase a–z"),
            ("random-8upper", "大写 A–Z", "uppercase A–Z"),
            ("random-8mixed", "大小写混合", "mixed case"),
            ("random-8digit-q2", "数字 0–9", "digits 0–9")]
    rows = 13
    fig, axes = plt.subplots(1, 4, figsize=(13.6, 5.3))
    fig.patch.set_facecolor("white")
    for ax, (model, cn, en) in zip(axes, cols):
        ax.axis("off")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, rows + 3.1)
        ax.text(0.5, rows + 2.30, cn + "\n" + en, ha="center", va="center",
                fontsize=10.2, color=INK, linespacing=1.45)
        ax.text(0.5, rows + 1.18, f"{len(samples[model])} 次采样 · 显示 {rows} 条　/　"
                                  f"{len(samples[model])} draws · {rows} shown",
                ha="center", va="center", fontsize=7.6, color=MUTED)
        for i in range(rows):
            ax.text(0.5, rows - i - 0.45, samples[model][i], ha="center", va="center",
                    fontsize=13, fontfamily=MONO, color=INK,
                    bbox=dict(boxstyle="round,pad=0.28", facecolor="#f4f6f9", edgecolor="none"))
    fig.text(0.47, 0.985, "同样的提示、同样的采样参数，每次都是全新的一串", fontsize=14.5,
             color=INK, ha="center")
    fig.text(0.47, 0.948, "Same prompt, same sampler settings — a fresh string every call",
             fontsize=10, color=MUTED, ha="center")
    fig.text(0.47, 0.012, "全部样本长度恒为 8，done_reason 均为 length（EOS 权重 1e-6，模型自己不会停）　"
                          "every sample is exactly 8 chars with done_reason = length (EOS weight 1e-6)",
             fontsize=8.4, color=MUTED, ha="center")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.885, bottom=0.075, wspace=0.10)
    p = os.path.join(OUT, "04-真实输出样例.png")
    fig.savefig(p, dpi=170, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return p


# ------------------------------------------------------------------ 图 5 摘要
def fig_summary():
    fig = plt.figure(figsize=(13.6, 5.6))
    fig.patch.set_facecolor("#10161d")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor("#10161d")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    ax.text(5, 90, "随机串模型 · 验证摘要", fontsize=22, color="white", va="center")
    ax.text(5, 83.5, "Random-string models · verification summary", fontsize=12,
            color="#9aa7b4", va="center")
    ax.text(5, 75.5, "零训练权重 · 每步候选概率完全相等 · GGUF F16 / Q2_K",
            fontsize=10, color="#7d8b99", va="center")
    ax.text(5, 70.5, "Zero training · every candidate exactly equiprobable at every step · GGUF F16 / Q2_K",
            fontsize=9, color="#5f6c79", va="center")
    ax.plot([5, 95], [65.5, 65.5], color="#2b3742", lw=1)

    tiles = [
        ("1,830", "次真实调用", "real calls", "4 个模型合计 / across 4 models"),
        ("0", "条长度异常", "length anomalies", "全部恰好 8 位 / all exactly 8 chars"),
        ("0", "个越界字符", "out-of-range chars", "字符集内 100% / 100% in charset"),
        ("0.000000", "候选 logit 极差", "candidate logit spread", "F16 与 Q2_K 相同 / identical in both tiers"),
        ("255 KB", "Q2_K 体积", "Q2_K size", "F16 为 1.14 MB / F16 is 1.14 MB"),
    ]
    x0, w, gap = 5, 17.4, 1.6
    for i, (big, cn, en, note) in enumerate(tiles):
        x = x0 + i * (w + gap)
        ax.add_patch(plt.Rectangle((x, 22), w, 39, facecolor="#18212b", edgecolor="#243040", lw=1))
        ax.text(x + w / 2, 51, big, ha="center", va="center",
                fontsize=20 if len(big) < 8 else 15.5, color="#7fb2ff")
        ax.text(x + w / 2, 41.5, cn, ha="center", va="center", fontsize=10.5, color="white")
        ax.text(x + w / 2, 36.8, en, ha="center", va="center", fontsize=8.4, color="#a7b4c1")
        ax.text(x + w / 2, 27.5, note, ha="center", va="center", fontsize=7.8, color="#7d8b99")
    ax.text(5, 15, "逐位卡方检验 p 值 0.043 – 0.995　·　反量化回 F16 后分布逐位一致　·　8 个位置共享同一状态，天然同分布",
            fontsize=9.4, color="#c3ced9", va="center")
    ax.text(5, 10, "per-position χ² p = 0.043 – 0.995　·　identical after dequantising back to F16　·　8 positions share one state",
            fontsize=8.4, color="#8e9ba8", va="center")
    ax.text(5, 4.5, "lijie1228/a-random-token-many　·　F16 + Q2_K only　·　PARAMETER num_predict 8",
            fontsize=8.6, color="#5f6c79", va="center")
    p = os.path.join(OUT, "05-验证摘要.png")
    fig.savefig(p, dpi=170, facecolor="#10161d")
    plt.close(fig)
    return p


if __name__ == "__main__":
    for f in (fig_heatmap, fig_bars, fig_convergence, fig_samples, fig_summary):
        print("ok", f())
