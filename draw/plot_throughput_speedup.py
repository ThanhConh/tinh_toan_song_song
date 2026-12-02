import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.gridspec import GridSpec

# ── Dữ liệu (từ results.md, wall-time throughput) ────────────────────────
threads    = [1, 2, 4, 8, 16]
x_labels   = ["1", "2", "4", "8", "16"]

google_wps  = [531_330,  224_390,  448_949,  754_529, 1_088_608]   # words/sec
pword_wps   = [107_339,  208_392,  348_309,  463_383,   703_477]   # words/sec

google_sp   = [1.00, 0.42, 0.84, 1.42, 2.05]   # speedup nội bộ
pword_sp    = [1.00, 1.94, 3.24, 4.32, 6.55]   # speedup nội bộ

# ── Màu ──────────────────────────────────────────────────────────────────
C_GOOGLE = "#2196F3"    # xanh dương
C_PWORD  = "#FF5722"    # cam
C_IDEAL  = "#9E9E9E"    # xám

x    = np.arange(len(threads))
W    = 0.35   # độ rộng mỗi bar

# ── Tạo figure ───────────────────────────────────────────────────────────
fig = plt.figure(figsize=(15, 6))
fig.patch.set_facecolor("#FAFAFA")
gs  = GridSpec(1, 2, figure=fig, wspace=0.38)

ax1 = fig.add_subplot(gs[0])
ax2 = fig.add_subplot(gs[1])

# ════════════════════════════════════════════════════════════════════════
# Biểu đồ 1 — Throughput (words/sec)
# ════════════════════════════════════════════════════════════════════════
b1 = ax1.bar(x - W/2, [v/1_000 for v in google_wps], W,
             color=C_GOOGLE, label="Google Word2Vec",
             edgecolor="white", linewidth=0.8, zorder=3)
b2 = ax1.bar(x + W/2, [v/1_000 for v in pword_wps], W,
             color=C_PWORD,  label="pWord2Vec HogBatch",
             edgecolor="white", linewidth=0.8, zorder=3)

# Nhãn giá trị (đơn vị k w/s)
for bar, v in zip(b1, google_wps):
    ax1.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + 15,
             f"{v/1_000:.0f}k",
             ha="center", va="bottom", fontsize=8.5,
             fontweight="bold", color="#1565C0")

for bar, v in zip(b2, pword_wps):
    ax1.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + 15,
             f"{v/1_000:.0f}k",
             ha="center", va="bottom", fontsize=8.5,
             fontweight="bold", color="#BF360C")

# Chú thích Google T=2 anomaly
ax1.annotate("anomaly\n(contention)",
             xy=(x[1] - W/2, google_wps[1]/1_000 + 20),
             xytext=(x[1] - W/2 - 0.5, 350),
             fontsize=7.5, color="#888888",
             arrowprops=dict(arrowstyle="->", color="#AAAAAA", lw=0.9))

ax1.set_title("Throughput (words/sec)", fontsize=13, fontweight="bold",
              pad=12, color="#222222")
ax1.set_xlabel("Number of Threads", fontsize=11, color="#444444")
ax1.set_ylabel("Throughput (k words/sec)", fontsize=11, color="#444444")
ax1.set_xticks(x)
ax1.set_xticklabels(x_labels, fontsize=11)
ax1.set_ylim(0, 1_300)
ax1.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:.0f}k"))
ax1.yaxis.grid(True, linestyle="--", alpha=0.45, zorder=0)
ax1.set_axisbelow(True)
ax1.spines[["top", "right"]].set_visible(False)
ax1.spines[["left", "bottom"]].set_color("#CCCCCC")
ax1.set_facecolor("#FAFAFA")
ax1.legend(fontsize=10, framealpha=0.6)

# ════════════════════════════════════════════════════════════════════════
# Biểu đồ 2 — Speedup nội bộ (so với T=1 của chính mình)
# ════════════════════════════════════════════════════════════════════════
b3 = ax2.bar(x - W/2, google_sp, W,
             color=C_GOOGLE, label="Google Word2Vec",
             edgecolor="white", linewidth=0.8, zorder=3)
b4 = ax2.bar(x + W/2, pword_sp, W,
             color=C_PWORD,  label="pWord2Vec HogBatch",
             edgecolor="white", linewidth=0.8, zorder=3)

# Đường linear ideal
ax2.plot(x, threads, color=C_IDEAL, linewidth=1.4,
         linestyle="--", label="Linear ideal", zorder=4)

# Nhãn giá trị
for bar, v in zip(b3, google_sp):
    ax2.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + 0.08,
             f"{v:.2f}x",
             ha="center", va="bottom", fontsize=8.5,
             fontweight="bold", color="#1565C0")

for bar, v in zip(b4, pword_sp):
    ax2.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + 0.08,
             f"{v:.2f}x",
             ha="center", va="bottom", fontsize=8.5,
             fontweight="bold", color="#BF360C")

ax2.set_title("Parallel Speedup (vs T=1 of each)", fontsize=13,
              fontweight="bold", pad=12, color="#222222")
ax2.set_xlabel("Number of Threads", fontsize=11, color="#444444")
ax2.set_ylabel("Speedup", fontsize=11, color="#444444")
ax2.set_xticks(x)
ax2.set_xticklabels(x_labels, fontsize=11)
ax2.set_ylim(0, 18)
ax2.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:.0f}x"))
ax2.yaxis.grid(True, linestyle="--", alpha=0.45, zorder=0)
ax2.set_axisbelow(True)
ax2.spines[["top", "right"]].set_visible(False)
ax2.spines[["left", "bottom"]].set_color("#CCCCCC")
ax2.set_facecolor("#FAFAFA")
ax2.legend(fontsize=10, framealpha=0.6)

# ── Tiêu đề chung ────────────────────────────────────────────────────────
fig.suptitle(
    "Google Word2Vec vs pWord2Vec HogBatch — text8, dim=300, 5 epochs",
    fontsize=14, fontweight="bold", color="#111111", y=1.02,
)

plt.tight_layout()
plt.savefig("throughput_speedup_comparison.png",
            dpi=300, bbox_inches="tight",
            facecolor=fig.get_facecolor())
print("Đã lưu: throughput_speedup_comparison.png")
plt.show()
