import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.gridspec import GridSpec

# ── Dữ liệu ──────────────────────────────────────────────────────────────
batch_sizes = list(range(1, 12))
batch_thru  = [254163, 383518, 389021, 424731, 449431,
               521595, 531488, 496108, 516279, 585667, 587175]

negatives   = list(range(1, 12))
neg_thru    = [1516678, 1027377, 749612, 618605, 544233,
                452064,  493472, 441947, 396934, 368825, 342459]

# Throughput M w/s
batch_M = [v / 1e6 for v in batch_thru]
neg_M   = [v / 1e6 for v in neg_thru]

DEFAULT_BATCH = 11
DEFAULT_NEG   = 5

C_LINE   = "#2196F3"
C_MARKER = "#FF5722"
C_DEF    = "#4CAF50"   # màu default marker
C_BG     = "#FAFAFA"

# ── Figure ────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(14, 6))
fig.patch.set_facecolor(C_BG)
gs  = GridSpec(1, 2, figure=fig, wspace=0.40)
ax1 = fig.add_subplot(gs[0])
ax2 = fig.add_subplot(gs[1])

def style_ax(ax):
    ax.set_facecolor(C_BG)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#CCCCCC")
    ax.yaxis.grid(True, linestyle="--", alpha=0.45, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", colors="#444444", labelsize=10)

def draw_line(ax, xs, ys_M, default_x, xlabel, title, ylim):
    # Area dưới đường
    ax.fill_between(xs, ys_M, alpha=0.10, color=C_LINE, zorder=1)

    # Đường chính
    ax.plot(xs, ys_M, color=C_LINE, linewidth=2.3, zorder=3,
            marker="o", markersize=7,
            markerfacecolor="white", markeredgecolor=C_LINE, markeredgewidth=2)

    # Highlight điểm default (màu xanh lá)
    idx = xs.index(default_x)
    ax.plot(default_x, ys_M[idx],
            marker="*", markersize=16, color=C_DEF, zorder=5,
            label=f"Default = {default_x}")

    # Nhãn giá trị từng điểm (xen kẽ trên/dưới để tránh chồng)
    for i, (x, y) in enumerate(zip(xs, ys_M)):
        dy = 0.025 if i % 2 == 0 else -0.045
        ax.annotate(f"{y:.3f}",
                    xy=(x, y), xytext=(0, dy * (ylim[1] - ylim[0]) / 0.1),
                    textcoords="offset points",
                    ha="center", fontsize=7.8, color="#555555")

    # Đường dọc tại default
    ax.axvline(default_x, color=C_DEF, linewidth=1.2,
               linestyle="--", alpha=0.7, zorder=2)

    # Mũi tên chỉ peak
    peak_x = xs[ys_M.index(max(ys_M))]
    peak_y = max(ys_M)
    if peak_x != default_x:
        ax.annotate(f"peak\n{peak_y:.3f} M",
                    xy=(peak_x, peak_y),
                    xytext=(peak_x + 0.8, peak_y - 0.12),
                    fontsize=8, color="#E53935",
                    arrowprops=dict(arrowstyle="->", color="#E53935", lw=1.2))

    ax.set_xlabel(xlabel, fontsize=11, color="#444444", labelpad=8)
    ax.set_ylabel("Throughput (M words/sec)", fontsize=11, color="#444444")
    ax.set_title(title, fontsize=13, fontweight="bold",
                 color="#111111", pad=12)
    ax.set_xticks(xs)
    ax.set_xlim(xs[0] - 0.5, xs[-1] + 0.5)
    ax.set_ylim(*ylim)
    ax.yaxis.set_major_formatter(
        ticker.FuncFormatter(lambda v, _: f"{v:.2f}M"))
    ax.legend(fontsize=10, loc="lower right", framealpha=0.7)
    style_ax(ax)

# ── Biểu đồ 1: batch_size ────────────────────────────────────────────────
draw_line(ax1, batch_sizes, batch_M,
          default_x=DEFAULT_BATCH,
          xlabel="batch_size",
          title="batch_size vs Throughput\n(negative=5, threads=8)",
          ylim=(0.15, 0.75))

# ── Biểu đồ 2: negative_samples ─────────────────────────────────────────
draw_line(ax2, negatives, neg_M,
          default_x=DEFAULT_NEG,
          xlabel="negative samples",
          title="negative_samples vs Throughput\n(batch_size=11, threads=8)",
          ylim=(0.20, 1.80))

# ── Tiêu đề chung ─────────────────────────────────────────────────────────
fig.suptitle(
    "pWord2Vec Sensitivity Analysis — text8, dim=300, AMD noBLAS",
    fontsize=14, fontweight="bold", color="#111111", y=1.03,
)

plt.tight_layout()
plt.savefig("sensitivity_analysis.png",
            dpi=300, bbox_inches="tight",
            facecolor=fig.get_facecolor())
print("Đã lưu: sensitivity_analysis.png")
plt.show()
