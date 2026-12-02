import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

# ── Dữ liệu ──────────────────────────────────────────────────────────────
models = ["Google\nWord2Vec", "pWord2Vec\nHogBatch"]
colors = ["#2196F3", "#FF5722"]   # xanh dương, cam

wordsim_scores = [0.674401, 0.672469]   # Spearman ρ (0–1)
analogy_scores = [0.254221, 0.257643]   # Accuracy (0–1)

# ── Layout ───────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(13, 6))
fig.patch.set_facecolor("#FAFAFA")

gs = GridSpec(1, 2, figure=fig, wspace=0.38)
ax1 = fig.add_subplot(gs[0])
ax2 = fig.add_subplot(gs[1])

def draw_bar_chart(ax, scores, title, ylabel, ylim, fmt, unit=""):
    pct = [s * 100 for s in scores]
    bars = ax.bar(
        models, pct,
        color=colors,
        width=0.45,
        edgecolor="white",
        linewidth=1.2,
        zorder=3,
    )

    # Nhãn giá trị trên mỗi cột
    for bar, raw in zip(bars, scores):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + ylim[1] * 0.012,
            f"{raw:{fmt}}{unit}",
            ha="center", va="bottom",
            fontsize=11, fontweight="bold", color="#333333",
        )

    # Phong cách trục
    ax.set_title(title, fontsize=14, fontweight="bold", pad=12, color="#222222")
    ax.set_ylabel(ylabel, fontsize=11, color="#444444")
    ax.set_ylim(*ylim)
    ax.set_xlim(-0.6, 1.6)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#CCCCCC")
    ax.tick_params(axis="x", labelsize=11, colors="#333333")
    ax.tick_params(axis="y", labelsize=10, colors="#666666")
    ax.set_facecolor("#FAFAFA")

# ── Vẽ từng biểu đồ ──────────────────────────────────────────────────────
draw_bar_chart(
    ax1, wordsim_scores,
    title="WordSim-353",
    ylabel="Spearman Correlation (%)",
    ylim=(0, 100),
    fmt=".4f",
)

draw_bar_chart(
    ax2, analogy_scores,
    title="Google Word Analogy",
    ylabel="Accuracy (%)",
    ylim=(0, 100),
    fmt=".4f",
)

# ── Tiêu đề chung ─────────────────────────────────────────────────────────
fig.suptitle(
    "Embedding Quality Comparison — text8, dim=300, T=8",
    fontsize=15, fontweight="bold", color="#111111", y=1.02,
)

# ── Chú thích (legend) ───────────────────────────────────────────────────
patches = [
    mpatches.Patch(color=colors[0], label="Google Word2Vec"),
    mpatches.Patch(color=colors[1], label="pWord2Vec HogBatch"),
]
fig.legend(
    handles=patches,
    loc="lower center", ncol=2,
    bbox_to_anchor=(0.5, -0.04),
    fontsize=10.5,
    framealpha=0.0,
)

plt.tight_layout()
plt.savefig(
    "overall_embedding_quality_comparison.png",
    dpi=300,
    bbox_inches="tight",
    facecolor=fig.get_facecolor(),
)
print("Đã lưu: overall_embedding_quality_comparison.png")
plt.show()
