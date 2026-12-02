import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.ticker import MultipleLocator

# ── Dữ liệu ──────────────────────────────────────────────────────────────
threads = [1, 2, 4, 8, 16]

google_elapsed  = [157.33, 372.54, 186.20, 110.79,  76.79]
pword_elapsed   = [778.79, 401.14, 240.00, 180.40, 118.83]

C_GOOGLE = "#2196F3"
C_PWORD  = "#FF5722"
C_BG     = "#FAFAFA"

# ── Figure ────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 6))
fig.patch.set_facecolor(C_BG)
ax.set_facecolor(C_BG)

# ── Vùng tô giữa 2 đường ─────────────────────────────────────────────────
ax.fill_between(threads, google_elapsed, pword_elapsed,
                alpha=0.07, color="#607D8B", zorder=1)

# ── Đường kẻ ─────────────────────────────────────────────────────────────
ax.plot(threads, google_elapsed,
        color=C_GOOGLE, linewidth=2.4, marker="o",
        markersize=9, markerfacecolor="white", markeredgewidth=2.2,
        label="Google Word2Vec", zorder=4)

ax.plot(threads, pword_elapsed,
        color=C_PWORD, linewidth=2.4, marker="s",
        markersize=9, markerfacecolor="white", markeredgewidth=2.2,
        label="pWord2Vec HogBatch", zorder=4)

# ── Nhãn giá trị ─────────────────────────────────────────────────────────
label_offset = {
    # (thread_idx, model) → (dx, dy) in points
    (0, "g"): (-28,  8),   (0, "p"): ( 10,  8),
    (1, "g"): (  0, 10),   (1, "p"): ( 10, -16),
    (2, "g"): (  0, 10),   (2, "p"): ( 10,  -4),
    (3, "g"): (  0, 10),   (3, "p"): ( 10,   8),
    (4, "g"): ( 10,  6),   (4, "p"): ( 10,   6),
}

for i, (t, g, p) in enumerate(zip(threads, google_elapsed, pword_elapsed)):
    goff = label_offset[(i, "g")]
    poff = label_offset[(i, "p")]
    ax.annotate(f"{g:.2f}s", (t, g),
                textcoords="offset points", xytext=goff,
                ha="center", fontsize=9, color=C_GOOGLE, fontweight="bold")
    ax.annotate(f"{p:.2f}s", (t, p),
                textcoords="offset points", xytext=poff,
                ha="center", fontsize=9, color=C_PWORD, fontweight="bold")

# ── Chú thích anomaly T=2 Google ─────────────────────────────────────────
ax.annotate("T=2: anomaly\n(contention)",
            xy=(2, 372.54),
            xytext=(2.8, 420),
            fontsize=8.5, color="#888888", ha="center",
            arrowprops=dict(arrowstyle="->", color="#BBBBBB", lw=1.0))

# ── Trục và lưới ─────────────────────────────────────────────────────────
ax.set_xlabel("Number of Threads", fontsize=12, color="#444444", labelpad=8)
ax.set_ylabel("Elapsed Time (seconds)", fontsize=12, color="#444444", labelpad=8)
ax.set_title("Training Time vs Number of Threads\n"
             "text8  |  dim=300  |  5 epochs  |  Skip-gram + NS",
             fontsize=14, fontweight="bold", color="#111111", pad=14)

ax.set_xticks(threads)
ax.set_xticklabels([str(t) for t in threads], fontsize=11)
ax.set_xlim(0.5, 16.8)
ax.set_ylim(0, 870)
ax.yaxis.set_major_locator(MultipleLocator(100))
ax.yaxis.set_minor_locator(MultipleLocator(50))

ax.grid(which="major", axis="y", linestyle="--", alpha=0.45, zorder=0)
ax.grid(which="minor", axis="y", linestyle=":",  alpha=0.25, zorder=0)
ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)
ax.spines[["left", "bottom"]].set_color("#CCCCCC")
ax.tick_params(axis="y", colors="#666666", labelsize=10)
ax.tick_params(axis="x", colors="#444444")

# ── Legend ────────────────────────────────────────────────────────────────
ax.legend(fontsize=11, framealpha=0.7, loc="upper right",
          borderpad=0.8, handlelength=1.8)

# ── Annotation: thời gian tiết kiệm được ở T=16 ──────────────────────────
diff16 = pword_elapsed[-1] - google_elapsed[-1]
ax.annotate("",
            xy=(16, google_elapsed[-1]),
            xytext=(16, pword_elapsed[-1]),
            arrowprops=dict(arrowstyle="<->", color="#607D8B", lw=1.5))
ax.text(16.4, (google_elapsed[-1] + pword_elapsed[-1]) / 2,
        f"Δ={diff16:.1f}s",
        va="center", fontsize=9, color="#607D8B", fontweight="bold")

plt.tight_layout()
plt.savefig("training_time_comparison.png",
            dpi=300, bbox_inches="tight",
            facecolor=fig.get_facecolor())
print("Đã lưu: training_time_comparison.png")
plt.show()
