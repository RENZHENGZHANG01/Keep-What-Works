"""Shared matplotlib style of the paper figures: STIX fonts (Times-compatible), white background, exact printed widths, one palette."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib._mathtext as _mt

_mt.SHRINK_FACTOR = 0.8
W1, W2 = 3.25, 6.75            # inches: ICML one-column / two-column width
plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 8, "xtick.labelsize": 6.8, "ytick.labelsize": 6.8, "legend.fontsize": 6.6,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "lines.linewidth": 1.3, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white", "savefig.dpi": 600,
    "legend.frameon": False, "legend.handlelength": 2.2, "image.composite_image": False,
})
C = dict(qwen="#2A78D6", graph="#1B8A7A", random="#8F8B83", ga="#C0843A", bo="#6A45AD", claude="#E8612C",
         ink="#0B0B0B", ink2="#52514E", muted="#898781", grid="#E1E0D9", good="#2A78D6", warm="#E8612C", light="#EAF2FC")
LABEL = dict(random="Random", ga="Genetic alg.", bo="Bayesian opt.", claude="Claude Sonnet + feedback",
             graph_sft="Graph editor (SFT)", qwen_sft="Qwen3-1.7B editor (SFT)", graph_rl="Graph editor (two-oracle RL)", qwen_rl="Qwen3-1.7B editor (two-oracle RL)",
             graph_dsft="Graph editor (long-chain SFT)", qwen_dsft="Qwen3-1.7B editor (long-chain SFT)",
             graph_drl="Graph editor (long-chain RL)", qwen_drl="Qwen3-1.7B editor (long-chain RL)")


def savefig(fig, path, width):
    """saves at the exact printed width (no tight cropping that would rescale in LaTeX)."""
    fig.set_size_inches(width, fig.get_size_inches()[1])
    fig.savefig(path, bbox_inches=None)
    plt.close(fig)


def panel_label(ax, s, dx=-0.16, dy=1.04):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")
