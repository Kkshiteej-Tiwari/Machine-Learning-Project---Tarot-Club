"""Shared matplotlib style: recessive axes/grid, thin marks, fixed categorical order."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Categorical slots in FIXED order (validated reference palette, light mode). Colour follows
# the entity: a model keeps its colour in every figure.
MODEL_COLORS = {
    "DecisionTree": "#2a78d6", "RandomForest": "#eb6834", "AdaBoostR2": "#1baf7a",
    "GradientBoosting": "#eda100", "XGBoost": "#e87ba4",
}
BASELINE_COLOR = "#8a8984"
SEQ_BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
ACCENT = "#e34948"   # used only for threshold/reference lines


def apply():
    """Apply the shared project style to matplotlib's global rcParams."""
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 140, "savefig.bbox": "tight",
        "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 2,
        "font.family": "DejaVu Sans",
    })


def color(name):
    """Return the fixed colour for a model; PCA variants share their base model's colour.

    Unknown names (e.g. baselines) fall back to BASELINE_COLOR.
    """
    base_name = name.replace("_PCA", "").replace(" (PCA)", "")
    return MODEL_COLORS.get(base_name, BASELINE_COLOR)
