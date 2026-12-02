"""Flow diagram of superager classification at baseline and follow-up."""

import sys
from pathlib import Path
from typing import Dict

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import pandas as pd
from demographics_table import ANALYSIS_IDS, clean_id

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import SUPERAGER_CSV

OUTPUT_PATH = Path(__file__).resolve().parent / "figures" / "classification_flow_figure.png"

CRITERIA_TEXT = (
    "Superager criteria applied at baseline and follow-up:\n"
    "Memory: RAVLT delayed recall ≥ 12 (young-adult norms for ages 16–29)\n"
    "Non-memory: age- and education-adjusted (no lower than 1SD below the mean)\n"
    "on TMT-B, semantic fluency, and backward digit span"
)


def compute_ns() -> Dict[str, int]:
    """Compute the counts for each box in the classification flow diagram.

    Returns:
        Counts keyed by box.
    """
    sup = pd.read_csv(SUPERAGER_CSV)
    sup = sup[sup["id"].map(clean_id).isin(ANALYSIS_IDS)]
    bl_sa, bl_no = sup[sup["superager_tp1"] == 1], sup[sup["superager_tp1"] == 0]
    return {
        "total": len(sup),
        "bl_sa": len(bl_sa),
        "bl_no": len(bl_no),
        "sa_sa": int((bl_sa["superager_tp2"] == 1).sum()),
        "sa_no": int((bl_sa["superager_tp2"] == 0).sum()),
        "no_sa": int((bl_no["superager_tp2"] == 1).sum()),
        "no_no": int((bl_no["superager_tp2"] == 0).sum()),
        "final_sa": int((sup["superager_long"] == 1).sum()),
        "final_no": int((sup["superager_long"] == 0).sum()),
    }


def draw_flow(ns: Dict[str, int]) -> None:
    """Draw and save the classification flow diagram.

    Args:
        ns: Counts as returned by compute_ns.
    """
    fig, ax = plt.subplots(figsize=(7.5, 4.7))
    ax.set_xlim(0, 8)
    ax.set_ylim(1.2, 7.95)
    ax.axis("off")

    box_style = dict(linewidth=0.8, edgecolor="black", facecolor="white")
    line_kw = dict(color="black", lw=0.8)
    arrow_kw = dict(arrowstyle="->", shrinkA=0, **line_kw)
    fontsize = 8

    def box(cx: float, cy: float, w: float, h: float, text: str) -> tuple[float, float, float]:
        """Draw a centered text box.

        Args:
            cx: Box center x.
            cy: Box center y.
            w: Box width.
            h: Box height.
            text: Box label.

        Returns:
            Center x, center y, and height for connecting arrows.
        """
        ax.add_patch(mpatches.FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="square,pad=0", **box_style))
        ax.text(cx, cy, text, ha="center", va="center", fontsize=fontsize, multialignment="center")
        return cx, cy, h

    def elbow(src: tuple[float, float, float], dst: tuple[float, float, float]) -> None:
        """Connect two boxes: down from src, across, then an arrow down into dst.

        Args:
            src: Source box as returned by box.
            dst: Destination box as returned by box.
        """
        y0, y1 = src[1] - src[2] / 2, dst[1] + dst[2] / 2
        mid = (y0 + y1) / 2
        ax.plot([src[0], src[0], dst[0]], [y0, mid, mid], **line_kw)
        ax.annotate("", xy=(dst[0], y1), xytext=(dst[0], mid), arrowprops=arrow_kw)

    h = 0.75
    xs = [1.75, 3.75]
    w = 1.9
    met, not_met = "met\nsuperager criteria", "did not meet\nsuperager criteria"

    top = box(4.375, 7.5, 3.0, h, f"Final analysis sample\n$n$ = {ns['total']}")
    bl_sa = box(2.75, 6.0, 2.6, h, f"Baseline: {met}\n$n$ = {ns['bl_sa']}")
    bl_no = box(6.0, 6.0, 2.6, h, f"Baseline: {not_met}\n$n$ = {ns['bl_no']}")
    fu = [
        box(xs[0], 4.5, w, h, f"Follow-up: {met}\n$n$ = {ns['sa_sa']}"),
        box(xs[1], 4.5, w, h, f"Follow-up: {not_met}\n$n$ = {ns['sa_no']}"),
    ]
    final_sa = box(xs[0], 3.0, w, h, f"Superagers\n$n$ = {ns['final_sa']}")
    final_no = box((xs[1] + bl_no[0]) / 2, 3.0, 3.0, h, f"Typical older adults\n$n$ = {ns['final_no']}")

    for parent, children in [(top, [bl_sa, bl_no]), (bl_sa, fu)]:
        for child in children:
            elbow(parent, child)
    elbow(fu[0], final_sa)

    # Merge follow-up non-superagers and baseline non-superagers into one arrow
    y0, y1 = fu[1][1] - h / 2, final_no[1] + h / 2
    mid = (y0 + y1) / 2
    ax.plot([fu[1][0], fu[1][0]], [y0, mid], **line_kw)
    ax.plot([bl_no[0], bl_no[0]], [bl_no[1] - h / 2, mid], **line_kw)
    ax.plot([fu[1][0], bl_no[0]], [mid, mid], **line_kw)
    ax.annotate("", xy=(final_no[0], y1), xytext=(final_no[0], mid), arrowprops=arrow_kw)

    # Criteria box sized to the text and centered under the diagram
    crit_w = 6.5
    crit_x = 4.05 - crit_w / 2
    ax.add_patch(
        mpatches.FancyBboxPatch((crit_x, 1.25), crit_w, 1.1, boxstyle="square,pad=0", linestyle="--", **box_style)
    )
    ax.text(crit_x + 0.15, 1.8, CRITERIA_TEXT, ha="left", va="center", fontsize=fontsize)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight", facecolor="white")
    print(f"Saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    print("Computing classification counts...")
    ns = compute_ns()
    for k, v in ns.items():
        print(f"  {k}: {v}")
    print("\nDrawing classification flow diagram...")
    draw_flow(ns)
