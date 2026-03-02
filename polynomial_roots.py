"""
Polynomial Root Characteristics Demonstration
==============================================
Showcases two key properties:

  1. Complex roots occur in conjugate pairs
     - If (a + bi) is a root of a real polynomial, so is (a - bi)

  2. Root multiplicity and derivatives
     - If r is a root of multiplicity m, then f(r) = f'(r) = ... = f^(m-1)(r) = 0
       but f^(m)(r) ≠ 0
"""

import numpy as np
import sympy as sp
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

# ── Colour palette ──────────────────────────────────────────────────────────
C_POLY   = "#2196F3"   # blue  – polynomial curve
C_DERIV  = ["#E91E63", "#FF9800", "#4CAF50"]  # pink / orange / green – derivatives
C_ROOT   = "#F44336"   # red   – root markers
C_CONJ   = ["#9C27B0", "#FF5722"]  # purple / deep-orange – conjugate pair
C_ZERO   = "#757575"   # grey  – zero line
BG       = "#F8F9FA"
PANEL_BG = "#FFFFFF"

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 1 – Complex roots occur in conjugate pairs
# Polynomial: f(x) = (x - 3)(x² + 2x + 5)
#   real root  : x = 3
#   complex roots: x = -1 ± 2i  (conjugate pair)
# ═══════════════════════════════════════════════════════════════════════════════

def section1_conjugate_pairs():
    """Return data and symbolic info for the conjugate-pairs demo."""
    x = sp.Symbol('x')

    # Build polynomial symbolically so we can pretty-print it
    expr = (x - 3) * (x**2 + 2*x + 5)
    poly_expanded = sp.expand(expr)

    # Numerical coefficient array for numpy (highest degree first)
    coeffs = [int(c) for c in sp.Poly(poly_expanded, x).all_coeffs()]
    roots  = np.roots(coeffs)          # numpy root finder

    # x-range for plotting the real curve
    xs = np.linspace(-4, 5, 800)
    ys = np.polyval(coeffs, xs)

    return {
        "expr"     : poly_expanded,
        "coeffs"   : coeffs,
        "roots"    : roots,
        "xs"       : xs,
        "ys"       : ys,
        "real_root": 3.0,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 2 – Multiplicity and vanishing derivatives
# Polynomial: f(x) = (x - 1)³ · (x + 2)
#   root x = 1  has multiplicity 3  → f(1)=f'(1)=f''(1)=0, f'''(1)≠0
#   root x = -2 has multiplicity 1  → f(-2)=0,              f'(-2)≠0
# ═══════════════════════════════════════════════════════════════════════════════

def section2_multiplicity():
    """Return symbolic derivatives and their numerical values at each root."""
    x = sp.Symbol('x')

    expr = (x - 1)**3 * (x + 2)
    poly_expanded = sp.expand(expr)
    coeffs = [int(c) for c in sp.Poly(poly_expanded, x).all_coeffs()]

    # Build up to 4th derivative symbolically
    derivs_sym  = [expr]
    derivs_expr = [poly_expanded]
    for k in range(1, 5):
        d = sp.diff(derivs_sym[-1], x)
        derivs_sym.append(d)
        derivs_expr.append(sp.expand(d))

    # Evaluate each derivative at the roots of interest
    roots_info = {}
    for r, m in [(1, 3), (-2, 1)]:
        vals = [float(d.subs(x, r)) for d in derivs_sym]
        roots_info[r] = {"multiplicity": m, "deriv_vals": vals}

    # x-range for plotting
    xs = np.linspace(-3.5, 2.5, 800)
    ys = np.polyval(coeffs, xs)

    # Numerical derivatives via numpy polyder
    poly_obj = np.poly1d(coeffs)
    deriv_curves = [poly_obj]
    for _ in range(3):
        deriv_curves.append(deriv_curves[-1].deriv())

    deriv_ys = [d(xs) for d in deriv_curves]

    return {
        "expr"         : poly_expanded,
        "coeffs"       : coeffs,
        "roots_info"   : roots_info,
        "xs"           : xs,
        "ys"           : ys,
        "deriv_curves" : deriv_curves,
        "deriv_ys"     : deriv_ys,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# PLOTTING
# ═══════════════════════════════════════════════════════════════════════════════

def build_figure(d1, d2):
    fig = plt.figure(figsize=(17, 13), facecolor=BG)
    fig.suptitle(
        "Polynomial Root Characteristics",
        fontsize=18, fontweight="bold", color="#212121", y=0.98
    )

    gs = GridSpec(
        3, 2,
        figure=fig,
        left=0.07, right=0.97,
        top=0.92, bottom=0.06,
        hspace=0.52, wspace=0.35,
    )

    ax_real  = fig.add_subplot(gs[0, 0])   # real-line plot of Section 1
    ax_cplx  = fig.add_subplot(gs[0, 1])   # complex plane  of Section 1
    ax_mult  = fig.add_subplot(gs[1, :])   # polynomial + derivatives (Section 2)
    ax_table = fig.add_subplot(gs[2, :])   # derivative-value table   (Section 2)

    for ax in (ax_real, ax_cplx, ax_mult, ax_table):
        ax.set_facecolor(PANEL_BG)

    _plot_real_curve(ax_real, d1)
    _plot_complex_plane(ax_cplx, d1)
    _plot_multiplicity(ax_mult, d2)
    _plot_table(ax_table, d2)

    return fig


def _style_ax(ax, title, xlabel="x", ylabel="y"):
    ax.set_title(title, fontsize=11, fontweight="bold", pad=8, color="#212121")
    ax.set_xlabel(xlabel, fontsize=9, color="#444")
    ax.set_ylabel(ylabel, fontsize=9, color="#444")
    ax.axhline(0, color=C_ZERO, linewidth=0.8, linestyle="--", zorder=1)
    ax.axvline(0, color=C_ZERO, linewidth=0.8, linestyle="--", zorder=1)
    ax.tick_params(labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, alpha=0.25, linewidth=0.5)


def _plot_real_curve(ax, d):
    xs, ys = d["xs"], d["ys"]
    ax.plot(xs, ys, color=C_POLY, linewidth=2.2, zorder=3,
            label=r"$f(x)=(x-3)(x^2+2x+5)$")
    ax.axhline(0, color=C_ZERO, linewidth=0.8, linestyle="--", zorder=1)
    ax.axvline(0, color=C_ZERO, linewidth=0.8, linestyle="--", zorder=1)

    # Mark the only real root
    ax.scatter([d["real_root"]], [0], color=C_ROOT, s=90, zorder=5)
    ax.annotate("x = 3\n(real root)", xy=(3, 0), xytext=(3.4, 18),
                fontsize=8, color=C_ROOT,
                arrowprops=dict(arrowstyle="->", color=C_ROOT, lw=1.2))

    ax.set_ylim(-60, 80)
    ax.legend(fontsize=7.5, loc="upper left")
    _style_ax(ax, "Section 1 – Real Axis\n"
              r"$f(x) = (x-3)(x^2+2x+5)$")


def _plot_complex_plane(ax, d):
    roots = d["roots"]

    real_parts = roots.real
    imag_parts = roots.imag

    # Separate real vs complex
    tol = 1e-8
    real_mask  = np.abs(imag_parts) < tol
    cplx_mask  = ~real_mask

    # Real root
    ax.scatter(real_parts[real_mask], imag_parts[real_mask],
               color=C_ROOT, s=120, zorder=5, label="Real root (x = 3)", marker="o")

    # Conjugate pair
    cplx_roots = roots[cplx_mask]
    colors = C_CONJ
    labels = [r"$-1 + 2i$", r"$-1 - 2i$"]
    for i, (r, lbl, col) in enumerate(zip(cplx_roots, labels, colors)):
        ax.scatter(r.real, r.imag, color=col, s=120, zorder=5,
                   marker="D", label=f"Complex root {lbl}")
        ax.annotate(lbl, xy=(r.real, r.imag),
                    xytext=(r.real + 0.35, r.imag + 0.25 * (1 if i == 0 else -1)),
                    fontsize=8.5, color=col,
                    arrowprops=dict(arrowstyle="->", color=col, lw=1.1))

    # Mirror-symmetry indicator (dashed vertical line at Re = -1)
    ax.axvline(-1, color="#BDBDBD", linewidth=1, linestyle=":", zorder=2)
    ax.text(-1 + 0.08, 0.15, "Re = −1\n(mirror axis)",
            fontsize=7, color="#9E9E9E")

    # Draw conjugate arrow
    ax.annotate("", xy=(-1, -2), xytext=(-1, 2),
                arrowprops=dict(arrowstyle="<->", color="#AB47BC", lw=1.5,
                                connectionstyle="arc3,rad=0.35"))
    ax.text(-0.55, 0, "conjugate\npair", fontsize=7.5, color="#AB47BC", ha="left")

    ax.set_xlim(-3.5, 5)
    ax.set_ylim(-3.5, 3.5)
    ax.axhline(0, color=C_ZERO, linewidth=0.8, linestyle="--")
    ax.axvline(0, color=C_ZERO, linewidth=0.8, linestyle="--")
    ax.set_xlabel("Re(x)", fontsize=9); ax.set_ylabel("Im(x)", fontsize=9)
    ax.set_title("Section 1 – Complex Plane\n"
                 "All three roots of f(x)",
                 fontsize=11, fontweight="bold", pad=8)
    ax.legend(fontsize=7.5, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, alpha=0.25, linewidth=0.5)
    ax.tick_params(labelsize=8)


def _plot_multiplicity(ax, d):
    xs    = d["xs"]
    ys    = d["ys"]
    dys   = d["deriv_ys"]

    labels = [
        r"$f(x)=(x-1)^3(x+2)$",
        r"$f\,'(x)$",
        r"$f\,''(x)$",
        r"$f\,'''(x)$",
    ]
    colors = [C_POLY] + C_DERIV
    lws    = [2.5, 1.8, 1.8, 1.8]
    zorders = [5, 4, 3, 2]

    clip = 80   # clip extreme values for readability
    for i, (y, lbl, col, lw, zo) in enumerate(
            zip(dys, labels, colors, lws, zorders)):
        y_clipped = np.clip(y, -clip, clip)
        ax.plot(xs, y_clipped, color=col, linewidth=lw, label=lbl, zorder=zo)

    ax.axhline(0, color=C_ZERO, linewidth=0.8, linestyle="--", zorder=1)
    ax.axvline(0, color=C_ZERO, linewidth=0.8, linestyle="--", zorder=1)

    # ── Annotate x = 1 (multiplicity 3) ──────────────────────────────────
    ax.axvline(1, color="#FF7043", linewidth=1.2, linestyle=":", zorder=1)

    for order, col in zip([0, 1, 2], [C_POLY, C_DERIV[0], C_DERIV[1]]):
        ax.scatter([1], [0], color=col, s=90, zorder=6)

    ax.annotate(
        "x = 1  (mult. 3)\n"
        r"$f(1)=f'(1)=f''(1)=0$" "\n" r"$f'''(1) \neq 0$",
        xy=(1, 0), xytext=(1.4, 55),
        fontsize=8, color="#E64A19",
        arrowprops=dict(arrowstyle="->", color="#E64A19", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFF3E0", ec="#FF7043", lw=1)
    )

    # ── Annotate x = -2 (multiplicity 1) ─────────────────────────────────
    ax.axvline(-2, color="#5C6BC0", linewidth=1.2, linestyle=":", zorder=1)
    ax.scatter([-2], [0], color=C_POLY, s=90, zorder=6)

    ax.annotate(
        "x = −2  (mult. 1)\n"
        r"$f(-2)=0$" ",  " r"$f'(-2) \neq 0$",
        xy=(-2, 0), xytext=(-3.3, 55),
        fontsize=8, color="#3949AB",
        arrowprops=dict(arrowstyle="->", color="#3949AB", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.3", fc="#E8EAF6", ec="#5C6BC0", lw=1)
    )

    ax.set_ylim(-80, 80)
    ax.legend(fontsize=8, loc="lower right", ncol=4)
    ax.tick_params(labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, alpha=0.25, linewidth=0.5)
    ax.set_title(
        r"Section 2 – Multiplicity  ·  $f(x) = (x-1)^3\,(x+2)$",
        fontsize=11, fontweight="bold", pad=8
    )
    ax.set_xlabel("x", fontsize=9)
    ax.set_ylabel("y (clipped at ±80)", fontsize=9)


def _plot_table(ax, d):
    """Draw a derivative-value table for both roots."""
    ax.axis("off")
    ax.set_title(
        "Derivative Values at Each Root  —  confirms the multiplicity rule",
        fontsize=11, fontweight="bold", pad=8
    )

    roots_info = d["roots_info"]
    col_labels = ["Derivative", "Order", "x = 1  (mult. 3)", "x = −2  (mult. 1)"]

    deriv_names = [
        r"$f(x)$", r"$f\,'(x)$", r"$f\,''(x)$", r"$f\,'''(x)$", r"$f^{(4)}(x)$"
    ]

    cell_text = []
    cell_colours = []
    for k, name in enumerate(deriv_names):
        v1 = roots_info[1]["deriv_vals"][k]
        v2 = roots_info[-2]["deriv_vals"][k]

        # Colour: green if zero (as predicted), orange if non-zero but should be, red if first non-zero
        def fmt(v): return "0" if abs(v) < 1e-9 else f"{v:.4g}"
        def cell_col(v, root, order):
            m = roots_info[root]["multiplicity"]
            is_zero = abs(v) < 1e-9
            if order < m:
                return "#C8E6C9" if is_zero else "#FFCDD2"   # green=correct, red=wrong
            elif order == m:
                return "#FFF9C4" if not is_zero else "#FFCDD2"  # yellow=correct non-zero
            else:
                return "#F5F5F5"

        row = [name, str(k), fmt(v1), fmt(v2)]
        cell_text.append(row)
        cell_colours.append([
            "#E3F2FD", "#E3F2FD",
            cell_col(v1, 1, k),
            cell_col(v2, -2, k),
        ])

    tbl = ax.table(
        cellText=cell_text,
        cellColours=cell_colours,
        colLabels=col_labels,
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9.5)
    tbl.scale(1, 1.65)

    # Style header row
    for j in range(len(col_labels)):
        tbl[0, j].set_facecolor("#1565C0")
        tbl[0, j].set_text_props(color="white", fontweight="bold")

    # Add a colour legend below the table
    legend_items = [
        mpatches.Patch(color="#C8E6C9", label="Zero  (correctly predicted by multiplicity rule)"),
        mpatches.Patch(color="#FFF9C4", label="Non-zero  (first derivative that isn't zero = order equals multiplicity)"),
        mpatches.Patch(color="#F5F5F5", label="Higher-order derivative (beyond multiplicity)"),
    ]
    ax.legend(handles=legend_items, loc="lower center", fontsize=8,
              bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=True,
              edgecolor="#BDBDBD")


# ═══════════════════════════════════════════════════════════════════════════════
# CONSOLE SUMMARY
# ═══════════════════════════════════════════════════════════════════════════════

def print_summary(d1, d2):
    x = sp.Symbol('x')
    sep = "-" * 65

    print(f"\n{sep}")
    print("  POLYNOMIAL ROOT CHARACTERISTICS")
    print(sep)

    # ── Section 1 ────────────────────────────────────────────────────────────
    print("\n  PROPERTY 1 - Complex roots occur in conjugate pairs")
    print(f"  Polynomial : f(x) = {sp.latex(d1['expr'])}")
    print(f"  Expanded   : f(x) = {d1['expr']}")
    print(f"\n  Roots (all):")
    for r in d1["roots"]:
        kind = "real" if abs(r.imag) < 1e-9 else "complex"
        print(f"    x = {r.real:+.4f} {r.imag:+.4f}i   [{kind}]")
    print("\n  Notice: complex roots -1 +/- 2i are a conjugate pair.")
    print("  The polynomial has real coefficients, so complex roots")
    print("  always appear as a +/- bi pairs.")

    # ── Section 2 ────────────────────────────────────────────────────────────
    print(f"\n{sep}")
    print("\n  PROPERTY 2 - Root multiplicity & vanishing derivatives")
    print(f"  Polynomial : f(x) = {d2['expr']}")

    for r, info in d2["roots_info"].items():
        m = info["multiplicity"]
        print(f"\n  Root x = {r}  (multiplicity {m})")
        for k, v in enumerate(info["deriv_vals"]):
            suffix = "(th)" if k > 3 else ["st","nd","rd","th"][k] if k > 0 else ""
            deriv_name = f"f^({k})" if k > 0 else "f   "
            predicted  = "= 0" if k < m else "!= 0" if k == m else "    "
            actual     = "= 0" if abs(v) < 1e-9 else f"= {v:.4g}"
            check      = "[OK]" if (
                (k < m  and abs(v) < 1e-9) or
                (k == m and abs(v) > 1e-9) or
                (k > m)
            ) else "[!!]"
            print(f"    {deriv_name}({r}) {actual:>14}   predicted {predicted}   {check}")

    print(f"\n{sep}\n")





# ═══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    d1 = section1_conjugate_pairs()
    d2 = section2_multiplicity()

    print_summary(d1, d2)

    fig = build_figure(d1, d2)
    plt.savefig("polynomial_roots.png", dpi=150, bbox_inches="tight",
                facecolor=BG)
    print("  Figure saved -> polynomial_roots.png")
    plt.show()
