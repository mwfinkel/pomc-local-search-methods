import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
import time

# ── page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Optimisation — Rosenbrock", layout="wide")

BLUE   = "#378ADD"
ORANGE = "#D85A30"
GREEN  = "#1D9E75"
GRAY   = "#888780"

# ── core functions ─────────────────────────────────────────────────────────────
def optim_func(x):
    """Rosenbrock: f = 100*(x2-x1^2)^2 + (1-x1)^2"""
    return 100.0*(x[1] - x[0]**2)**2 + (1.0 - x[0])**2

def residual_gn(x):
    """
    r1 = 10*(x2 - x1^2),  r2 = (1 - x1)
    => r1^2 + r2^2 = Rosenbrock(x)
    """
    return np.array([10.0*(x[1] - x[0]**2),
                     (1.0  - x[0])])

def compute_jacobian(xn, r, feval):
    """Forward finite-difference Jacobian. Returns J, updated feval."""
    e   = 1e-8
    nr  = len(r)
    np_ = len(xn)
    J   = np.zeros((nr, np_))
    for i in range(np_):
        xtmp     = xn.copy()
        xtmp[i] += e
        J[:, i]  = (residual_gn(xtmp) - r) / e
        feval   += 1
    return J, feval

# ── Gauss-Newton ──────────────────────────────────────────────────────────────
def gauss_newton(x0, alpha, max_iter=1_000_000, timeout=120):
    e       = 1e-8
    xn      = np.array(x0, dtype=float)
    r0      = residual_gn(xn)
    path      = [xn.copy()]
    residuals = [r0.copy()]
    feval   = 1
    fail    = False
    log     = []
    t_start = time.time()

    def log_row(xn, r, label=""):
        log.append(f"{label}  x1={xn[0]:10.6f}  x2={xn[1]:10.6f}"
                   f"  SSR={np.dot(r,r):.6e}")

    c = 1
    while True:
        if time.time() - t_start > timeout:
            log.append("⚠ Timeout (120 s) — stopping.")
            fail = True; break

        r = residual_gn(xn);  feval += 1
        residuals[-1] = r.copy()

        if alpha == 99:
            log_row(xn, r)
        elif c % 100 == 0:
            log_row(xn, r, f"iter {c:6d}")

        J, feval = compute_jacobian(xn, r, feval)

        JtJ = J.T @ J
        Jtr = J.T @ r
        try:
            dx = -np.linalg.solve(JtJ, Jtr)
        except np.linalg.LinAlgError:
            log.append("⚠ Singular Jacobian — stopping.")
            fail = True; break

        if alpha == 99:
            a = 2.0
            for _ in range(100):
                a *= 0.5
                rx_new = residual_gn(xn + a * dx);  feval += 1
                if np.all(np.abs(rx_new) <= np.abs(r)):
                    log.append(f"    α (taken) = {a:.2e}"); break
                else:
                    log.append(f"    α (tried) = {a:.2e}")
        else:
            a = float(alpha)

        xn = xn + a * dx
        path.append(xn.copy())
        residuals.append(residual_gn(xn).copy());  feval += 1

        if np.max(np.abs(dx)) < 1e-6:
            log_row(xn, residuals[-1], f"iter {c:6d} ✓ converged"); break
        if np.any(np.isnan(xn)):
            log.append("⚠ NaN — stopping."); fail = True; break
        if c > max_iter:
            log.append("⚠ Max iterations reached."); fail = True; break
        c += 1

    return np.array(path), np.array(residuals), c, feval, fail, log

# ── Levenberg-Marquardt ───────────────────────────────────────────────────────
def levenberg_marquardt(x0, gamma_mode, gamma_fixed,
                        gamma_init, nu_up, nu_dn,
                        max_iter=1_000_000, timeout=120):
    """
    Search direction: dx = -(J'J + gamma*I)^{-1} J'r

    gamma_mode : 'fixed' | 'adaptive'
    gamma_fixed: value used when mode='fixed'
    gamma_init : initial gamma for adaptive mode
    nu_up      : factor to increase gamma when step rejected (>1)
    nu_dn      : factor to decrease gamma when step accepted (<1)
    """
    xn      = np.array(x0, dtype=float)
    np_     = len(xn)
    r0      = residual_gn(xn)
    path      = [xn.copy()]
    residuals = [r0.copy()]
    gammas    = []
    feval   = 1
    fail    = False
    log     = []
    t_start = time.time()

    gamma = gamma_init if gamma_mode == "adaptive" else gamma_fixed

    def log_row(xn, r, g, label=""):
        log.append(f"{label}  x1={xn[0]:10.6f}  x2={xn[1]:10.6f}"
                   f"  SSR={np.dot(r,r):.6e}  γ={g:.3e}")

    c = 1
    while True:
        if time.time() - t_start > timeout:
            log.append("⚠ Timeout (120 s) — stopping.")
            fail = True; break

        r = residual_gn(xn);  feval += 1
        residuals[-1] = r.copy()

        if c % 100 == 0 or gamma_mode == "adaptive":
            log_row(xn, r, gamma, f"iter {c:6d}")

        J, feval = compute_jacobian(xn, r, feval)

        # LM search direction
        JtJ = J.T @ J
        Jtr = J.T @ r
        A   = JtJ + gamma * np.eye(np_)
        try:
            dx = -np.linalg.solve(A, Jtr)
        except np.linalg.LinAlgError:
            log.append("⚠ Singular (JᵀJ + γI) — stopping.")
            fail = True; break

        xn_new   = xn + dx
        r_new    = residual_gn(xn_new);  feval += 1
        ssr_old  = float(np.dot(r, r))
        ssr_new  = float(np.dot(r_new, r_new))
        gammas.append(gamma)

        if gamma_mode == "adaptive":
            if ssr_new < ssr_old:
                # step accepted: move and decrease gamma (toward GN)
                xn    = xn_new
                gamma = max(gamma * nu_dn, 1e-10)
                path.append(xn.copy())
                residuals.append(r_new.copy())
                log.append(f"    ✓ step accepted  SSR {ssr_old:.4e}→{ssr_new:.4e}"
                           f"  γ→{gamma:.3e}")
            else:
                # step rejected: stay, increase gamma (toward SD)
                gamma = min(gamma * nu_up, 1e10)
                path.append(xn.copy())        # no movement
                residuals.append(r.copy())
                log.append(f"    ✗ step rejected  SSR {ssr_new:.4e}>{ssr_old:.4e}"
                           f"  γ→{gamma:.3e}")
        else:
            # fixed gamma: always accept
            xn = xn_new
            path.append(xn.copy())
            residuals.append(r_new.copy())

        if np.max(np.abs(dx)) < 1e-6:
            log_row(xn, residuals[-1], gamma, f"iter {c:6d} ✓ converged"); break
        if np.any(np.isnan(xn)):
            log.append("⚠ NaN — stopping."); fail = True; break
        if c > max_iter:
            log.append("⚠ Max iterations reached."); fail = True; break
        c += 1

    return (np.array(path), np.array(residuals),
            np.array(gammas), c, feval, fail, log)

# ── response surface ──────────────────────────────────────────────────────────
@st.cache_data
def compute_surface(x1_range, x2_range, n=300):
    x1 = np.linspace(*x1_range, n)
    x2 = np.linspace(*x2_range, n)
    X1, X2 = np.meshgrid(x1, x2)
    F = 100*(X2 - X1**2)**2 + (1 - X1)**2
    return x1, x2, X1, X2, F

# ── shared plot helpers ───────────────────────────────────────────────────────
def _contour_panels(fig, axes, path, fail, title_prefix):
    _, _, X1, X2, F = compute_surface((-2, 2), (-1, 3))
    for ax, (log_scale, suffix) in zip(
        axes, [(False, "linear contours"), (True, "log contours")]
    ):
        levels = (np.exp(np.linspace(0.001, np.log(F.max()), 60))
                  if log_scale else 200)
        cs = ax.contour(X1, X2, F, levels=levels, cmap="viridis")
        fig.colorbar(cs, ax=ax, fraction=0.046, pad=0.04)
        if not fail:
            ax.plot(path[:, 0], path[:, 1],
                    color=ORANGE, ls="--", marker="o",
                    markersize=3, lw=1.2, label="search path")
            ax.plot(*path[0],  color="green", marker="o", ms=8,
                    zorder=5, label="start")
            ax.plot(*path[-1], color=ORANGE,  marker="*", ms=12,
                    zorder=5, label="end")
        ax.plot(1, 1, color="red", marker="+", ms=12, mew=2,
                zorder=6, label="minimum (1,1)")
        ax.set_xlabel("x₁", fontsize=11)
        ax.set_ylabel("x₂", fontsize=11)
        ax.set_title(f"{title_prefix}  ({suffix})", fontsize=10)
        ax.legend(fontsize=8, frameon=True,
                  facecolor="white", edgecolor=GRAY)
        ax.set_xlim(-2, 2); ax.set_ylim(-1, 3)

def plot_results_gn(path, fail, alpha, n_iter):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    a_label   = "line search" if alpha == 99 else f"α={alpha}"
    _contour_panels(fig, axes, path, fail,
                    f"Gauss-Newton  |  {a_label}  |  {n_iter} iter")
    fig.tight_layout()
    return fig

# ── Simplex (Nelder-Mead) ─────────────────────────────────────────────────────
def simplex_nelder_mead(x0, alpha=1.0, beta=2.0, gamma=0.5,
                        max_iter=10_000, timeout=120):
    """
    Nelder-Mead simplex translated from simplexFuncDesktop2026.m.

    alpha: reflection coefficient (default 1)
    beta:  expansion coefficient  (default 2)
    gamma: contraction coefficient (default 0.5)
    """
    xn = np.array(x0, dtype=float)

    # Initial simplex: 5% perturbation per dimension (absolute fallback for zero)
    s0 = xn[0] * 1.05 if xn[0] != 0.0 else 0.05
    s1 = xn[1] * 1.05 if xn[1] != 0.0 else 0.05
    simplex = np.array([xn.copy(), [s0, xn[1]], [xn[0], s1]], dtype=float)

    f      = np.array([optim_func(simplex[i]) for i in range(3)])
    sx_hist = [simplex.copy()]
    f_hist  = [f.copy()]
    feval   = 3
    fail    = False
    log     = []
    t_start = time.time()

    c = 1
    while True:
        if time.time() - t_start > timeout:
            log.append("⚠ Timeout (120 s) — stopping.")
            fail = True; break

        worst_idx = int(np.argmax(f))
        best_val  = float(np.min(f))
        mask      = np.ones(3, dtype=bool);  mask[worst_idx] = False

        g    = np.mean(simplex[mask], axis=0)
        R    = g + alpha * (g - simplex[worst_idx])
        rNew = optim_func(R);  feval += 1

        if rNew < best_val:
            # Best so far: try expand
            E     = g + beta * (g - simplex[worst_idx])
            rNewE = optim_func(E);  feval += 1
            if rNewE < rNew:
                simplex[worst_idx] = E;  f[worst_idx] = rNewE
                log.append(f"iter {c:6d}  E     f={rNewE:.6e}")
            else:
                simplex[worst_idx] = R;  f[worst_idx] = rNew
                log.append(f"iter {c:6d}  R-E   f={rNew:.6e}")

        elif rNew < float(np.max(f[mask])):
            # Better than second-worst: accept reflection
            simplex[worst_idx] = R;  f[worst_idx] = rNew
            log.append(f"iter {c:6d}  R     f={rNew:.6e}")

        else:
            # Contract
            if rNew < f[worst_idx]:
                C = g + gamma * (g - simplex[worst_idx])   # outside
                log.append(f"iter {c:6d}  C+    γ={gamma}")
            else:
                C = g - gamma * (g - simplex[worst_idx])   # inside
                log.append(f"iter {c:6d}  C-    γ={gamma}")

            rNewC = optim_func(C);  feval += 1
            if rNewC < f[worst_idx]:
                simplex[worst_idx] = C;  f[worst_idx] = rNewC
            else:
                log.append("⚠ No further improvement — stopping.")
                break

        sx_hist.append(simplex.copy())
        f_hist.append(f.copy())

        if np.sum(np.abs(f_hist[-1] - f_hist[-2])) < 1e-7:
            log.append(f"iter {c:6d} ✓ converged"); break

        if c > max_iter:
            log.append("⚠ Max iterations reached."); fail = True; break
        c += 1

    best_idx = int(np.argmin(f))
    return sx_hist, f_hist, simplex[best_idx], float(f[best_idx]), c, feval, fail, log


def plot_results_lm(path, fail, gamma_mode, gamma_val, n_iter):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    g_label   = f"γ adaptive (init={gamma_val})" if gamma_mode == "adaptive" \
                else f"γ fixed={gamma_val}"
    _contour_panels(fig, axes, path, fail,
                    f"Levenberg-Marquardt  |  {g_label}  |  {n_iter} iter")
    fig.tight_layout()
    return fig

def plot_results_simplex(sx_hist, best_x, fail, alpha, beta, gamma, n_iter):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    _, _, X1, X2, F = compute_surface((-2, 2), (-1, 3))
    for ax, (log_scale, suffix) in zip(
        axes, [(False, "linear contours"), (True, "log contours")]
    ):
        levels = (np.exp(np.linspace(0.001, np.log(F.max()), 60))
                  if log_scale else 200)
        cs = ax.contour(X1, X2, F, levels=levels, cmap="viridis")
        fig.colorbar(cs, ax=ax, fraction=0.046, pad=0.04)
        if not fail and len(sx_hist) > 1:
            # Trail of last 10 simplexes in blue
            n_trail = min(10, len(sx_hist) - 1)
            for i in range(len(sx_hist) - 1 - n_trail, len(sx_hist) - 1):
                s = sx_hist[i]
                tri = np.vstack([s, s[0]])
                ax.plot(tri[:, 0], tri[:, 1], "-", color=BLUE, alpha=0.3, lw=0.8)
            # Final simplex in orange
            s_f = sx_hist[-1]
            tri_f = np.vstack([s_f, s_f[0]])
            ax.plot(tri_f[:, 0], tri_f[:, 1], "-o", color=ORANGE,
                    lw=2, ms=5, label="final simplex")
            ax.plot(*sx_hist[0][0], color="green", marker="o",
                    ms=8, zorder=5, label="start x₀")
            ax.plot(*best_x, color=ORANGE, marker="*",
                    ms=12, zorder=5, label=f"best ({best_x[0]:.4f}, {best_x[1]:.4f})")
        ax.plot(1, 1, color="red", marker="+", ms=12, mew=2, zorder=6, label="minimum (1,1)")
        ax.set_xlabel("x₁", fontsize=11)
        ax.set_ylabel("x₂", fontsize=11)
        ax.set_title(
            f"Simplex  |  α={alpha} β={beta} γ={gamma}  |  {n_iter} iter  ({suffix})",
            fontsize=10
        )
        ax.legend(fontsize=8, frameon=True, facecolor="white", edgecolor=GRAY)
        ax.set_xlim(-2, 2); ax.set_ylim(-1, 3)
    fig.tight_layout()
    return fig


def plot_convergence_simplex(sx_hist, f_hist):
    best_f = [float(np.min(fh)) for fh in f_hist]
    best_x = np.array([sx_hist[i][int(np.argmin(f_hist[i]))]
                       for i in range(len(sx_hist))])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].semilogy(best_f, color=BLUE, lw=1.5)
    axes[0].set_xlabel("iteration", fontsize=11)
    axes[0].set_ylabel("f(best)  (log scale)", fontsize=11)
    axes[0].set_title("Convergence — best f value", fontsize=11)
    axes[0].spines[["top", "right"]].set_visible(False)
    axes[1].plot(best_x[:, 0], color=BLUE,   lw=1.5, label="x₁ (best vertex)")
    axes[1].plot(best_x[:, 1], color=ORANGE, lw=1.5, label="x₂ (best vertex)")
    axes[1].axhline(1, color=GRAY, ls="--", lw=1, label="true minimum = 1")
    axes[1].set_xlabel("iteration", fontsize=11)
    axes[1].set_ylabel("parameter value", fontsize=11)
    axes[1].set_title("Parameter convergence (best vertex)", fontsize=11)
    axes[1].legend(fontsize=9, frameon=True, facecolor="white", edgecolor=GRAY)
    axes[1].spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def plot_convergence(path, residuals, extra_series=None):
    """
    extra_series: dict with label->array to plot in a third panel (e.g. gamma)
    """
    ssr  = np.array([np.dot(r, r) for r in residuals])
    ncols = 3 if extra_series else 2
    fig, axes = plt.subplots(1, ncols, figsize=(6*ncols, 4))

    axes[0].semilogy(ssr, color=BLUE, lw=1.5)
    axes[0].set_xlabel("iteration", fontsize=11)
    axes[0].set_ylabel("SSR  (log scale)", fontsize=11)
    axes[0].set_title("Convergence — SSR", fontsize=11)
    axes[0].spines[["top","right"]].set_visible(False)

    axes[1].plot(path[:, 0], color=BLUE,   lw=1.5, label="x₁")
    axes[1].plot(path[:, 1], color=ORANGE, lw=1.5, label="x₂")
    axes[1].axhline(1, color=GRAY, ls="--", lw=1, label="true minimum = 1")
    axes[1].set_xlabel("iteration", fontsize=11)
    axes[1].set_ylabel("parameter value", fontsize=11)
    axes[1].set_title("Parameter convergence", fontsize=11)
    axes[1].legend(fontsize=9, frameon=True,
                   facecolor="white", edgecolor=GRAY)
    axes[1].spines[["top","right"]].set_visible(False)

    if extra_series:
        for label, arr in extra_series.items():
            axes[2].semilogy(arr, lw=1.5, label=label)
        axes[2].set_xlabel("iteration", fontsize=11)
        axes[2].set_ylabel("γ  (log scale)", fontsize=11)
        axes[2].set_title("Damping parameter γ", fontsize=11)
        axes[2].legend(fontsize=9, frameon=True,
                       facecolor="white", edgecolor=GRAY)
        axes[2].spines[["top","right"]].set_visible(False)

    fig.tight_layout()
    return fig

def plot_simplex_frame(sx_hist, f_hist, frame, total_frames):
    """One animation frame: global overview (left) + auto-zoomed current simplex (right)."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    _, _, X1, X2, F = compute_surface((-2, 2), (-1, 3))

    current  = sx_hist[frame]
    best_idx = int(np.argmin(f_hist[frame]))

    # Zoom bounding box centred on current simplex
    cx = current[:, 0];  cy = current[:, 1]
    dx = max(cx.max() - cx.min(), 0.05)
    dy = max(cy.max() - cy.min(), 0.05)
    pad = 1.5
    xlim_z = (max(-2.5, cx.min() - pad * dx), min(2.5, cx.max() + pad * dx))
    ylim_z = (max(-1.5, cy.min() - pad * dy), min(3.5, cy.max() + pad * dy))

    for ax, (zoom, suffix) in zip(
        axes,
        [(False, f"global  ({frame + 1}/{total_frames})"),
         (True,  f"zoomed  ({frame + 1}/{total_frames})")]
    ):
        levels = np.exp(np.linspace(0.001, np.log(F.max()), 60))
        cs = ax.contour(X1, X2, F, levels=levels, cmap="viridis")
        fig.colorbar(cs, ax=ax, fraction=0.046, pad=0.04)

        # Fading trail of last 10 simplexes
        n_trail = min(10, frame)
        for i in range(max(0, frame - n_trail), frame):
            s   = sx_hist[i]
            tri = np.vstack([s, s[0]])
            alpha_val = 0.1 + 0.2 * (i - max(0, frame - n_trail)) / max(1, n_trail)
            ax.plot(tri[:, 0], tri[:, 1], "-", color=BLUE, alpha=alpha_val, lw=0.8)

        # Current simplex triangle
        tri = np.vstack([current, current[0]])
        ax.plot(tri[:, 0], tri[:, 1], "-o", color=ORANGE, lw=2.5, ms=7,
                label=f"simplex (iter {frame})")

        # Best vertex
        ax.plot(*current[best_idx], "*", color=GREEN, ms=12, zorder=5,
                label=f"best  f={f_hist[frame][best_idx]:.4e}")

        # True minimum
        ax.plot(1, 1, "r+", ms=12, mew=2, zorder=6, label="min (1,1)")

        ax.set_xlabel("x₁", fontsize=11)
        ax.set_ylabel("x₂", fontsize=11)
        ax.set_title(f"Simplex — {suffix}", fontsize=10)
        ax.legend(fontsize=8, frameon=True, facecolor="white", edgecolor=GRAY)

        if zoom:
            ax.set_xlim(*xlim_z);  ax.set_ylim(*ylim_z)
        else:
            ax.set_xlim(-2, 2);    ax.set_ylim(-1, 3)

    fig.tight_layout()
    return fig


# ── STREAMLIT UI ──────────────────────────────────────────────────────────────
st.title("Optimisation / Local Search Methods — Rosenbrock benchmark")
st.markdown(
    "**Function:** f(x₁, x₂) = 100·(x₂ − x₁²)² + (1 − x₁)²  ·  "
    "**Minimum:** f(1,1) = 0  ·  "
    "**Residuals:** r₁ = 10·(x₂ − x₁²),  r₂ = (1 − x₁)"
)

# ── shared sidebar ─────────────────────────────────────────────────────────────
st.sidebar.header("Starting point")
x1_0 = st.sidebar.number_input("x₁₀", value=-2.0, step=0.5)
x2_0 = st.sidebar.number_input("x₂₀", value= 2.0, step=0.5)

# ── tabs ───────────────────────────────────────────────────────────────────────
tab_gn, tab_lm, tab_sx = st.tabs([
    "Gauss-Newton",
    "Levenberg-Marquardt",
    "Simplex",
])

# ════════════════════════════════════════════════════════════════════════════════
with tab_gn:
    st.markdown(
        "**Search direction:** dx = −(JᵀJ)⁻¹ Jᵀr  ·  "
        "Pure Gauss-Newton step with fixed α or backtracking line search."
    )
    col_ctrl, col_plot = st.columns([1, 3])

    with col_ctrl:
        alpha_mode = st.radio("Step size", ["Fixed α", "Line search"],
                              key="gn_alpha_mode")
        if alpha_mode == "Fixed α":
            alpha = st.number_input("α value", value=0.001,
                                    min_value=1e-6, max_value=1.0,
                                    format="%.4f", key="gn_alpha")
        else:
            alpha = 99
        run_gn = st.button("▶ Run Gauss-Newton", type="primary", key="btn_gn")

    with col_plot:
        if run_gn:
            with st.spinner("Running Gauss-Newton…"):
                path_gn, res_gn, n_gn, feval_gn, fail_gn, log_gn = \
                    gauss_newton(x0=[x1_0, x2_0], alpha=alpha)

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Iterations",           n_gn)
            c2.metric("Function evaluations", feval_gn)
            c3.metric("Final x₁", f"{path_gn[-1,0]:.6f}")
            c4.metric("Final x₂", f"{path_gn[-1,1]:.6f}")

            if fail_gn:
                st.warning("Did not converge — check log.")
            else:
                st.success(f"Converged ✓   SSR = "
                           f"{np.dot(res_gn[-1],res_gn[-1]):.4e}")

            st.subheader("Response surface & search path")
            fig1 = plot_results_gn(path_gn, fail_gn, alpha, n_gn)
            st.pyplot(fig1, use_container_width=True); plt.close(fig1)

            st.subheader("Convergence")
            fig2 = plot_convergence(path_gn, res_gn)
            st.pyplot(fig2, use_container_width=True); plt.close(fig2)

            with st.expander("Iteration log", expanded=False):
                st.code("\n".join(log_gn), language=None)
        else:
            st.info("Configure settings and click **▶ Run Gauss-Newton**.")

# ════════════════════════════════════════════════════════════════════════════════
with tab_lm:
    st.markdown(
        "**Search direction:** dx = −(JᵀJ + γI)⁻¹ Jᵀr  ·  "
        "γ→0 recovers Gauss-Newton; γ→∞ recovers steepest descent."
    )
    col_ctrl, col_plot = st.columns([1, 3])

    with col_ctrl:
        gamma_mode = st.radio(
            "γ control",
            ["Fixed γ", "Adaptive γ"],
            key="lm_gamma_mode"
        )

        if gamma_mode == "Fixed γ":
            gamma_fixed = st.number_input(
                "γ value", value=0.01,
                min_value=1e-10, max_value=1.0,
                format="%.4f", key="lm_gamma_fixed"
            )
            gamma_init = gamma_fixed
            nu_up = 2.0; nu_dn = 0.5     # unused in fixed mode
            st.caption("γ=0 → Gauss-Newton  ·  large γ → steepest descent")
        else:
            gamma_init = st.number_input(
                "Initial γ", value=0.01,
                min_value=1e-10, max_value=100.0,
                format="%.4f", key="lm_gamma_init"
            )
            nu_up = st.number_input(
                "Scale up (rejected step)", value=2.0,
                min_value=1.01, max_value=100.0,
                format="%.2f", key="lm_nu_up",
                help="Multiply γ by this when step is rejected (>1, increases damping)"
            )
            nu_dn = st.number_input(
                "Scale down (accepted step)", value=0.5,
                min_value=0.01, max_value=0.99,
                format="%.2f", key="lm_nu_dn",
                help="Multiply γ by this when step is accepted (<1, reduces damping)"
            )
            gamma_fixed = gamma_init
            st.caption(
                "Step accepted → γ × scale-down (toward GN)  \n"
                "Step rejected → γ × scale-up (toward SD)"
            )

        run_lm = st.button("▶ Run LM", type="primary", key="btn_lm")

    with col_plot:
        if run_lm:
            with st.spinner("Running Levenberg-Marquardt…"):
                path_lm, res_lm, gammas, n_lm, feval_lm, fail_lm, log_lm = \
                    levenberg_marquardt(
                        x0=[x1_0, x2_0],
                        gamma_mode="adaptive" if gamma_mode == "Adaptive γ"
                                   else "fixed",
                        gamma_fixed=gamma_fixed,
                        gamma_init=gamma_init,
                        nu_up=nu_up,
                        nu_dn=nu_dn,
                    )

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Iterations",           n_lm)
            c2.metric("Function evaluations", feval_lm)
            c3.metric("Final x₁", f"{path_lm[-1,0]:.6f}")
            c4.metric("Final x₂", f"{path_lm[-1,1]:.6f}")

            if fail_lm:
                st.warning("Did not converge — check log.")
            else:
                st.success(f"Converged ✓   SSR = "
                           f"{np.dot(res_lm[-1],res_lm[-1]):.4e}")

            st.subheader("Response surface & search path")
            fig3 = plot_results_lm(
                path_lm, fail_lm,
                "adaptive" if gamma_mode == "Adaptive γ" else "fixed",
                gamma_init, n_lm
            )
            st.pyplot(fig3, use_container_width=True); plt.close(fig3)

            st.subheader("Convergence")
            extra = {"γ": gammas} if (gamma_mode == "Adaptive γ"
                                      and len(gammas) > 0) else None
            fig4 = plot_convergence(path_lm, res_lm, extra_series=extra)
            st.pyplot(fig4, use_container_width=True); plt.close(fig4)

            with st.expander("Iteration log", expanded=False):
                st.code("\n".join(log_lm), language=None)
        else:
            st.info("Configure settings and click **▶ Run LM**.")

def _sx_animation():
    """Frame explorer — slider selects the iteration to display."""
    res = st.session_state.sx_results
    if res is None:
        return

    total_frames = len(res["sx_hist"])
    frame = st.slider("Iteration", min_value=0, max_value=total_frames - 1,
                      value=0, key="sx_frame_slider")

    fig_a = plot_simplex_frame(res["sx_hist"], res["fx_hist"], frame, total_frames)
    st.pyplot(fig_a, use_container_width=True)
    plt.close(fig_a)


# ════════════════════════════════════════════════════════════════════════════════
with tab_sx:
    st.markdown(
        "**Derivative-free method.**  Maintains a simplex (triangle in 2D) and "
        "iteratively reflects, expands, or contracts it toward the minimum.  "
        "No gradient or Jacobian required."
    )

    if "sx_results" not in st.session_state:
        st.session_state.sx_results = None

    col_ctrl, col_plot = st.columns([1, 3])

    with col_ctrl:
        alpha_sx = st.number_input(
            "α  (reflection)", value=1.0,
            min_value=0.1, max_value=5.0, format="%.2f", key="sx_alpha",
            help="Reflection coefficient (default 1)"
        )
        beta_sx = st.number_input(
            "β  (expansion)", value=2.0,
            min_value=1.01, max_value=10.0, format="%.2f", key="sx_beta",
            help="Expansion coefficient (default 2, must be > α)"
        )
        gamma_sx = st.number_input(
            "γ  (contraction)", value=0.5,
            min_value=0.01, max_value=0.99, format="%.2f", key="sx_gamma",
            help="Contraction coefficient (default 0.5, must be in (0, 1))"
        )
        st.caption(
            "Initial simplex: x₀, [x₁₀×1.05, x₂₀], [x₁₀, x₂₀×1.05]  \n"
            "Steps: R=reflect  E=expand  C±=contract"
        )
        run_sx = st.button("▶ Run Simplex", type="primary", key="btn_sx")

    with col_plot:
        if run_sx:
            with st.spinner("Running Simplex…"):
                _sh, _fh, _bx, _bf, _n, _fe, _fail, _log = simplex_nelder_mead(
                    x0=[x1_0, x2_0], alpha=alpha_sx, beta=beta_sx, gamma=gamma_sx,
                )
            st.session_state.sx_results = dict(
                sx_hist=_sh, fx_hist=_fh, best_x=_bx, best_f=_bf,
                n=_n, feval=_fe, fail=_fail, log=_log,
                alpha=alpha_sx, beta=beta_sx, gamma=gamma_sx,
            )
            st.session_state.sx_anim_running = False
            st.session_state.sx_anim_frame   = 0

        if st.session_state.sx_results is not None:
            res = st.session_state.sx_results

            # ── metrics ───────────────────────────────────────────────────────
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Iterations",           res["n"])
            c2.metric("Function evaluations", res["feval"])
            c3.metric("Final x₁", f"{res['best_x'][0]:.6f}")
            c4.metric("Final x₂", f"{res['best_x'][1]:.6f}")
            c5.metric("f(best)",  f"{res['best_f']:.4e}")

            if res["fail"]:
                st.warning("Did not converge — check log.")
            else:
                st.success(f"Converged ✓   f = {res['best_f']:.4e}")

            # ── static summary plots ───────────────────────────────────────────
            st.subheader("Response surface & simplex evolution")
            fig5 = plot_results_simplex(
                res["sx_hist"], res["best_x"], res["fail"],
                res["alpha"], res["beta"], res["gamma"], res["n"]
            )
            st.pyplot(fig5, use_container_width=True); plt.close(fig5)

            st.subheader("Convergence")
            fig6 = plot_convergence_simplex(res["sx_hist"], res["fx_hist"])
            st.pyplot(fig6, use_container_width=True); plt.close(fig6)

            with st.expander("Iteration log", expanded=False):
                st.code("\n".join(res["log"]), language=None)

        else:
            st.info("Configure settings and click **▶ Run Simplex**.")

    # ── step-by-step explorer (outside columns so full width is always known) ──
    if st.session_state.sx_results is not None:
        st.subheader("Step-by-step explorer")
        _sx_animation()
