"""
An isometric-bending Freedericksz transition for tangential nematic order on skin.

Reference patch: flat rectangle, x in [0,Lx] (bending axis), y in [0,W] (transverse).
Isometric bending about the x-axis onto a cylinder of radius R:

  - intrinsic metric unchanged (flat):  K_G = 0, spin connection omega_a = 0
  - second fundamental form   b_ab      = diag(0, 1/R)   in the frame (e_x, e_y)
  - traceless part            btilde_ab = diag(-1/(2R), +1/(2R))

The entire intrinsic sector is therefore BLIND to this deformation family:
any orientational response measures an extrinsic coupling.

Couplings compared (psi = S exp(2 i phi) the spin-2 field, Re psi = S cos 2phi):

  linear     f = -lambda_b Q^{ab} b_ab     = (lambda_b /(2R))  Re psi
  quadratic  f = +lambda_2 (Q^{ab}b_ab)^2  = (lambda_2/(4R^2)) (Re psi)^2

Strong anchoring phi = 0 (along the bending axis) at y = 0, W.

RESULTS
  Both couplings give threshold  Lambda_c = pi^2, i.e. B = 1, where
      B_linear    = lambda_b W^2 / (pi^2 R  L S)
      B_quadratic = lambda_2 W^2 / (pi^2 R^2 L)
  Post-threshold branch in closed form:  B = 4 K(m)^2 / pi^2  with
      m = sin^2(phi_m)   [linear]        -> saturates at phi_m = 90 deg
      m = sin^2(2 phi_m) [quadratic]     -> saturates at phi_m = 45 deg
  Width scaling of the critical radius:  R_c ~ W^2 (linear),  R_c ~ W (quadratic).

Outputs: fig_geometry.pdf, fig_bifurcation.pdf, fig_profiles.pdf, fig_scaling.pdf,
results.json
"""

import json
import numpy as np
from scipy.special import ellipk
from scipy.optimize import brentq
from scipy.linalg import solve_banded
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "figure.dpi": 200, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
})

R = {}

# ---------------------------------------------------------------------------
# 1. Exact post-threshold branch
# ---------------------------------------------------------------------------
# Reduced constant-amplitude functional, u = y/W:
#   linear     phi_uu = -(Lam /2) sin 2phi
#   quadratic  phi_uu = -(Lam2/4) sin 4phi
# First integral + pendulum substitution gives, for both,
#   Lam = 4 K(m)^2   with m = sin^2(phi_m) [linear], sin^2(2 phi_m) [quadratic].

def B_of_phimax_linear(phi_m):
    return 4.0 * ellipk(np.sin(phi_m) ** 2) ** 2 / np.pi ** 2


def B_of_phimax_quadratic(phi_m):
    return 4.0 * ellipk(np.sin(2.0 * phi_m) ** 2) ** 2 / np.pi ** 2


# verify the threshold limit analytically
R["B_at_phimax_to_zero_linear"] = float(B_of_phimax_linear(1e-7))
R["B_at_phimax_to_zero_quadratic"] = float(B_of_phimax_quadratic(1e-7))

phim_lin = np.linspace(1e-6, np.radians(89.4), 600)
phim_qua = np.linspace(1e-6, np.radians(44.7), 600)
Blin = B_of_phimax_linear(phim_lin)
Bqua = B_of_phimax_quadratic(phim_qua)


def phimax_at_B(B, quadratic=False):
    f = B_of_phimax_quadratic if quadratic else B_of_phimax_linear
    hi = np.radians(44.999) if quadratic else np.radians(89.999)
    if B <= 1.0:
        return 0.0
    return brentq(lambda p: f(p) - B, 1e-12, hi, xtol=1e-14)


# ---------------------------------------------------------------------------
# 2. Director profile by quadrature (linear coupling)
# ---------------------------------------------------------------------------
# sin phi = sin(phi_m) sin(theta);  u(phi) from the first integral.

def profile_linear(B, n=400):
    phi_m = phimax_at_B(B)
    if phi_m == 0.0:
        u = np.linspace(0, 1, n)
        return u, np.zeros_like(u)
    m = np.sin(phi_m) ** 2
    th = np.linspace(0.0, np.pi / 2, n)
    # u(theta) = F(theta|m) / (2 K(m))  on the rising half
    from scipy.special import ellipkinc
    u_half = ellipkinc(th, m) / (2.0 * ellipk(m))
    phi_half = np.arcsin(np.sqrt(m) * np.sin(th))
    u = np.concatenate([u_half, 1.0 - u_half[::-1][1:]])
    phi = np.concatenate([phi_half, phi_half[::-1][1:]])
    return u, phi


# ---------------------------------------------------------------------------
# 3. Independent check: full Landau-de Gennes relaxation, variable amplitude
# ---------------------------------------------------------------------------
# Real components p = S cos 2phi, q = S sin 2phi.
#   F = int [ (a/2)(p^2+q^2) + (b/4)(p^2+q^2)^2 + (K/2)(p'^2+q'^2) + c p ] dy
# with c = lambda_b/(2R).  Threshold  c_c = pi^2 K S0 / W^2,  so c = B c_c.
# Correlation length xi = sqrt(K/|a|) = 1; W = 20 xi gives scale separation.

def _banded(n, dy, dt, K):
    """(I - dt K d_yy) with Dirichlet rows at both ends, in banded storage."""
    r = dt * K / dy ** 2
    ab = np.zeros((3, n))
    ab[1, :] = 1.0 + 2.0 * r
    ab[0, 1:] = -r
    ab[2, :-1] = -r
    ab[1, 0] = ab[1, -1] = 1.0
    ab[0, 1] = 0.0
    ab[2, -2] = 0.0
    return ab


def _step(p, q, dy, dt, a, b, K, c, S0, n_steps):
    """Semi-implicit: Laplacian implicit (tridiagonal), reaction explicit."""
    ab = _banded(p.size, dy, dt, K)
    for _ in range(n_steps):
        m2 = p ** 2 + q ** 2
        rp = p - dt * (a * p + b * m2 * p + c)
        rq = q - dt * (a * q + b * m2 * q)
        rp[0] = rp[-1] = S0
        rq[0] = rq[-1] = 0.0
        p = solve_banded((1, 1), ab, rp)
        q = solve_banded((1, 1), ab, rq)
    return p, q


def relax_LdG(B, W=30.0, dy_target=0.1, a=-1.0, b=1.0, K=1.0,
              t_end=None, q_seed=1e-2, seed=0, record_growth=False):
    """Gradient-flow relaxation. xi = sqrt(K/|a|) = 1 sets the unit of length."""
    S0 = np.sqrt(-a / b)
    c = B * np.pi ** 2 * K * S0 / W ** 2
    n = int(round(W / dy_target)) + 1
    y = np.linspace(0.0, W, n)
    dy = y[1] - y[0]
    dt = 0.05                      # limited by the explicit reaction term only
    if t_end is None:
        t_end = 25.0 * W ** 2 / (np.pi ** 2 * K)
    n_steps = int(t_end / dt)
    rng = np.random.default_rng(seed)
    p = S0 * np.ones(n)
    q = q_seed * S0 * np.sin(np.pi * y / W) * (1.0 + 0.05 * rng.standard_normal(n))
    p[0] = p[-1] = S0; q[0] = q[-1] = 0.0

    if record_growth:
        # short run, track the amplitude of the fundamental mode
        chunk = max(1, n_steps // 60)
        ts, amps = [], []
        t = 0.0
        for _ in range(60):
            p, q = _step(p, q, dy, dt, a, b, K, c, S0, chunk)
            t += chunk * dt
            ts.append(t); amps.append(float(np.max(np.abs(q))))
        return np.array(ts), np.array(amps)

    p, q = _step(p, q, dy, dt, a, b, K, c, S0, n_steps)
    phi = 0.5 * np.arctan2(q, p)
    S = np.sqrt(p ** 2 + q ** 2)
    return y / W, phi, S / S0


# --- 3a. equilibrium branch, away from threshold ---------------------------
ldg_B = [1.5, 2.0, 2.5, 3.0]
ldg_mid, ldg_prof = [], {}
for B in ldg_B:
    u, phi, Sn = relax_LdG(B)
    ldg_mid.append(abs(float(phi[len(phi) // 2])))
    ldg_prof[B] = (u, np.abs(phi), Sn)
R["LdG_B_values"] = ldg_B
R["LdG_midplane_angle_deg"] = [float(np.degrees(m)) for m in ldg_mid]
R["exact_midplane_angle_deg"] = [float(np.degrees(phimax_at_B(B))) for B in ldg_B]
R["max_abs_error_deg_W30"] = float(max(
    abs(np.degrees(m) - np.degrees(phimax_at_B(B))) for m, B in zip(ldg_mid, ldg_B)))
R["max_relative_amplitude_change"] = float(
    max(np.max(np.abs(ldg_prof[B][2] - 1.0)) for B in ldg_B))

# --- 3b. threshold located from the linear growth rate ---------------------
# theory:  sigma(B) = (pi^2 K / W^2) (B - 1)
growth_B = np.linspace(0.6, 1.6, 11)
sigmas = []
W_g = 30.0
for B in growth_B:
    ts, amps = relax_LdG(B, W=W_g, t_end=1.5 * W_g ** 2 / (np.pi ** 2),
                         q_seed=1e-4, record_growth=True)
    k = slice(len(ts) // 3, None)
    sigmas.append(float(np.polyfit(ts[k], np.log(amps[k]), 1)[0]))
sigmas = np.array(sigmas)
fit = np.polyfit(growth_B, sigmas, 1)
R["growth_rate_slope_measured"] = float(fit[0])
R["growth_rate_slope_theory"] = float(np.pi ** 2 / W_g ** 2)
R["threshold_B_from_growth_rate"] = float(-fit[1] / fit[0])

# --- 3c. convergence of the constant-amplitude reduction in xi/W -----------
conv = []
for W in [10.0, 20.0, 40.0]:
    u, phi, Sn = relax_LdG(2.0, W=W)
    err = abs(np.degrees(abs(float(phi[len(phi) // 2]))) -
              np.degrees(phimax_at_B(2.0)))
    conv.append((W, err))
R["reduction_error_vs_W_at_B2_deg"] = [[float(w), float(e)] for w, e in conv]
R["reduction_error_loglog_slope"] = float(np.polyfit(
    np.log([c[0] for c in conv]), np.log([c[1] for c in conv]), 1)[0])

# --- 3d. intrinsic-only null ----------------------------------------------
_, phi_null, _ = relax_LdG(0.0)
R["intrinsic_only_max_angle_deg"] = float(np.degrees(np.max(np.abs(phi_null))))

# ---------------------------------------------------------------------------
# 4. Width scaling of the critical radius
# ---------------------------------------------------------------------------
W_grid = np.linspace(1.0, 6.0, 40)
L_el = S_amp = lam_b = lam_2 = 1.0
Rc_lin = lam_b * W_grid ** 2 / (np.pi ** 2 * L_el * S_amp)
Rc_qua = W_grid * np.sqrt(lam_2 / (np.pi ** 2 * L_el))
R["loglog_slope_Rc_vs_W_linear"] = float(np.polyfit(np.log(W_grid), np.log(Rc_lin), 1)[0])
R["loglog_slope_Rc_vs_W_quadratic"] = float(np.polyfit(np.log(W_grid), np.log(Rc_qua), 1)[0])

# ===========================================================================
# Figures
# ===========================================================================

fig = plt.figure(figsize=(6.6, 2.2))
for i, (Rad, ttl) in enumerate([(np.inf, r"flat  ($\tilde b_{ab}=0$)"),
                                (2.0, r"$R=2$"), (0.7, r"$R=0.7$")]):
    ax = fig.add_subplot(1, 3, i + 1, projection="3d")
    xx = np.linspace(0, 2.0, 30); ss = np.linspace(-1.0, 1.0, 40)
    X, Sg = np.meshgrid(xx, ss)
    if np.isinf(Rad):
        Y, Z = Sg, np.zeros_like(Sg)
    else:
        th = Sg / Rad
        Y, Z = Rad * np.sin(th), Rad * (np.cos(th) - 1.0)
    ax.plot_surface(X, Y, Z, color="#8fb8d8", alpha=0.9, linewidth=0, shade=True)
    ax.set_title(ttl, pad=-2)
    ax.set_box_aspect((2, 2, 1.2)); ax.set_axis_off()
    ax.view_init(elev=26, azim=-58)
fig.suptitle(r"Isometric family: $K_G\equiv 0$ throughout, only $\tilde b_{ab}$ changes",
             y=1.02)
fig.savefig("fig_geometry.pdf"); plt.close(fig)

fig, ax = plt.subplots(figsize=(3.4, 2.7))
ax.plot(Blin, np.degrees(phim_lin), "-", color="#1f4e79", lw=1.7,
        label=r"linear  $-\lambda_b Q^{ab}b_{ab}$")
ax.plot(Bqua, np.degrees(phim_qua), "-", color="#a33", lw=1.7,
        label=r"quadratic  $\lambda_2 (Q^{ab}b_{ab})^2$")
ax.plot(ldg_B, np.degrees(ldg_mid), "o", ms=4.5, mfc="none", mec="#1f4e79", mew=1.2,
        label="Landau--de Gennes")
ax.axhline(0, color="#555", lw=1.2, ls=(0, (4, 3)))
ax.axvline(1.0, color="#aaa", lw=0.8, ls=":")
ax.axhline(90, color="#1f4e79", lw=0.6, ls=":")
ax.axhline(45, color="#a33", lw=0.6, ls=":")
ax.text(1.06, 79, r"$B_c=1$", fontsize=7.5, color="#555")
ax.text(1.9, 3.0, "intrinsic-only prediction", fontsize=7.5, color="#555")
ax.set_xlabel(r"bending number $B$")
ax.set_ylabel(r"midplane angle $\phi_m$  [deg]")
ax.set_xlim(0.6, 3.05); ax.set_ylim(-5, 99)
ax.set_yticks([0, 15, 30, 45, 60, 75, 90])
ax.legend(frameon=False, loc="lower right", fontsize=7.0,
          bbox_to_anchor=(1.02, 0.06))
fig.savefig("fig_bifurcation.pdf"); plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5))
for B in [1.2, 1.6, 2.2, 3.0]:
    u, phi = profile_linear(B)
    axes[0].plot(u, np.degrees(phi), lw=1.5, label=f"$B={B:.1f}$")
axes[0].set_xlabel(r"$y/W$"); axes[0].set_ylabel(r"$\phi$  [deg]")
axes[0].set_title("director profile across the patch")
axes[0].legend(frameon=False, ncol=2, fontsize=7.2)
axes[1].plot(growth_B, np.array(sigmas) * W_g ** 2 / np.pi ** 2, "o", ms=4.5,
             mfc="none", mec="#1f4e79", mew=1.2, label="Landau--de Gennes")
xs = np.linspace(0.6, 1.6, 50)
axes[1].plot(xs, xs - 1.0, "-", color="#a33", lw=1.5,
             label=r"theory  $\sigma W^2/\pi^2 K = B-1$")
axes[1].axhline(0, color="#888", lw=0.7)
axes[1].axvline(1, color="#888", lw=0.7, ls=":")
axes[1].set_xlabel(r"bending number $B$")
axes[1].set_ylabel(r"scaled growth rate")
axes[1].set_title("threshold from linear growth rate")
axes[1].legend(frameon=False, fontsize=7.2, loc="upper left")
fig.savefig("fig_profiles.pdf"); plt.close(fig)

fig, ax = plt.subplots(figsize=(3.4, 2.6))
ax.loglog(W_grid, Rc_lin, "-", color="#1f4e79", lw=1.7,
          label=rf"linear:  slope $={R['loglog_slope_Rc_vs_W_linear']:.2f}$")
ax.loglog(W_grid, Rc_qua, "-", color="#a33", lw=1.7,
          label=rf"quadratic:  slope $={R['loglog_slope_Rc_vs_W_quadratic']:.2f}$")
ax.set_xlabel(r"patch width $W$"); ax.set_ylabel(r"critical radius $R_c$")
ax.set_title("width scaling separates the couplings")
ax.legend(frameon=False, loc="upper left", fontsize=7.5)
fig.savefig("fig_scaling.pdf"); plt.close(fig)

with open("results.json", "w") as fh:
    json.dump(R, fh, indent=2)
for k, v in R.items():
    print(f"{k}: {v}")
