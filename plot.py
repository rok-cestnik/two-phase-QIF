import numpy as np
from matplotlib import pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib import rcParams
from matplotlib.lines import Line2D
from scipy.ndimage import gaussian_filter1d
import os

# Parameters (same as simulation sim.c)
N = 1000000
vmin = -3
vmax = 13
J = 3.0
g = 0.05
T = 300000
dt = 0.0001
sampling = 40

# --- Load CSVs produced by sim.c ---
data_dir = "data"

def load_csv(path, complex_cols=False):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing file: {path}")
    if complex_cols:
        arr = np.loadtxt(path, delimiter=',', skiprows=1)
        return arr[:,0] + 1j*arr[:,1]
    else:
        return np.loadtxt(path, delimiter=',')

Rt   = load_csv(f"{data_dir}/Rt.csv")
Vt   = load_csv(f"{data_dir}/Vt.csv")
Qt   = load_csv(f"{data_dir}/Qt.csv", complex_cols=True)
Rt_M = load_csv(f"{data_dir}/Rt_M.csv")
Vt_M = load_csv(f"{data_dir}/Vt_M.csv")
vs = load_csv(f"{data_dir}/states/vs99.csv")
ps = load_csv(f"{data_dir}/states/ps99.csv")
vst  = np.loadtxt(f"{data_dir}/vst.csv", delimiter=',')

# -------- Time axis for downsampled series --------
Tn = min(len(Rt), len(Vt), len(Rt_M), len(Vt_M))
t  = np.arange(Tn) * (sampling * dt)

# -------- Figure: 4 vertical subplots --------
rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": ["Computer Modern"],
    "axes.labelsize": 24,
    "axes.titlesize": 24,
    "xtick.labelsize": 20,
    "ytick.labelsize": 20,
    "legend.fontsize": 20,
    "figure.titlesize": 26,
})
macro_clr = 'r'
micro_clr = 'b'
fig = plt.figure(figsize=(8, 10), constrained_layout=True)
gs  = GridSpec(nrows=4, ncols=1, figure=fig, height_ratios=[3, 6, 2.5, 2.5])

ax_hist = fig.add_subplot(gs[0, 0])
ax_vst  = fig.add_subplot(gs[1, 0], sharex=None)
ax_v   = fig.add_subplot(gs[2, 0], sharex=None)
ax_r   = fig.add_subplot(gs[3, 0])

# -------- Top: histogram of vs --------
ax_hist.hist(vs, bins=90, density=True, facecolor=micro_clr, edgecolor='k', linewidth=0.6, alpha=0.65)
ax_hist.set_ylabel(r'$\rho(v)$')
ax_hist.set_xlabel(r'$v$')
ax_hist.axvline(vmin, ls=':', c='k', lw=2, alpha=0.25)
ax_hist.axvline(vmax, ls=':', c='k', lw=2, alpha=0.25)
# Estimate complex order parameter Q from (vs, ps)
def estimate_Q_from_vs(vs, ps):
	v1s = [vs[i] if ps[i]==0 else v1_from_v2(vs[i]) for i in range(N)]
	zs = [(1+1j*v1s[i])/(1-1j*v1s[i]) for i in range(N)]
	Z = np.mean(zs)
	return 1j*(1-Z)/(1+Z)
def v2_from_v1(v1):
	return -vmin*vmax/v1 + vmin+vmax
def v1_from_v2(v2):
	return vmin*vmax/(vmin+vmax-v2)
Q = estimate_Q_from_vs(vs, ps)
W = v2_from_v1(Q).conjugate()
v_plot = np.linspace(vmin, vmax, 2000)
cauchy1 = (1/np.pi) * (Q.imag / ((v_plot - Q.real)**2 + Q.imag**2))
cauchy2 = (1/np.pi) * (W.imag / ((v_plot - W.real)**2 + W.imag**2))
ax_hist.plot(v_plot, cauchy1+cauchy2, color=macro_clr, lw=2.8, alpha=0.7, label='Analytic')
ax_hist.set_xticks([-3, 0, 3, 6, 9, 13])
ax_hist.set_xticklabels([r'$v_{\mathrm{min}}$', 0, 3, 6, 9, r'$v_{\mathrm{max}}$'])
# thicker frame lines
for spine in ax_hist.spines.values():
    spine.set_linewidth(1.5)

# --- Custom legend ---
legend_elements = [
    Line2D([0], [0], color='b', alpha=0.7, lw=10, label=r'microscopic Eqs.\ (17)'),
    Line2D([0], [0], color='r', alpha=0.7, lw=10, label=r'macroscopic Eqs.\ (18)')
]
ax_hist.legend(handles=legend_elements, loc='upper right', frameon=True, framealpha=1.0, facecolor='white', edgecolor='black', handlelength=2.5, handletextpad=0.8, borderpad=0.8)

# -------- Middle: 4 voltage traces from vst --------
rows, cols = vst.shape
Tn_vst = min(cols, Tn)
pick = [525, 1468, 8531, 9478]
etas = [-6, -2, 2, 6]

t_v = np.arange(Tn_vst) * (sampling * dt)
for idx in pick:
    baseline = pick.index(idx)*17
    ax_vst.plot(t_v, [baseline for _ in range(len(t_v))], c='k', lw=1, alpha=0.5)
    ax_vst.plot(t_v, baseline + vst[idx, :Tn_vst], c='#5555FF', lw=2.5)
    ax_vst.text(26.5, baseline-4.9, r'$\eta_j =\ $'+str(etas[pick.index(idx)]), fontsize=20, color='k')

# Style: left spine only, no ticks
ax_vst.set_ylabel(r'$v_j$')
# hide all spines except left
for spine in ['top', 'right', 'bottom']:
	ax_vst.spines[spine].set_visible(False)
# style the left spine (the "y-axis line")
ax_vst.spines['left'].set_visible(True)
ax_vst.spines['left'].set_linewidth(1.5)
ax_vst.spines['left'].set_color('k')
# no ticks or tick labels
ax_vst.tick_params(left=False, labelleft=False, bottom=False, labelbottom=False)

# -------- Bottom: time series V micro & macro --------
ax_v.plot(t, Vt_M[:Tn], c=macro_clr, lw=7.0, alpha=0.6)
ax_v.plot(t, Vt[:Tn],   c=micro_clr, lw=2.6)
ax_v.set_ylabel(r'$V$')
ax_v.set_xticks([])
# thicker frame lines
for spine in ax_v.spines.values():
    spine.set_linewidth(1.5)
ax_v.set_ylim(bottom=0.4, top=1.2)
# ------------ Bottom: time series R micro & macro -------
Rt[0] = Rt[1] # first Rt entry is spurious
Rt_smooth = gaussian_filter1d(Rt, sigma=1.0)
ax_r.plot(t[1:], Rt_M[1:Tn], c=macro_clr, lw=7.0, alpha=0.6)
ax_r.plot(t[1:], Rt_smooth[1:Tn],   c=micro_clr, lw=1.1, alpha=0.9)
ax_r.set_ylabel(r'$R$')
ax_r.set_xlabel(r'$t$')
ax_r.set_xticks([0,10,20,30])
# thicker frame lines
for spine in ax_r.spines.values():
    spine.set_linewidth(1.5)
ax_r.set_ylim(bottom=0.12, top=0.36)

# --- subplot labels (a), (b), (c), (d) ---
ax_hist.text(0.016, 0.95, r'\textbf{(a)}', transform=ax_hist.transAxes, ha='left', va='top', fontsize=22)
ax_vst.text(0.016, 0.95, r'\textbf{(b)}', transform=ax_vst.transAxes, ha='left', va='top', fontsize=22)
ax_v.text(0.016, 0.93, r'\textbf{(c)}', transform=ax_v.transAxes, ha='left', va='top', fontsize=22)
ax_r.text(0.016, 0.93, r'\textbf{(d)}', transform=ax_r.transAxes, ha='left', va='top', fontsize=22)

# -------- Align time axes of middle & bottom --------
ax_vst.set_xlim(ax_r.get_xlim())
ax_v.set_xlim(ax_r.get_xlim())

plt.savefig("fig.pdf")
plt.show()
