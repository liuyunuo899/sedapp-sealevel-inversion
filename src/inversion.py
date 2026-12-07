"""Revised original inversion pipeline (A–D follow-up).
Run in a separate folder with revised sedapp_py.py. Original project is read-only.
Both kernels use their own matched synthetic observations and the same noise draws.
No truth or RMSE enters optimization / model selection. Reference lambda is fixed
at 0.001, the pre-existing Experiment C setting; L-curve is reported separately.
"""
import os, sys, json, time, contextlib, io, csv, hashlib, platform
from pathlib import Path
from datetime import datetime
import numpy as np
import scipy
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sedapp_py as _sedapp
if Path(_sedapp.__file__).resolve() != (HERE / "sedapp_py.py").resolve():
    raise RuntimeError("Wrong sedapp_py imported. Restart the Spyder kernel and run the revised inversion.py.")
run_sedapp = _sedapp.run_sedapp
SEED = 42
START_SEED = 20261130
SMOKE = False  # True is a reduced integration test, NOT publication evidence
MODEL_MODES = ('original', 'source_crossing')
REFERENCE_LAM = .001
TV_BETA = 1.0 # squared slope, (m/Ma)^2
MODEL = 'original'
FIGDIR = None
plt.rcParams.update({'font.size':10,'axes.titlesize':11,'axes.labelsize':10,
 'legend.fontsize':8.5,'figure.dpi':110,'savefig.dpi':300,'axes.grid':True,
 'grid.alpha':.3,'font.family':'DejaVu Sans'})

L   = 15000.0     # domain length (m)
DT  = 4.0         # time step (Ma)
T1  = 200.0       # total time (Ma)
NX  = 120         # cells
K   = int(np.ceil(T1 / DT))          # 50 steps
TIME = np.arange(1, K + 1) * DT      # step times (Ma), matches sl_series

TOPO = np.array([[0, 9.0], [1890, 0.0], [3900, -86.0], [L, -6.8]])

SUBS = np.array([
    [0, 0.0], [1890.03, 0.0], [2044.67, 28.0], [2216.49, 441.7],
    [2405.5, 722.0], [2731.96, 1107.0], [3250, 1409.0], [3402.06, 1530.0],
    [3436.43, 1537.0], [4673.5, 1530.0], [5910.65, 1373.0],
    [7285.22, 1239.0], [8556.7, 1000.0], [11271.5, 530.0],
    [13505.2, 77.0], [14003.4, 0.0], [15000, 0.0],
])
SUBS = SUBS.copy()
SUBS[:, 1] *= T1 / 400.0    # keep the same subsidence RATE as the 400 Ma example

BASE_PARAMS = dict(
    nx=NX, L=L, t=0.0, t1=T1, dt=DT,
    topo_samples=TOPO, subsidence_samples=SUBS,
    df_dco=168e6, df_EA=968e2, df_zhishu=2.0, env_energy=100.0,
    df_wdscale_sand=0.1, df_wdscale_mud=0.075,
    expected_sedimentation_sand=0.135, expected_sedimentation_mud=0.675,
    dep_ero_ratio=1e6, overlying_layer_thickness=0.0, color_mode=2,
)

# Pseudo-well positions (8 wells spread over the basin)
X_VALUE = np.linspace(L / (2 * NX), L - L / (2 * NX), NX)
WELL_X = np.linspace(2000.0, 13000.0, 8)
IW = np.array([np.argmin(np.abs(X_VALUE - w)) for w in WELL_X])
N_DATA = len(IW) * K                       # 8 wells x 50 steps = 400

# Sea-level parameterisation: N knots, piecewise linear
N_KNOT = 12
KNOT_T = np.linspace(TIME[0], TIME[-1], N_KNOT)
E_BOUNDS = [(-100.0, 100.0)] * N_KNOT
FD_EPS = 3.0                               # finite-difference step (m)
                                           # original setting retained for comparison

FORWARD_STATS = {'calls': 0, 'time': 0.0}


def knots_to_sl(e_knots):
    """Piecewise-linear interpolation of knot values to the step times."""
    return np.interp(TIME, KNOT_T, e_knots)


def forward(e_knots, keep_full=False):
    """Run Sedapp for knot vector e_knots; return observable vector
    (water depth at the pseudo-wells, all time steps)."""
    p = dict(BASE_PARAMS)
    p['sl_series'] = knots_to_sl(np.asarray(e_knots, dtype=float))
    p['river_mouth_mode'] = MODEL
    t0 = time.time()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):    # Sedapp prints every step
        res = run_sedapp(p)
    FORWARD_STATS['calls'] += 1
    FORWARD_STATS['time'] += time.time() - t0
    d = res['wd_matrix'][IW, :].ravel()   # (well, time) -> flat
    if not np.all(np.isfinite(d)):
        raise FloatingPointError("Non-finite Sedapp prediction")
    if keep_full:
        return d, res
    return d


def roughness_matrix():
    """R such that integral(de/dt)^2 dt = e^T R e for piecewise-linear e."""
    D = np.diff(np.eye(N_KNOT), axis=0)              # (N-1, N)
    dt_k = np.diff(KNOT_T)                           # (N-1,)
    W = np.diag(1.0 / dt_k)
    return D.T @ W @ D

R_MAT = roughness_matrix()


def roughness(e):
    return float(e @ R_MAT @ e)



def e_true_fn(t):
    t = np.asarray(t, dtype=float)
    return (22.0 * np.sin(2 * np.pi * t / 85.0)
            + 10.0 * np.sin(2 * np.pi * t / 34.0 + 0.7)
            + 18.0 * (t / T1 - 0.5))

E_TRUE_KNOTS = e_true_fn(KNOT_T)



def make_figures(ck_truth, d_obs, d_clean, sigmas, lam_results, LAMBDAS,
                 BEST_LAM, noise_results, e_tv, rmse_tv, r_tv,
                 samples, lo, hi, best, lam_note):
    sf = ck_truth['sf']; wd = ck_truth['wd']; xv = ck_truth['x_value']
    tvec = ck_truth['time']
    e_true_dense = np.interp(np.linspace(TIME[0], TIME[-1], 300), KNOT_T, E_TRUE_KNOTS)

    # ── Fig 1: framework schematic ───────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(9.2, 5.6))
    ax.axis('off')
    def box(x, y, w, h, text, fc):
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=fc, ec='k', lw=1.4,
                                   zorder=2, joinstyle='round'))
        ax.text(x + w/2, y + h/2, text, ha='center', va='center',
                fontsize=9.5, zorder=3)
    def arrow(x1, y1, x2, y2, text='', rad=0.0):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle='-|>', lw=1.6, color='k',
                                    connectionstyle=f'arc3,rad={rad}'))
        if text:
            ax.text((x1+x2)/2, (y1+y2)/2 + 0.035, text, ha='center',
                    fontsize=8.5, style='italic')
    box(0.03, 0.72, 0.24, 0.20, 'Sea-level knots $e$\n(initial guess: const)', '#dfeffb')
    box(0.38, 0.72, 0.26, 0.20, 'Sedapp forward kernel\n$F(e)$: diffusion-based\nstratigraphy', '#fde9c8')
    box(0.74, 0.72, 0.23, 0.20, 'Synthetic stratigraphy\nwater depth at wells', '#e3f4d7')
    box(0.38, 0.36, 0.26, 0.20, 'Misfit\n$\\frac{1}{2}\\|(F(e)-d_{obs})/\\sigma\\|^2$', '#f6d5d5')
    box(0.74, 0.36, 0.23, 0.20, 'Regularisation\n$\\frac{\\lambda}{2}\\int \\dot e^2 dt$', '#e8dff5')
    box(0.38, 0.04, 0.26, 0.20, 'Objective $J$ + solver\nGN / direct search', '#f0f0f0')
    box(0.03, 0.36, 0.24, 0.20, 'Noisy observations\n$d_{obs} = F(e_{true})+\\epsilon$', '#fff3b8')
    arrow(0.27, 0.82, 0.38, 0.82)
    arrow(0.64, 0.82, 0.74, 0.82)
    arrow(0.855, 0.72, 0.51, 0.58, 'residual', rad=0.25)
    arrow(0.15, 0.56, 0.40, 0.50, '', rad=-0.2)
    arrow(0.51, 0.36, 0.51, 0.24)
    arrow(0.855, 0.36, 0.62, 0.20, '$\\lambda$-term', rad=0.2)
    arrow(0.38, 0.14, 0.15, 0.72, rad=0.35)
    ax.text(0.295, 0.61, 'update $e$ (iterate)', fontsize=8.5,
            style='italic', ha='center', rotation=58)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_title('Variational sea-level inversion with the Sedapp forward kernel',
                 fontsize=12)
    fig.savefig(os.path.join(FIGDIR, 'fig1_framework.png'),
                bbox_inches='tight'); plt.close(fig)

    # ── Fig 2: true vs inverted e(t) with uncertainty band ──────────────────
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2),
                            gridspec_kw={'width_ratios': [1.35, 1]})
    ax = axs[0]
    ax.plot(np.linspace(TIME[0], TIME[-1], 300), e_true_dense, 'k-', lw=2,
            label='Truth $e_{true}(t)$')
    ax.fill_between(KNOT_T, lo, hi, color='tab:blue', alpha=0.25,
                    label='Local Gaussian 95% band')
    ax.plot(KNOT_T, best['e'], 'o-', color='tab:blue', lw=1.6, ms=5,
            label=f'Inversion ($\\lambda$={BEST_LAM:g})')
    ax.plot(KNOT_T, E_TRUE_KNOTS, 'ks', ms=4, alpha=0.5, label='Truth knots')
    ax.plot(KNOT_T, np.zeros(N_KNOT), ':', color='grey', label='Zero reference')
    ax.set_xlabel('Time (Ma)'); ax.set_ylabel('Relative sea level (m)')
    ax.set_title(f'(a) Recovered sea-level curve — RMSE = {best["rmse"]:.2f} m, '
                 f'r = {best["corr"]:.3f}')
    ax.legend(loc='best', framealpha=0.9)
    ax = axs[1]
    im = ax.pcolormesh(xv / 1000, tvec, wd.T, cmap='viridis', shading='auto')
    ax.plot(ck_truth['shoreline'] / 1000, tvec, 'r-', lw=0.8,
            label='shoreline')
    for w in WELL_X / 1000:
        ax.axvline(w, color='w', lw=0.6, alpha=0.6)
    ax.set_xlabel('x (km)'); ax.set_ylabel('Time (Ma)')
    ax.set_title('(b) True water-depth field\n(white = pseudo-wells)')
    plt.colorbar(im, ax=ax, label='Water depth (m)')
    ax.legend(loc='lower right', fontsize=7.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, 'fig2_true_vs_inverted.png'),
                bbox_inches='tight'); plt.close(fig)

    # ── Fig 6: observed vs simulated data fit ────────────────────────────────
    F_best = forward(best['e'])
    fig, axs = plt.subplots(1, 3, figsize=(12.5, 3.8))
    ax = axs[0]
    ax.scatter(d_obs[0.03], F_best, s=4, alpha=0.4, c='tab:blue')
    lims = [min(d_obs[0.03].min(), F_best.min()),
            max(d_obs[0.03].max(), F_best.max())]
    ax.plot(lims, lims, 'k--', lw=1)
    ax.set_xlabel('Observed water depth $d_{obs}$ (m)')
    ax.set_ylabel('Simulated $F(e_{inv})$ (m)')
    rdata = np.corrcoef(d_obs[0.03], F_best)[0, 1]
    ax.set_title(f'(a) Data vs fit (r = {rdata:.4f})')
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax = axs[1]
    iw_show = 3
    ax.plot(tvec, d_clean.reshape(len(IW), K)[iw_show], 'k-', lw=2,
            label='clean truth')
    ax.plot(tvec, d_obs[0.03].reshape(len(IW), K)[iw_show], '.',
            color='tab:red', ms=4, label='obs (3% noise)')
    ax.plot(tvec, F_best.reshape(len(IW), K)[iw_show], '-', color='tab:blue',
            lw=1.5, label='inversion fit')
    ax.set_xlabel('Time (Ma)'); ax.set_ylabel('Water depth (m)')
    ax.set_title(f'(b) Well at x = {WELL_X[iw_show]/1000:.1f} km')
    ax.legend()
    ax = axs[2]
    resid = ((F_best - d_obs[0.03]) / sigmas[0.03]).reshape(len(IW), K)
    im = ax.pcolormesh(WELL_X / 1000, tvec, resid.T, cmap='RdBu_r',
                       vmin=-max(3., float(np.max(np.abs(resid)))),
                       vmax=max(3., float(np.max(np.abs(resid)))), shading='auto')
    ax.set_xlabel('Well x (km)'); ax.set_ylabel('Time (Ma)')
    ax.set_title('(c) Normalised residual $(F-d)/\\sigma$')
    plt.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, 'fig6_data_fit.png'),
                bbox_inches='tight'); plt.close(fig)

    # ── Fig 3: lambda sensitivity ────────────────────────────────────────────
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axs[0]
    xs = np.array([lam_results[l]['e'] @ R_MAT @ lam_results[l]['e']
                   for l in LAMBDAS])
    ys = np.array([lam_results[l]['misfit'] for l in LAMBDAS])
    ax.loglog(xs, ys, 'o-', color='tab:blue')
    for l, x, y in zip(LAMBDAS, xs, ys):
        # avoid label collisions for the clustered small-lambda points
        off = {0.1: (8, -2), 0.01: (8, 9), 0.001: (12, -9)}.get(l, (6, 5))
        ax.annotate(f'{l:g}', (x, y), textcoords='offset points',
                    xytext=off, fontsize=8)
    iB = LAMBDAS.index(BEST_LAM)
    ax.plot(xs[iB], ys[iB], 'o', ms=13, mfc='none', mec='tab:red', mew=2)
    ax.set_xlabel(r'Roughness $\int \dot e^2 dt$  (m$^2$/Ma)')
    ax.set_ylabel(r'Misfit $\frac{1}{2}\|(F-d)/\sigma\|^2$')
    ax.set_title(f'(a) L-curve — reference $\\lambda$ = {BEST_LAM:g}\n({lam_note})')
    ax = axs[1]
    ax.plot(np.linspace(TIME[0], TIME[-1], 300), e_true_dense, 'k-', lw=2.2,
            label='Truth')
    cmap = plt.cm.viridis(np.linspace(0, 1, len(LAMBDAS)))
    for c, l in zip(cmap, LAMBDAS):
        lw = 2.2 if l == BEST_LAM else 1.1
        ax.plot(KNOT_T, lam_results[l]['e'], '-', color=c, lw=lw,
                label=f'$\\lambda$={l:g} (RMSE {lam_results[l]["rmse"]:.1f})')
    ax.set_xlabel('Time (Ma)'); ax.set_ylabel('Relative sea level (m)')
    ax.set_title('(b) Recovered curves per $\\lambda$')
    ax.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, 'fig3_lambda_sensitivity.png'),
                bbox_inches='tight'); plt.close(fig)

    # ── Fig 4: noise sensitivity ─────────────────────────────────────────────
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axs[0]
    ax.plot(np.linspace(TIME[0], TIME[-1], 300), e_true_dense, 'k-', lw=2.2,
            label='Truth')
    for f, c in zip([0.01, 0.03, 0.05], ['tab:green', 'tab:blue', 'tab:red']):
        ax.plot(KNOT_T, noise_results[f]['e'], 'o-', color=c, ms=4, lw=1.5,
                label=f'{int(f*100)}% noise (RMSE {noise_results[f]["rmse"]:.2f} m)')
    ax.set_xlabel('Time (Ma)'); ax.set_ylabel('Relative sea level (m)')
    ax.set_title('(a) Recovery vs noise level')
    ax.legend()
    ax = axs[1]
    fs = [0.01, 0.03, 0.05]
    rmses = [noise_results[f]['rmse'] for f in fs]
    corrs = [noise_results[f]['corr'] for f in fs]
    ax2 = ax.twinx()
    b = ax.bar([str(int(f*100)) + '%' for f in fs], rmses, width=0.5,
               color='tab:blue', alpha=0.75, label='RMSE')
    ax2.plot([str(int(f*100)) + '%' for f in fs], corrs, 'o-', color='tab:red',
             lw=1.8, label='Pearson r')
    ax.set_ylabel('RMSE (m)', color='tab:blue')
    ax2.set_ylabel('Pearson correlation', color='tab:red')
    ax.set_xlabel('Noise level (fraction of data std)')
    ax.set_title('(b) Recovery quality vs noise')
    ax2.set_ylim(min(0., min(corrs)-.05), 1.05)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, 'fig4_noise_sensitivity.png'),
                bbox_inches='tight'); plt.close(fig)

    # ── Fig 5: Tikhonov vs TV ────────────────────────────────────────────────
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axs[0]
    ax.plot(np.linspace(TIME[0], TIME[-1], 300), e_true_dense, 'k-', lw=2.2,
            label='Truth')
    ax.plot(KNOT_T, best['e'], 'o-', color='tab:blue', ms=4, lw=1.6,
            label=f'Tikhonov (RMSE {best["rmse"]:.2f} m, r={best["corr"]:.3f})')
    ax.plot(KNOT_T, e_tv, 's-', color='tab:orange', ms=4, lw=1.6,
            label=f'Smoothed TV (RMSE {rmse_tv:.2f} m, r={r_tv:.3f})')
    ax.set_xlabel('Time (Ma)'); ax.set_ylabel('Relative sea level (m)')
    ax.set_title('(a) Tikhonov ($H^1$) vs Total Variation')
    ax.legend()
    ax = axs[1]
    labels = ['Tikhonov', 'TV']
    rms = [best['rmse'], rmse_tv]; crs = [best['corr'], r_tv]
    x = np.arange(2)
    ax.bar(x - 0.18, rms, width=0.36, color='tab:blue', alpha=0.8,
           label='RMSE (m)')
    ax.bar(x + 0.18, crs, width=0.36, color='tab:red', alpha=0.8,
           label='Pearson r')
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_title('(b) Metrics comparison')
    for xi, v in zip(x - 0.18, rms):
        ax.text(xi, v + 0.02, f'{v:.2f}', ha='center', fontsize=9)
    for xi, v in zip(x + 0.18, crs):
        ax.text(xi, v + 0.02, f'{v:.3f}', ha='center', fontsize=9)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, 'fig5_tikhonov_vs_tv.png'),
                bbox_inches='tight'); plt.close(fig)

    # ── Fig 7: convergence ───────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    hist = best['hist']
    ax.semilogy(hist[:, 0], hist[:, 1], 'o-', ms=3, label='total $J$')
    ax.semilogy(hist[:, 0], hist[:, 2], 's-', ms=3,
                label='misfit $\\frac{1}{2}\\|(F-d)/\\sigma\\|^2$')
    ax.semilogy(hist[:, 0], np.maximum(hist[:, 3], 1e-12), '^-', ms=3,
                label='regulariser $\\frac{\\lambda}{2}\\int\\dot e^2dt$')
    ax.axhline(N_DATA / 2, color='grey', ls='--', lw=1,
               label='$n_{data}/2$ (expected misfit)')
    ax.set_xlabel('Forward-model evaluations along selected path')
    ax.set_ylabel('$J$ and components')
    ax.set_title(f'Objective history of selected path ($\\lambda$={BEST_LAM:g}, 3% noise)')
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, 'fig7_convergence.png'),
                bbox_inches='tight'); plt.close(fig)



def log(msg):
    msg=f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(msg,flush=True)
    if RUN_DIR is not None:
        with (RUN_DIR/'run_log.txt').open('a',encoding='utf-8') as f:f.write(msg+'\n')

RUN_DIR=None

def dump(path,obj):
    path=Path(path); tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(path)

def table(path,rows):
    if not rows:return
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def starts():
    rng=np.random.default_rng(START_SEED)
    out=[('zero',np.zeros(N_KNOT)),('constant_minus20',np.full(N_KNOT,-20.)),('constant_plus20',np.full(N_KNOT,20.))]
    for i in range(6):
        out.append((f'random_smooth_{i+1:02d}',np.interp(KNOT_T,np.linspace(KNOT_T[0],KNOT_T[-1],4),rng.uniform(-40,40,4))))
    return out

D=np.diff(np.eye(N_KNOT),axis=0)
DT_KNOT=np.diff(KNOT_T)

class Inversion:
    """GN/LM with exact objective acceptance; TV uses the smoothed-TV majorizer.
    No global convergence certificate. Bounds are enforced on candidate solutions.
    FD perturbations retain original 3 m forward difference, including at bounds.
    """
    def __init__(self,d_obs,sigma,lam,penalty='H1',tag=''):
        self.d=np.asarray(d_obs,float); self.s=float(sigma);self.lam=float(lam)
        self.penalty=penalty;self.tag=tag
        if self.s<=0 or penalty not in ('H1','TV'):raise ValueError('Invalid objective')
    def reg(self,e):
        if self.penalty=='H1':return float(.5*self.lam*(e@R_MAT@e))
        slopes=(D@e)/DT_KNOT
        return float(self.lam*np.sum(DT_KNOT*(np.sqrt(slopes**2+TV_BETA)-np.sqrt(TV_BETA))))
    def R(self,e):
        if self.penalty=='H1':return R_MAT
        slopes=(D@e)/DT_KNOT
        return D.T@np.diag(1/(DT_KNOT*np.sqrt(slopes**2+TV_BETA)))@D
    def parts(self,e,p):
        r=(p-self.d)/self.s;m=float(.5*(r@r)); reg=self.reg(e)
        return m,reg,m+reg
    def jacobian(self,e,p,step=FD_EPS,scheme='forward'):
        cols=[]
        for v in np.eye(N_KNOT):
            if scheme=='forward':delta=(forward(e+step*v)-p)/step
            elif scheme=='backward':delta=(p-forward(e-step*v))/step
            elif scheme=='central':delta=(forward(e+step*v)-forward(e-step*v))/(2*step)
            else:raise ValueError(scheme)
            cols.append(delta/self.s)
        return np.column_stack(cols)
    def solve(self,e0,maxiter=14):
        start=FORWARD_STATS['calls'];t=time.perf_counter();e=np.asarray(e0,float).copy();p=forward(e)
        m,reg,j=self.parts(e,p);history=[(1,j,m,reg)];mu=.01;reason='iteration_limit';nit=0
        for it in range(maxiter):
            nit=it+1;G=self.jacobian(e,p);R=self.R(e);r=(p-self.d)/self.s
            A=G.T@G+self.lam*R;g=G.T@r+self.lam*(R@e)
            accepted=False
            for trial in range(6):
                try:delta=np.linalg.solve(A+mu*np.diag(np.maximum(np.diag(A),1e-12)),-g)
                except np.linalg.LinAlgError:mu*=10.;continue
                q=np.clip(e+delta,-100,100);pq=forward(q);mq,rq,jq=self.parts(q,pq)
                if jq<j:accepted=True;break
                mu*=8.
            if not accepted:reason='stalled_no_accepted_step';break
            rel=(j-jq)/max(abs(j),1e-30);e,p,m,reg,j=q,pq,mq,rq,jq;mu=max(mu*.4,1e-8)
            history.append((FORWARD_STATS['calls']-start,j,m,reg))
            if rel<1e-5:reason='relative_objective_decrease_below_1e-5';break
        # include unsuccessful evaluations in end-of-stage cost/history.
        used=FORWARD_STATS['calls']-start
        if history[-1][0]!=used:history.append((used,j,m,reg))
        return dict(e=e,p=p,J=j,misfit=m,reg=reg,hist=np.asarray(history),calls=used,runtime=time.perf_counter()-t,stop=reason,attempted=nit,success=False)
    def poll(self,e0,budget=600):
        # Same direction set, scale schedule and seed as Experiment C v2.
        start=FORWARD_STATS['calls'];t=time.perf_counter();e=e0.copy();p=forward(e);m,reg,j=self.parts(e,p)
        history=[(1,j,m,reg)];scale=2.;reason='evaluation_budget';rng=np.random.default_rng(START_SEED+2)
        eye=np.eye(N_KNOT);dirs=np.vstack([eye,np.ones((1,N_KNOT)),eye[:-1]+eye[1:],eye[:-1]-eye[1:],rng.choice([-1.,1.],size=(6,N_KNOT))]);dirs/=np.max(abs(dirs),axis=1)[:,None]
        while FORWARD_STATS['calls']-start<budget:
            best=j;chosen=None;complete=True
            for v in dirs:
                for sign in (-1,1):
                    if FORWARD_STATS['calls']-start>=budget:complete=False;break
                    q=np.clip(e+sign*scale*v,-100,100)
                    if np.array_equal(q,e):continue
                    pq=forward(q);mq,rq,jq=self.parts(q,pq)
                    if jq<best:best=jq;chosen=(q,pq,mq,rq,jq)
                if not complete:break
            if chosen is not None:e,p,m,reg,j=chosen
            elif complete:scale*=.5
            history.append((FORWARD_STATS['calls']-start,j,m,reg))
            if scale<.015625:reason='poll_scale_limit';break
            if not complete:break
        used=FORWARD_STATS['calls']-start
        return dict(e=e,p=p,J=j,misfit=m,reg=reg,hist=np.asarray(history),calls=used,runtime=time.perf_counter()-t,stop=reason,attempted=0,success=False)

def scores(e):
    return float(np.sqrt(np.mean((e-E_TRUE_KNOTS)**2))),float(np.corrcoef(e,E_TRUE_KNOTS)[0,1]) if np.std(e)>0 else None

def solve_case(out,tag,obs,sigma,lam,penalty='H1'):
    """Original: all nine independent starts, best J then GN restart and poll.
    Candidate kernel: zero-start GN, as independently tested in Experiment C.
    At lambda=.001, the nine-start baseline is already documented in C.
    TV uses the same algorithm budgets as H1, with updated IRLS weights per GN.
    """
    out=Path(out);case=out/'checkpoints_revised'/tag;case.mkdir(parents=True,exist_ok=False)
    inv=Inversion(obs,sigma,lam,penalty,tag);base=FORWARD_STATS['calls'];begin=time.perf_counter();stages=[];solutions=[]
    def record(name,res,e0):
        np.savez_compressed(case/(name+'.npz'),e_initial=e0,e_opt=res['e'],predicted=res['p'],history=res['hist'],J=res['J'],misfit=res['misfit'],reg=res['reg'],stop=res['stop'],forward_calls=res['calls'],runtime=res['runtime'])
        row=dict(stage=name,J=res['J'],misfit=res['misfit'],reg=res['reg'],calls=res['calls'],runtime_s=res['runtime'],stop_reason=res['stop'],attempted_iterations=res['attempted']);stages.append(row);table(case/'stages.csv',stages)
        log(f'{MODEL} {tag} {name}: J={res["J"]:.8g}; calls={res["calls"]}; {res["stop"]}')
        return res
    selected=starts() if MODEL=='original' else starts()[:1]
    if SMOKE:selected=selected[:1]
    for name,e0 in selected:
        solutions.append((name,record(name,inv.solve(e0,1 if SMOKE else 14),e0)))
    # Use objective only, no truth-informed start or selection.
    winner,best=min(solutions,key=lambda item:item[1]['J']);stage_cost=sum(x[1]['calls'] for x in solutions)
    # History for selected optimization path; full screening calls are reported separately.
    hist=best['hist'].copy();path_calls=best['calls'];method='zero_start_GN' if MODEL!='original' else 'multistart_GN_restart_poll'
    if MODEL=='original':
        for name,fun in [('restart',lambda e:inv.solve(e,1 if SMOKE else 14)),('poll',lambda e:inv.poll(e,5 if SMOKE else 600))]:
            nxt=record(name,fun(best['e']),best['e']);h=nxt['hist'].copy();h[:,0]+=path_calls;hist=np.vstack([hist,h]);path_calls+=nxt['calls'];best=nxt
    used=FORWARD_STATS['calls']-base;runtime=time.perf_counter()-begin;rmse,corr=scores(best['e'])
    # Re-evaluate final curve independently; not part of optimizer budget.
    recheck=forward(best['e']);m,reg,j=inv.parts(best['e'],recheck)
    if not np.isclose(j,best['J'],rtol=1e-10,atol=1e-8):raise RuntimeError('Final objective recheck failed')
    row=dict(case=tag,kernel=MODEL,noise_sigma=float(sigma),lambda_value=lam,penalty=penalty,method=method,selected_start=winner,J=j,misfit=m,reg=reg,roughness=roughness(best['e']),rmse=rmse,corr=corr,forward_calls=used,selected_path_calls=path_calls,screening_calls=stage_cost,runtime=runtime,stop=best['stop'],optimality_certified=False,residual_rms=float(np.sqrt(2*m/N_DATA)))
    np.savez_compressed(case/'final.npz',e_opt=best['e'],predicted=recheck,obs=obs,sigma=sigma,J=j,misfit=m,reg=reg,hist=hist,truth=E_TRUE_KNOTS,knot_t=KNOT_T)
    dump(case/'summary.json',row)
    return dict(row,e=best['e'],hist=hist,reg_half=reg)

def lcurve(rows,lams):
    # Only interpret a strictly monotone, nondegenerate sampled L-curve.
    # Nonmonotonic points are retained (not discarded to manufacture a knee).
    rough=np.array([rows[l]['roughness'] for l in lams]);mis=np.array([rows[l]['misfit'] for l in lams]);curv=np.full(len(lams),np.nan)
    status='valid_sampled_curve';candidate=None
    if len(lams)<3 or np.any(rough<=0) or np.any(mis<=0):status='insufficient_or_nonpositive'
    elif not (np.all(np.diff(np.log(rough))<-1e-7) and np.all(np.diff(np.log(mis))>1e-7)):status='nonmonotone_or_degenerate'
    else:
        x=np.log(rough);y=np.log(mis);t=np.log(lams);dx=np.gradient(x,t);dy=np.gradient(y,t);ddx=np.gradient(dx,t);ddy=np.gradient(dy,t)
        curv=np.abs(dx*ddy-dy*ddx)/np.maximum((dx*dx+dy*dy)**1.5,1e-30)
        candidate=float(lams[1+int(np.argmax(curv[1:-1]))])
    return status,candidate,[dict(lambda_value=l,roughness=float(x),misfit=float(y),curvature=None if not np.isfinite(c) else float(c)) for l,x,y,c in zip(lams,rough,mis,curv)]

def uncertainty(out,best,obs,sigma):
    """Local GN covariance only: not calibrated posterior coverage. No inflation.
    Check sensitivity to FD scheme/step; save rank, condition, gradient and bounds.
    A singular Hessian is recorded, not silently regularized or inverted.
    """
    inv=Inversion(obs,sigma,REFERENCE_LAM);e=best['e'];p=forward(e);rows=[];nominal=None
    for step in ([3.] if SMOKE else [.05,.5,3.]):
        for scheme in (['forward'] if SMOKE else ['forward','backward','central']):
            G=inv.jacobian(e,p,step,scheme);H=G.T@G+REFERENCE_LAM*R_MAT;ev=np.linalg.eigvalsh(H);rank=int(np.linalg.matrix_rank(H));g=G.T@((p-obs)/sigma)+REFERENCE_LAM*(R_MAT@e)
            row=dict(step_m=step,scheme=scheme,rank=rank,condition=None,coverage=None,mean_std_m=None,projected_gradient_inf=float(np.max(abs(e-np.clip(e-g,-100,100)))),active_bounds=int(np.sum(np.isclose(abs(e),100))),status='singular_or_indefinite')
            if rank==N_KNOT and ev[0]>0:
                C=np.linalg.solve(H,np.eye(N_KNOT));C=(C+C.T)/2;std=np.sqrt(np.diag(C));lo=e-1.959963984540054*std;hi=e+1.959963984540054*std
                cov=float(np.mean((E_TRUE_KNOTS>=lo)&(E_TRUE_KNOTS<=hi)))
                row.update(condition=float(ev[-1]/ev[0]),coverage=cov,mean_std_m=float(np.mean(std)),status='local_GN_only')
                np.savez_compressed(out/f'local_cov_{step:g}_{scheme}.npz',G=G,H=H,C=C,gradient=g,lo=lo,hi=hi,std=std)
                if step==3. and scheme=='forward':nominal=(lo,hi,C)
            rows.append(row)
    table(out/'uncertainty_sensitivity.csv',rows)
    if nominal is None:
        lo=hi=np.full(N_KNOT,np.nan);samples=np.full((1,N_KNOT),np.nan)
    else:
        lo,hi,C=nominal;samples=np.random.default_rng(12345).multivariate_normal(e,C,size=400)
    return samples,lo,hi,rows

def main():
    global MODEL,FIGDIR,RUN_DIR
    FORWARD_STATS.update(calls=0,time=0.)
    RUN_DIR=HERE/'revision_results_final'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');RUN_DIR.mkdir(parents=True,exist_ok=False)
    manifest=dict(mode='smoke' if SMOKE else 'full',python=sys.version,executable=sys.executable,numpy=np.__version__,scipy=scipy.__version__,matplotlib=matplotlib.__version__,platform=platform.platform(),sha256={n:digest(HERE/n) for n in ('inversion.py','sedapp_py.py')},reference_lambda=REFERENCE_LAM,selection='fixed pre-existing C reference; report L-curve candidate separately, no RMSE selection',model_modes=list(MODEL_MODES),noise_levels=[.01,.03,.05],noise_seed=SEED,start_seed=START_SEED,starts={n:e.tolist() for n,e in starts()},fd_eps=FD_EPS,gn_maxiter=14,poll_budget=600,smoothed_tv_beta=TV_BETA,notes='Separate matched twins; candidate model not geologically calibrated. Same standardized noise draws. No global convergence certificate. Original screening full cost reported; figure history selected path only. Local covariance uninflated, single realization coverage descriptive. No old checkpoint loaded into optimization.')
    manifest['fixed_forward_parameters']={k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in BASE_PARAMS.items()}
    manifest['well_indices']=IW.tolist();manifest['knot_times']=KNOT_T.tolist()
    dump(RUN_DIR/'manifest.json',manifest);t0=time.perf_counter();allrows=[];summaries={}
    for MODEL in MODEL_MODES:
        out=RUN_DIR/MODEL;out.mkdir();FIGDIR=str(out/'figures_revised');Path(FIGDIR).mkdir()
        log(f'=== {MODEL} ===');d_clean,res=forward(E_TRUE_KNOTS,keep_full=True);sd=float(np.std(d_clean));sigmas={f:f*sd for f in (.01,.03,.05)}
        rng=np.random.default_rng(SEED);obs={f:d_clean+rng.normal(0,sigmas[f],N_DATA) for f in (.01,.03,.05)}
        ck=dict(d_clean=d_clean,sf=res['sand_fraction_matrix'],wd=res['wd_matrix'],z=res['z_matrix'],shoreline=res['shoreline_x'],x_value=res['x_value'],time=res['time_series']);np.savez_compressed(out/'truth_observations.npz',**ck,truth_knots=E_TRUE_KNOTS,knot_t=KNOT_T,obs_1pct=obs[.01],obs_3pct=obs[.03],obs_5pct=obs[.05],sigmas=list(sigmas.values()))
        # Read-only compatibility check against the original archived truth if present.
        archive=HERE.parent/'checkpoints'/'truth.npz'
        if MODEL=='original' and archive.is_file():
            with np.load(archive) as f:err=float(np.max(abs(f['d_clean']-d_clean)))
            if err>1e-8:raise RuntimeError(f'Original truth mismatch {err}')
        else:err=None
        truth_refs={str(f):dict(misfit=float(.5*np.sum(((d_clean-obs[f])/sigmas[f])**2)),J=float(.5*np.sum(((d_clean-obs[f])/sigmas[f])**2)+.5*REFERENCE_LAM*roughness(E_TRUE_KNOTS))) for f in sigmas}
        lams=[.001,.01,.1,1.,10.,100.,1000.] if not SMOKE else [.001,.01,.1]
        lr={};nr={}
        def do(tag,f,lam,penalty='H1'):
            r=solve_case(out,tag,obs[f],sigmas[f],lam,penalty)
            allrows.append({k:v for k,v in r.items() if k not in ('e','hist','reg_half')}|{'noise_fraction':f});table(RUN_DIR/'all_results.csv',allrows)
            return r
        for l in lams:lr[l]=do(f'lam_{l:g}',.03,l)
        status,knee,lc=lcurve(lr,lams);table(out/'lcurve.csv',lc)
        best=lr[REFERENCE_LAM];nr[.03]=best
        for f in (.01,.05):nr[f]=do(f'noise_{f:g}',f,REFERENCE_LAM)
        tv=do('tv_smoothed',.03,REFERENCE_LAM,'TV')
        samples,lo,hi,unc=uncertainty(out,best,obs[.03],sigmas[.03])
        nominal=next(x for x in unc if x['step_m']==3 and x['scheme']=='forward');lam_note='Fixed reference; sampled knee '+(f'{knee:g}' if knee is not None else 'not resolved')
        make_figures(ck,obs,d_clean,sigmas,lr,lams,REFERENCE_LAM,nr,tv['e'],tv['rmse'],tv['corr'],samples,lo,hi,best,lam_note)
        # Figure files retain original numbering; add model name to metadata, not mix curves across datasets.
        summary=dict(kernel=MODEL,truth_reference=truth_refs,original_archive_clean_max_error=err,reference_lambda=REFERENCE_LAM,lcurve_status=status,lcurve_candidate=knee,lambda_sweep=[{k:v for k,v in r.items() if k not in ('e','hist','reg_half')} for r in lr.values()],noise=[{k:v for k,v in nr[f].items() if k not in ('e','hist','reg_half')}|{'noise_fraction':f} for f in (.01,.03,.05)],tv={k:v for k,v in tv.items() if k not in ('e','hist','reg_half')},local_uncertainty=unc,local_nominal_coverage=nominal['coverage'])
        dump(out/'results.json',summary);summaries[MODEL]=summary
        log(f'{MODEL} finished: reference J={best["J"]:.6f}, RMSE={best["rmse"]:.6f}')
    dump(RUN_DIR/'results.json',dict(mode=manifest['mode'],models=summaries,forward_calls_this_run=FORWARD_STATS['calls'],forward_seconds=FORWARD_STATS['time'],wall_seconds=time.perf_counter()-t0));log(f'ALL DONE: {RUN_DIR}')

if __name__=='__main__':main()
