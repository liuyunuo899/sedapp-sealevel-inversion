"""Experiment A: reproduce original synthetic twin and diagnose original GN.
Place beside original inversion.py, sedapp_py.py and checkpoints/. Run this file only.
No original files are overwritten. Each execution gets a separate output directory.
"""
import os
import sys
import csv
import json
import time
import hashlib
import platform
import inspect
from pathlib import Path
from datetime import datetime

WORK = Path(__file__).resolve().parent
sys.path.insert(0, str(WORK))
for name in ('inversion.py', 'sedapp_py.py', 'checkpoints/truth.npz',
             'checkpoints/lam_0.001.npz'):
    if not (WORK / name).is_file():
        raise FileNotFoundError(WORK / name)

import numpy as np
import scipy
import matplotlib
import inversion as inv
import matplotlib.pyplot as plt

LAM = 0.001
MAXITER = 14
LEVELS = (0.01, 0.03, 0.05)
OUT = WORK / 'revision_results' / 'experiment_A' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
OUT.mkdir(parents=True, exist_ok=False)


def log(message):
    message = f'[{time.strftime("%H:%M:%S")}] {message}'
    print(message, flush=True)
    with (OUT / 'run_log.txt').open('a', encoding='utf-8') as f:
        f.write(message + '\n')


def csv_save(name, rows):
    with (OUT / name).open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def objective(e, prediction, observed, sigma):
    residual = (prediction - observed) / sigma
    misfit = float(0.5 * (residual @ residual))
    rough = float(e @ inv.R_MAT @ e)
    reg = 0.5 * LAM * rough
    return misfit, reg, misfit + reg, rough


def run_original(label, e0, observed, sigma, truth):
    # Execute the original solver, not a modified copy. Capture its existing
    # stall message and distinguish accepted iterations from attempted ones.
    solver = inv.Inversion(observed, sigma, LAM, tag=label)
    messages = []
    previous_log = inv.log
    def capture(msg):
        messages.append(str(msg))
        log(msg)
    inv.log = capture
    start_calls = inv.FORWARD_STATS['calls']
    log(f'Start {label}; initial RMSE={np.sqrt(np.mean((e0-truth)**2)):.6f} m')
    try:
        result = solver.solve(e0.copy(), maxiter=MAXITER)
    finally:
        inv.log = previous_log
    hist = np.asarray(solver.history, dtype=float)
    calls = inv.FORWARD_STATS['calls'] - start_calls
    accepted = len(hist) - 1
    rel = float((hist[-2, 1] - hist[-1, 1]) / max(abs(hist[-2, 1]), 1e-30)) if accepted else None
    if any('GN stalled' in m for m in messages):
        reason = 'stalled_no_accepted_step'
    elif rel is not None and rel < 1e-5:
        reason = 'relative_objective_decrease_below_1e-5'
    elif result.nit >= MAXITER:
        reason = 'iteration_limit'
    else:
        reason = 'unclassified'
    pred = inv.forward(result.x)
    misfit, reg, J, rough = objective(result.x, pred, observed, sigma)
    row = dict(case=label, initial_rmse_m=float(np.sqrt(np.mean((e0-truth)**2))),
               initial_J=float(hist[0,1]), final_misfit=misfit, final_reg=reg,
               final_J=J, final_rmse_m=float(np.sqrt(np.mean((result.x-truth)**2))),
               attempted_iterations=int(result.nit), accepted_iterations=accepted,
               solver_forward_calls=calls, runtime_s=float(result.runtime),
               original_success=bool(result.success), stop_reason=reason,
               last_relative_decrease=rel, objective_recheck_delta=J-float(result.fun))
    # original_success is deliberately not interpreted as proof of convergence.
    np.savez(OUT / f'{label}.npz', e_initial=e0, e_final=result.x, history=hist,
             predicted=pred, normalized_residual=(pred-observed)/sigma,
             history_calls_relative=hist[:,0]-start_calls)
    log(f'End {label}: J={J:.6f}, RMSE={row["final_rmse_m"]:.6f} m, {reason}, calls={calls}')
    return row, result.x, pred, hist


def main():
    log(f'Output: {OUT}')
    # Check that imported code is precisely the local original module.
    if Path(inv.__file__).resolve() != WORK / 'inversion.py':
        raise RuntimeError(f'Wrong inversion module: {inv.__file__}')
    assert (inv.N_KNOT, inv.N_DATA, inv.NX, inv.K, inv.SEED, inv.FD_EPS) == (12,400,120,50,42,3.0)
    assert (inv.L, inv.DT, inv.T1) == (15000.,4.,200.)
    manifest = dict(python=sys.version, executable=sys.executable, platform=platform.platform(),
                    numpy=np.__version__, scipy=scipy.__version__, matplotlib=matplotlib.__version__,
                    lambda_value=LAM, maxiter=MAXITER, fd_eps=inv.FD_EPS, seed=inv.SEED,
                    noise_order=LEVELS, near_truth_definition='uniform offsets +3 m and -3 m at all 12 knots; diagnostic only',
                    hashes={n:sha(WORK/n) for n in ('inversion.py','sedapp_py.py','checkpoints/truth.npz','checkpoints/lam_0.001.npz')})
    (OUT/'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    with np.load(WORK/'checkpoints/truth.npz', allow_pickle=False) as ck:
        clean = ck['d_clean'].copy()
    with np.load(WORK/'checkpoints/lam_0.001.npz', allow_pickle=False) as ck:
        old_e, old_hist, old_J = ck['e_opt'].copy(), ck['hist'].copy(), float(ck['J'])
    truth = inv.E_TRUE_KNOTS.copy()
    truth_pred = inv.forward(truth)
    old_pred = inv.forward(old_e)
    delta = truth_pred-clean
    max_diff = float(np.max(np.abs(delta)))
    consistent = bool(np.allclose(truth_pred, clean, rtol=0, atol=1e-8))
    log(f'Truth forward vs archived clean: max abs difference={max_diff:.12g} m; pass={consistent}')
    rng = np.random.default_rng(inv.SEED)  # exact original sequence, not reset per level
    sigmas = {f: float(f*np.std(clean)) for f in LEVELS}
    observed = {f: clean+rng.normal(0,sigmas[f],inv.N_DATA) for f in LEVELS}
    noise_rows = []
    for f in LEVELS:
        m,r,j,q = objective(truth,truth_pred,observed[f],sigmas[f])
        injected = float(0.5*np.sum(((observed[f]-clean)/sigmas[f])**2))
        noise_rows.append(dict(noise_fraction=f,sigma_m=sigmas[f],expected_truth_misfit=inv.N_DATA/2,
                               realized_noise_misfit=injected,recomputed_truth_misfit=m,weighted_regularization=r,total_J=j))
        log(f'Noise {100*f:g}%: realized={injected:.6f}, truth misfit={m:.6f}, J={j:.6f}')
    csv_save('A1_truth_noise.csv',noise_rows)
    d,s = observed[0.03],sigmas[0.03]
    comparisons=[]
    for label,e,pred in [('truth',truth,truth_pred),('archived_solution',old_e,old_pred)]:
        m,r,j,q=objective(e,pred,d,s)
        comparisons.append(dict(case=label,misfit=m,weighted_reg=r,total_J=j,roughness=q,
                                rmse_m=float(np.sqrt(np.mean((e-truth)**2)))))
        log(f'{label}: misfit={m:.6f}, reg={r:.6f}, J={j:.6f}')
    csv_save('A2_objective_comparison.csv',comparisons)
    archive_match=bool(np.isclose(comparisons[1]['total_J'],old_J,rtol=1e-8,atol=1e-6))
    log(f'Archived J={old_J:.9f}; recomputation match={archive_match}')
    np.savez(OUT/'A_inputs_and_archive.npz', knot_t=inv.KNOT_T,time=inv.TIME,e_truth=truth,
             e_archive=old_e,archive_history=old_hist,clean_archived=clean,truth_prediction=truth_pred,
             archive_prediction=old_pred,obs_1pct=observed[.01],obs_3pct=d,obs_5pct=observed[.05],
             sigmas=np.array([sigmas[f] for f in LEVELS]),well_x=inv.WELL_X,well_indices=inv.IW)
    summary=dict(truth_max_abs_difference_m=max_diff,truth_consistency_pass=consistent,
                 archived_objective_match=archive_match,archived_J=old_J,
                 truth_J=comparisons[0]['total_J'],archive_recomputed_J=comparisons[1]['total_J'],
                 lower_feasible_truth_J=bool(comparisons[0]['total_J']<comparisons[1]['total_J']))
    (OUT/'A_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    if not consistent or not archive_match:
        raise RuntimeError('Original data/objective mismatch: inspect saved diagnostics before running GN.')
    cases=[('zero_start',np.zeros(inv.N_KNOT)),('truth_start',truth.copy()),
           ('truth_plus_3m',truth+3.),('truth_minus_3m',truth-3.)]
    rows=[]; curves={}; preds={}; histories={}
    for label,e0 in cases:
        row,e,pred,hist=run_original(label,e0,d,s,truth)
        rows.append(row); curves[label]=e; preds[label]=pred; histories[label]=hist
        csv_save('A3_original_GN_runs.csv',rows)
    # Report reproducibility without declaring exact equality a requirement.
    summary['zero_start_J']=rows[0]['final_J']
    summary['zero_start_minus_archive_J']=rows[0]['final_J']-old_J
    summary['zero_start_archive_knot_rmse_m']=float(np.sqrt(np.mean((curves['zero_start']-old_e)**2)))
    (OUT/'A_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    fig,ax=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    ax[0,0].plot(inv.TIME,inv.knots_to_sl(truth),color='black',lw=2,label='Generating truth')
    ax[0,0].plot(inv.TIME,inv.knots_to_sl(old_e),'--',label='Archived solution')
    for label,e in curves.items(): ax[0,0].plot(inv.TIME,inv.knots_to_sl(e),label=label)
    ax[0,0].set(xlabel='Time (Ma)',ylabel='Sea level (m)',title='(a) Reconstructed curves'); ax[0,0].legend(fontsize=8)
    ax[0,1].axhline(comparisons[0]['total_J'],color='black',ls='--',label='Feasible truth J')
    for label,h in histories.items(): ax[0,1].plot(np.arange(len(h)),h[:,1],marker='o',ms=3,label=label)
    ax[0,1].set(yscale='log',xlabel='Accepted iterations',ylabel='Total objective J',title='(b) Original GN histories'); ax[0,1].legend(fontsize=8)
    ax[1,0].bar(['1%','3%','5%'],[r['recomputed_truth_misfit'] for r in noise_rows]); ax[1,0].axhline(inv.N_DATA/2,color='black',ls='--',label='Expected truth misfit')
    ax[1,0].set(ylabel='Data misfit',title='(c) Truth misfit by noise level'); ax[1,0].legend(fontsize=8)
    labels=['Truth','Archive']+[r['case'] for r in rows]
    vals=[r['total_J'] for r in comparisons]+[r['final_J'] for r in rows]
    ax[1,1].bar(np.arange(len(vals)),vals); ax[1,1].set_xticks(np.arange(len(vals)),labels,rotation=25,ha='right'); ax[1,1].set(yscale='log',ylabel='Total objective J',title='(d) Final objectives')
    fig.savefig(OUT/'A_diagnostics.png',dpi=300); fig.savefig(OUT/'A_diagnostics.pdf'); plt.close(fig)
    # Residual panels use identical normalization/color scale, including outliers.
    residuals={'Generating truth':(truth_pred-d)/s,'Archived solution':(old_pred-d)/s}
    residuals.update({k:(v-d)/s for k,v in preds.items()})
    vmax=max(float(np.max(np.abs(v))) for v in residuals.values())
    fig,axes=plt.subplots(2,3,figsize=(13,7),layout='constrained',sharex=True,sharey=True)
    for a,(label,res) in zip(axes.flat,residuals.items()):
        im=a.imshow(res.reshape(len(inv.IW),inv.K),aspect='auto',origin='lower',cmap='RdBu_r',vmin=-vmax,vmax=vmax,extent=[inv.TIME[0]-inv.DT/2,inv.TIME[-1]+inv.DT/2,.5,len(inv.IW)+.5]); a.set_title(label); a.set_xlabel('Time (Ma)'); a.set_ylabel('Pseudo-well index')
    fig.colorbar(im,ax=axes,label='Standardized residual'); fig.savefig(OUT/'A_residuals.png',dpi=300); plt.close(fig)
    log('EXPERIMENT A COMPLETE. No global optimality or algorithmic convergence is inferred from success=True.')
    log(f'Results: {OUT}')

if __name__=='__main__':
    main()
