"""Read-only integrity and numerical consistency checks for the supplied archive."""
from pathlib import Path
import ast
import csv
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parent
RUN = ROOT / 'src/revision_results_final/20261202_101948_755647'
LEGACY = ROOT / 'supplementary_experiments'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    count = 0
    for line in (ROOT / 'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():
        expected, name = line.split('  ', 1)
        p = ROOT / name
        if not p.is_file() or digest(p) != expected:
            raise RuntimeError(f'Archive hash mismatch: {name}')
        count += 1
    print(f'Archive integrity: {count} files match SHA256SUMS.txt')
    manifest = json.loads((RUN / 'manifest.json').read_text(encoding='utf-8-sig'))
    for name, expected in manifest['sha256'].items():
        assert digest(ROOT / 'src' / name) == expected, name
    print('Final source hashes: both match completed-run manifest')
    for p in [*LEGACY.glob('*.py'), *(ROOT/'src').glob('*.py')]:
        ast.parse(p.read_text(encoding='utf-8-sig'), filename=str(p))
    print('Syntax: all included Python scripts parse')
    with (RUN/'all_results.csv').open(encoding='utf-8-sig', newline='') as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==20
    for row in rows:
        p=RUN/row['kernel']/'checkpoints_revised'/row['case']/'final.npz'
        with np.load(p,allow_pickle=False) as z:
            e=z['e_opt']; truth=z['truth']; dt=np.diff(z['knot_t']); slopes=np.diff(e)/dt
            m=float(.5*np.sum(((z['predicted']-z['obs'])/float(z['sigma']))**2))
            lam=float(row['lambda_value']); beta=float(manifest['smoothed_tv_beta'])
            if row['penalty']=='H1': reg=float(.5*lam*np.sum(dt*slopes**2))
            elif row['penalty']=='TV': reg=float(lam*np.sum(dt*(np.sqrt(slopes**2+beta)-np.sqrt(beta))))
            else: raise RuntimeError('Unknown penalty: '+row['penalty'])
            vals={'rmse':float(np.sqrt(np.mean((e-truth)**2))), 'misfit':m,'reg':reg,'J':m+reg,'residual_rms':float(np.sqrt(2*m/len(z['obs'])))}
            for key,v in vals.items():
                np.testing.assert_allclose(v,float(row[key]),rtol=1e-9,atol=1e-8,err_msg=f'{row["kernel"]}/{row["case"]}: {key}')
                if key in z.files: np.testing.assert_allclose(v,float(z[key]),rtol=1e-9,atol=1e-8)
        if row['case']=='lam_0.001': print(f'{row["kernel"]}: RMSE={vals["rmse"]:.6f} m, misfit={m:.6f}, J={m+reg:.6f}')
    print('All 20 final cases: archived metrics independently recalculated from saved arrays')
    with np.load(LEGACY/'checkpoints/truth.npz',allow_pickle=False) as a, np.load(RUN/'original/truth_observations.npz',allow_pickle=False) as b:
        err=float(np.max(np.abs(a['d_clean']-b['d_clean'])))
    print(f'Original archived vs final original noise-free prediction: max absolute difference {err:.3e} m')
    for rel in ['experiment_A/20261201_105622_194362','experiment_B/20261201_150025_088064','experiment_C/20261202_093811_891774','experiment_D/20261202_100543_946881']:
        m=json.loads((LEGACY/'revision_results'/rel/'manifest.json').read_text(encoding='utf-8-sig'))
        for name,expected in m['hashes'].items():
            actual=LEGACY/name
            if not actual.is_file() and name.lower()=="revision_b_landscape.py":
                actual=LEGACY/"revision_B_landscape.py"
            assert digest(actual)==expected, name
        if 'script_sha256' in m:
            script='revision_C_optimization.py' if rel.startswith('experiment_C') else 'revision_D_baseline.py'
            assert digest(LEGACY/script)==m['script_sha256'],script
    c=LEGACY/'revision_results/experiment_C/20261202_093811_891774'
    d=LEGACY/'revision_results/experiment_D/20261202_100543_946881'
    cm=json.loads((c/'manifest.json').read_text(encoding='utf-8-sig'))
    for original,expected in cm['prior_manifests'].items():
        parts=original.replace(chr(92),'/').split('/')
        actual=LEGACY/'revision_results'/parts[-2]/parts[-1]/'manifest.json'
        assert digest(actual)==expected, str(actual)
    dm=json.loads((d/'manifest.json').read_text(encoding='utf-8-sig'))
    for name,key in [('manifest.json','source_C_manifest_sha256'),('C_inputs.npz','source_C_inputs_sha256'),('C_results.csv','source_C_results_sha256')]:
        assert digest(c/name)==dm[key],name
    print('Supplementary dependencies: A–D source/checkpoint hashes and B/C pilot manifest links match')
    print('Checks complete. This is an archive audit, not a full inversion rerun.')

if __name__=='__main__':
    main()
