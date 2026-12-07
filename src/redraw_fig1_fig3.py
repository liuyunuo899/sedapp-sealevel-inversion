"""Plot only: read archived results; never import or run inversion/Sedapp."""
from pathlib import Path
import json, csv
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent / 'revision_results_final'
RUN_NAME = '20261202_101948_755647'  # completed run supplied by the author
RUN = ROOT / RUN_NAME
MODES = ('original', 'source_crossing')
plt.rcParams.update({'font.size': 10, 'savefig.dpi': 300, 'pdf.fonttype': 42})

def save(fig, out, name):
    for ext in ('png', 'pdf'):
        fig.savefig(out / f'{name}.{ext}', bbox_inches='tight')
    plt.close(fig)

def framework(out):
    fig, ax = plt.subplots(figsize=(9.2,5.6))
    ax.set(xlim=(0,1),ylim=(0,1)); ax.axis('off')
    def box(x,y,w,h,s,c):
        ax.add_patch(plt.Rectangle((x,y),w,h,fc=c,ec='k',lw=1.2,zorder=2))
        ax.text(x+w/2,y+h/2,s,ha='center',va='center',fontsize=9.5,zorder=3)
    def arrow(a,b):
        ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='-|>',lw=1.4,color='k',shrinkA=0,shrinkB=0))
    box(.09,.72,.24,.18,'Sea-level knots $e$\n(initial curve)', '#dfeffb')
    box(.41,.72,.24,.18,'Sedapp forward kernel\n$F(e)$: diffusion-based\nstratigraphy','#fde9c8')
    box(.73,.72,.25,.18,'Synthetic stratigraphy\nwater depth at wells','#e3f4d7')
    box(.09,.37,.24,.18,'Noisy observations\n$d_{obs}=F(e_{true})+\\epsilon$','#fff3b8')
    box(.41,.37,.24,.18,r'Misfit'+'\n'+r'$\frac{1}{2}\|(F(e)-d_{obs})/\sigma\|^2$','#f6d5d5')
    box(.73,.37,.25,.18,r'Regularisation'+'\n'+r'$\frac{\lambda}{2}\int\dot e^2dt$','#e8dff5')
    box(.41,.05,.24,.18,'Objective $J$ + solver\nGN / direct search','#f0f0f0')
    arrow((.33,.81),(.41,.81));arrow((.65,.81),(.73,.81))
    arrow((.33,.46),(.41,.46));arrow((.53,.37),(.53,.23))
    arrow((.855,.72),(.57,.55));ax.text(.74,.685,'residual',ha='center',fontsize=8.5,style='italic')
    arrow((.855,.37),(.65,.14));ax.text(.87,.255,r'$\lambda$-term',ha='center',fontsize=8.5,style='italic')
    ax.plot([.41,.035,.035],[.14,.14,.81],color='k',lw=1.4)
    arrow((.035,.81),(.09,.81));ax.text(.055,.59,'update $e$ (iterate)',rotation=90,va='center',ha='left',fontsize=8.5,style='italic')
    ax.set_title('Variational sea-level inversion with the Sedapp forward kernel',fontsize=12,pad=12)
    save(fig,out,'fig1_framework')

def lambda_figure(folder,out):
    summary=json.loads((folder/'results.json').read_text(encoding='utf-8-sig'))
    with (folder/'lcurve.csv').open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
    lams=[float(r['lambda_value']) for r in rows]; xs=[float(r['roughness']) for r in rows]; ys=[float(r['misfit']) for r in rows]
    ref=float(summary['reference_lambda']); knee=summary['lcurve_candidate']; note='Fixed reference; sampled knee '+(f'{knee:g}' if knee is not None else 'not resolved')
    with np.load(folder/'truth_observations.npz',allow_pickle=False) as a: t=a['knot_t']; truth=a['truth_knots']
    fig,axs=plt.subplots(1,2,figsize=(11,4.2)); ax=axs[0]
    ax.loglog(xs,ys,'o-',color='tab:blue'); ax.margins(x=.12,y=.15)
    offsets={.001:(-10,10),.01:(10,12),.1:(10,-5),1:(8,7),10:(10,5),100:(8,5),1000:(8,-12)}
    for l,x,y in zip(lams,xs,ys):
        dx,dy=offsets.get(l,(6,5)); ax.annotate(f'{l:g}',(x,y),xytext=(dx,dy),textcoords='offset points',ha='right' if dx<0 else 'left',va='center',fontsize=8)
    i=lams.index(ref); ax.plot(xs[i],ys[i],'o',ms=13,mfc='none',mec='tab:red',mew=2)
    ax.set(xlabel=r'Roughness $\int\dot e^2dt$ (m$^2$/Ma)',ylabel=r'Misfit $\frac{1}{2}\|(F-d)/\sigma\|^2$',title=f'(a) L-curve — reference $\\lambda$ = {ref:g}\n({note})')
    ax=axs[1];ax.plot(t,truth,'k-',lw=2.2,label='Truth')
    for c,l in zip(plt.cm.viridis(np.linspace(0,1,len(lams))),lams):
        case=folder/'checkpoints_revised'/f'lam_{l:g}'
        info=json.loads((case/'summary.json').read_text(encoding='utf-8-sig'))
        with np.load(case/'final.npz',allow_pickle=False) as a: e=a['e_opt']; assert np.allclose(a['knot_t'],t)
        ax.plot(t,e,color=c,lw=2.2 if l==ref else 1.1,label=f'$\\lambda$={l:g} (RMSE {info["rmse"]:.1f})')
    ax.set(xlabel='Time (Ma)',ylabel='Relative sea level (m)',title=r'(b) Recovered curves per $\lambda$')
    ax.legend(loc='lower right', bbox_to_anchor=(.99,.015), ncol=2, fontsize=7, framealpha=.95, columnspacing=.8, handlelength=1.7, handletextpad=.45, borderpad=.45, labelspacing=.35)
    for a in axs:a.grid(alpha=.22)
    fig.tight_layout();save(fig,out,'fig3_lambda_sensitivity')

def main():
    if not RUN.is_dir(): raise FileNotFoundError(f'Completed results not found: {RUN}')
    for mode in MODES:
        folder=RUN/mode;out=folder/'figures_layout_fixed';out.mkdir(exist_ok=True)
        framework(out);lambda_figure(folder,out);print('Saved:',out)
    print('Plot-only finished; no forward modelling or inversion performed.')
if __name__=='__main__':main()
