"""Add position-cluster uncertainty and model-level diagnostics to Phase 2B."""
from __future__ import annotations
import csv, json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'ket_qua'/'02b_workpiece_evaluation'
SEED=20261214
N_BOOT=10000

def readcsv(name):
    with (OUT/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def writecsv(name,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def cluster_bootstrap(rows,reference,candidate,rng):
    ref={r['filename']:r for r in rows if r['model']==reference and r['success']=='True'}
    cand={r['filename']:r for r in rows if r['model']==candidate and r['success']=='True'}
    ids=sorted(set(ref)&set(cand));groups={}
    for f in ids:groups.setdefault(ref[f]['position_id'],[]).append(f)
    keys=sorted(groups)
    if len(keys)<2:return {'paired_positions':len(keys),'paired_images':len(ids),'mae_change_ci95_low':None,'mae_change_ci95_high':None,'rmse_change_ci95_low':None,'rmse_change_ci95_high':None}
    vals=[]
    for _ in range(N_BOOT):
        sampled=rng.choice(keys,size=len(keys),replace=True)
        fs=[f for p in sampled for f in groups[p]]
        er=np.array([float(cand[f]['signed_error_mm'])-float(ref[f]['signed_error_mm']) for f in fs])
        ar=np.array([float(ref[f]['signed_error_mm']) for f in fs]);ac=np.array([float(cand[f]['signed_error_mm']) for f in fs])
        vals.append((np.mean(np.abs(ac))-np.mean(np.abs(ar)),np.sqrt(np.mean(ac*ac))-np.sqrt(np.mean(ar*ar))))
    v=np.asarray(vals)
    return {'paired_positions':len(keys),'paired_images':len(ids),'mae_change_ci95_low':float(np.percentile(v[:,0],2.5)),'mae_change_ci95_high':float(np.percentile(v[:,0],97.5)),'rmse_change_ci95_low':float(np.percentile(v[:,1],2.5)),'rmse_change_ci95_high':float(np.percentile(v[:,1],97.5))}
def linear_fit(x,y):
    x=np.asarray(x,float);y=np.asarray(y,float);b=np.linalg.lstsq(np.column_stack([np.ones(len(x)),x]),y,rcond=None)[0];pred=b[0]+b[1]*x;sst=np.sum((y-y.mean())**2)
    return {'n_positions':len(x),'pearson_r':float(np.corrcoef(x,y)[0,1]) if np.std(x)>0 and np.std(y)>0 else None,'slope_mm_per_mm':float(b[1]),'r_squared':float(1-np.sum((y-pred)**2)/sst) if sst else None}
def main():
    measurements=readcsv('measurements_by_image.csv');summary=readcsv('model_comparison.csv');rng=np.random.default_rng(SEED)
    detail=[];bootstrap=[]
    cached=readcsv('paired_cluster_bootstrap.csv') if (OUT/'paired_cluster_bootstrap.csv').exists() else []
    for exp in ('geometry_isolation','end_to_end'):
        for model in sorted({r['model'] for r in measurements}):
            rs=[r for r in measurements if r['experiment']==exp and r['model']==model]
            good=[r for r in rs if r['success']=='True' and r['diameter_mm'] not in ('',None)]
            def mean(key):
                x=[float(r[key]) for r in good if r.get(key) not in ('',None)]
                return float(np.mean(x)) if x else None
            sm=next(r for r in summary if r['experiment']==exp and r['model']==model and r['split']=='all_125')
            pos=[r for r in readcsv('measurements_by_position.csv') if r['experiment']==exp and r['model']==model and r['bias_mm'] not in ('',None)]
            detail.append({'experiment':exp,'model':model,**sm,'mean_diameter_mm':mean('diameter_mm'),'mean_fitting_rmse_mm':mean('fitting_rmse_mm'),'mean_inlier_ratio':mean('ransac_inlier_ratio'),'mean_position_bias_sd_mm':float(np.std([float(r['bias_mm']) for r in pos],ddof=1)) if len(pos)>1 else None})
        ref='P1_H0_baseline_saved'
        for cand in sorted({r['model'] for r in measurements}):
            if cand==ref:continue
            old=next((r for r in cached if r['experiment']==exp and r['reference']==ref and r['candidate']==cand and r['seed']==str(SEED) and r['bootstrap_replicates']==str(N_BOOT)),None)
            row=dict(old) if old else {'experiment':exp,'reference':ref,'candidate':cand,'seed':SEED,'bootstrap_replicates':N_BOOT,**cluster_bootstrap([r for r in measurements if r['experiment']==exp],ref,cand,rng)}
            bootstrap.append(row)
    writecsv('model_detail.csv',detail);writecsv('paired_cluster_bootstrap.csv',bootstrap)
    fixed=[]
    for exp in ('geometry_isolation','end_to_end'):
        erows=[r for r in measurements if r['experiment']==exp]
        base={r['filename']:r for r in erows if r['model']=='P1_H0_baseline_saved'}
        for model in sorted({r['model'] for r in erows}):
            cand={r['filename']:r for r in erows if r['model']==model and r['success']=='True'}
            common=sorted(set(base)&set(cand));bypos={}
            for f in common:
                b=base[f];c=cand[f]
                if b['center_x_mm'] in ('',None) or b['center_y_mm'] in ('',None):continue
                key=b['position_id'];bypos.setdefault(key,[]).append({'x':float(b['center_x_mm']),'y':float(b['center_y_mm']),'r':float(b['radial_distance_mm']),'e':float(c['signed_error_mm'])})
            pos=[{'x':np.mean([q['x'] for q in v]),'y':np.mean([q['y'] for q in v]),'r':np.mean([q['r'] for q in v]),'e':np.mean([q['e'] for q in v])} for v in bypos.values()]
            for factor,key in [('baseline_machine_x_mm','x'),('baseline_machine_y_mm','y'),('baseline_machine_radial_mm','r')]:fixed.append({'experiment':exp,'model':model,'reference':'fixed H0-baseline center coordinates; position_id paired','factor':factor,**linear_fit([q[key] for q in pos],[q['e'] for q in pos])})
    writecsv('fixed_reference_spatial_regression.csv',fixed)
    figdir=OUT/'figures';figdir.mkdir(exist_ok=True)
    # Signed-error box plots; same vertical scale and zero line for each experiment.
    for exp in ('geometry_isolation','end_to_end'):
        names=sorted({r['model'] for r in measurements})
        data=[[float(r['signed_error_mm']) for r in measurements if r['experiment']==exp and r['model']==m and r['success']=='True'] for m in names]
        fig,ax=plt.subplots(figsize=(12,6));ax.boxplot(data,tick_labels=names,showfliers=True);ax.axhline(0,color='black',lw=1);ax.set_ylabel('Signed diameter error (mm)');ax.set_title(f'{exp}: diameter error by model');ax.tick_params(axis='x',rotation=35);fig.tight_layout();fig.savefig(figdir/f'{exp}_error_boxplot.png',dpi=160);plt.close(fig)
        allv=np.array([v for group in data for v in group]);lim=max(abs(allv.min()),abs(allv.max()))
        fig,ax=plt.subplots(figsize=(11,5));mae=[float(next(r for r in detail if r['experiment']==exp and r['model']==m)['mae_mm']) for m in names];rmse=[float(next(r for r in detail if r['experiment']==exp and r['model']==m)['rmse_mm']) for m in names]
        x=np.arange(len(names));ax.bar(x-.2,mae,.4,label='MAE');ax.bar(x+.2,rmse,.4,label='RMSE');ax.set_xticks(x,names,rotation=35);ax.set_ylabel('Diameter error (mm)');ax.set_title(f'{exp}: MAE and RMSE');ax.legend();fig.tight_layout();fig.savefig(figdir/f'{exp}_mae_rmse_comparison.png',dpi=160);plt.close(fig)
    # Calibration and independent geometry comparisons.
    cal=list(csv.DictReader((ROOT/'ket_qua/01b_calibration_target_correction/calibration_comparison.csv').open(encoding='utf-8-sig')))
    names=[r['model'] for r in cal];vals=[float(r['global_rms_px']) for r in cal]
    fig,ax=plt.subplots(figsize=(8,5));ax.bar(names,vals,color=['#667085','#3574b5','#d97706']);ax.set_ylabel('Global reprojection RMSE (px)');ax.set_title('Calibration reprojection comparison');ax.tick_params(axis='x',rotation=20);fig.tight_layout();fig.savefig(ROOT/'ket_qua/01b_calibration_target_correction/figures/calibration_reprojection_comparison.png',dpi=160);plt.close(fig)
    geom=list(csv.DictReader((ROOT/'ket_qua/02b_geometry_validation/geometry_comparison.csv').open(encoding='utf-8-sig')))
    g=[r for r in geom if r['candidate'] in ('H1','H2') and r['rigid_shape_rmse_mm']]
    fig,ax=plt.subplots(figsize=(10,5));labels=[r['model']+'/'+r['candidate'] for r in g];ax.bar(labels,[float(r['rigid_shape_rmse_mm']) for r in g],color='#3574b5');ax.set_ylabel('Independent rigid-shape RMSE (mm)');ax.set_title('Independent ChArUco validation');ax.tick_params(axis='x',rotation=35);fig.tight_layout();fig.savefig(ROOT/'ket_qua/02b_geometry_validation/figures/independent_rigid_shape_rmse.png',dpi=160);plt.close(fig)
    residual=list(csv.DictReader((ROOT/'ket_qua/02b_geometry_validation/rigid_alignment_errors.csv').open(encoding='utf-8-sig')))
    fig,axes=plt.subplots(2,4,figsize=(16,8));
    for ax,(name,ht) in zip(axes.flat,[(m,h) for m in 'ABCD' for h in ('H1','H2')]):
        rs=[r for r in residual if r['model']==name and r['candidate']==ht];x=np.array([float(r['predicted_local_x_mm']) for r in rs]);y=np.array([float(r['predicted_local_y_mm']) for r in rs]);dx=np.array([float(r['reference_x_mm'])-float(r['aligned_x_mm']) for r in rs]);dy=np.array([float(r['reference_y_mm'])-float(r['aligned_y_mm']) for r in rs]);ax.quiver(x,y,dx,dy,angles='xy',scale_units='xy',scale=1,color='#b42318');ax.set_title(f'{name}/{ht}: residual vectors');ax.set_xlabel('Board X (mm)');ax.set_ylabel('Board Y (mm)');ax.set_aspect('equal',adjustable='box')
    fig.suptitle('Validation residual vector field (not to scale across different model origins)');fig.tight_layout();fig.savefig(ROOT/'ket_qua/02b_geometry_validation/figures/validation_residual_vector_fields.png',dpi=160);plt.close(fig)
    # Validation pitch error by axis and span group, all models on a shared zero-centered scale.
    geom=[r for r in geom if r['candidate'] in ('H1','H2','H0') and r['group'] in ('X_adjacent','Y_adjacent')]
    fig,axes=plt.subplots(1,2,figsize=(14,5))
    for ax,axis in zip(axes,('X','Y')):
        g=[r for r in geom if r['group']==f'{axis}_adjacent'];labels=[r['model']+'/'+r['candidate'] for r in g];v=[float(r['bias_mm']) for r in g];ax.bar(labels,v,color='#3574b5');ax.axhline(0,color='black',lw=1);ax.set_title(f'{axis} adjacent pitch error');ax.set_ylabel('Mean signed spacing error (mm)');ax.tick_params(axis='x',rotation=60)
    fig.tight_layout();fig.savefig(ROOT/'ket_qua/02b_geometry_validation/figures/adjacent_spacing_error_xy.png',dpi=160);plt.close(fig)
    print(json.dumps({'detail_rows':len(detail),'bootstrap_rows':len(bootstrap),'seed':SEED,'replicates':N_BOOT,'plots':10},indent=2))
if __name__=='__main__':main()
