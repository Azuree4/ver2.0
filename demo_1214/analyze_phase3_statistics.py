"""Phase 3 aggregate metrics, paired position-cluster bootstrap and figures."""
from __future__ import annotations
import csv,json
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent;OUT=ROOT/'ket_qua'/'03_boundary_refinement';N_BOOT=5000;SEED=20261214
def read(n):
    with (OUT/n).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(n,rows):
    if not rows:return
    with (OUT/n).open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def metrics(rs):
    g=[r for r in rs if r['success']=='True' and r['diameter_mm'] not in ('',None)];e=np.asarray([float(r['signed_error_mm']) for r in g]);a=np.abs(e)
    return {'n':len(rs),'success':len(g),'failure':len(rs)-len(g),'success_rate_percent':100*len(g)/len(rs) if rs else None,'fallback_count':sum(r['fallback']=='True' for r in rs),'fallback_rate_percent':100*np.mean([r['fallback']=='True' for r in rs]) if rs else None,'mean_diameter_mm':float(np.mean([float(r['diameter_mm']) for r in g])) if g else None,'bias_mm':float(e.mean()) if len(e) else None,'mae_mm':float(a.mean()) if len(e) else None,'rmse_mm':float(np.sqrt(np.mean(e*e))) if len(e) else None,'std_error_ddof1_mm':float(e.std(ddof=1)) if len(e)>1 else None,'median_abs_error_mm':float(np.median(a)) if len(e) else None,'p95_abs_error_mm':float(np.percentile(a,95)) if len(e) else None,'max_abs_error_mm':float(a.max()) if len(e) else None}
def pos_bootstrap(rows,stage,model,method,refmethod,rng):
    sub=[r for r in rows if r['experiment_stage']==stage and r['model']==model and r['method'] in (method,refmethod)];positions=sorted({r['position_id'] for r in sub});reps=sorted({r['repeat_id'] for r in sub});
    def cube(m,key):
        dic={(r['position_id'],r['repeat_id']):r for r in sub if r['method']==m};a=np.full((len(positions),len(reps)),np.nan)
        for i,p in enumerate(positions):
            for j,rep in enumerate(reps):
                r=dic.get((p,rep));v=r.get(key) if r else None
                if r and r['success']=='True' and v not in ('',None):a[i,j]=float(v)
        return a
    cand=cube(method,'signed_error_mm');ref=cube(refmethod,'signed_error_mm');cd=cube(method,'diameter_mm');rd=cube(refmethod,'diameter_mm');common=np.isfinite(cand)&np.isfinite(ref);cand=np.where(common,cand,np.nan);ref=np.where(common,ref,np.nan);cd=np.where(common,cd,np.nan);rd=np.where(common,rd,np.nan)
    if common.sum()<2:return {'paired_positions':0,'paired_images':int(common.sum())}
    ix=rng.integers(0,len(positions),(N_BOOT,len(positions)));ce=cand[ix];re=ref[ix];cdiam=cd[ix];rdiam=rd[ix]
    d_mae=np.nanmean(np.abs(ce),axis=(1,2))-np.nanmean(np.abs(re),axis=(1,2));d_rmse=np.sqrt(np.nanmean(ce**2,axis=(1,2)))-np.sqrt(np.nanmean(re**2,axis=(1,2)));d_bias=np.nanmean(ce,axis=(1,2))-np.nanmean(re,axis=(1,2))
    def pooled(x):
        v=np.nanvar(x,axis=2,ddof=1);ok=np.sum(np.isfinite(x),axis=2)>=2;return np.sqrt(np.nansum(np.where(ok,v,np.nan),axis=1)/np.maximum(1,ok.sum(axis=1)))
    d_rep=pooled(cdiam)-pooled(rdiam)
    def ci(x):return [float(np.nanpercentile(x,2.5)),float(np.nanpercentile(x,97.5))]
    return {'paired_positions':len(positions),'paired_images':int(common.sum()),'delta_MAE_ci95_low':ci(d_mae)[0],'delta_MAE_ci95_high':ci(d_mae)[1],'delta_RMSE_ci95_low':ci(d_rmse)[0],'delta_RMSE_ci95_high':ci(d_rmse)[1],'delta_bias_ci95_low':ci(d_bias)[0],'delta_bias_ci95_high':ci(d_bias)[1],'delta_repeatability_sd_ci95_low':ci(d_rep)[0],'delta_repeatability_sd_ci95_high':ci(d_rep)[1]}
def main():
    rows=read('measurements_by_image.csv');rng=np.random.default_rng(SEED);base=read('measurements_by_position.csv');quality=read('boundary_quality.csv')
    sums=[]
    for stage,model,method,sigma in sorted({(r['experiment_stage'],r['model'],r['method'],r['sigma_px']) for r in rows},key=str):
        rs=[r for r in rows if (r['experiment_stage'],r['model'],r['method'],r['sigma_px'])==(stage,model,method,sigma)]
        for split in ('all_125','development','repeat_seen_positions','holdout_unseen_positions'):
            q=rs if split=='all_125' else [r for r in rs if r['split']==split];sums.append({'experiment_stage':stage,'model':model,'method':method,'sigma_px':sigma,'split':split,**metrics(q)})
    write('method_comparison.csv',sums)
    # Repeatability at each fixed physical position; positions are the independent clusters.
    reps=[]
    for stage,model,method,sigma in sorted({(r['experiment_stage'],r['model'],r['method'],r['sigma_px']) for r in rows},key=str):
        rs=[r for r in rows if (r['experiment_stage'],r['model'],r['method'],r['sigma_px'])==(stage,model,method,sigma)]
        for p in range(1,26):
            q=[r for r in rs if r['position_id']==f'P{p:02d}' and r['success']=='True'];
            def sd(k):
                x=[float(r[k]) for r in q if r.get(k) not in ('',None)];return float(np.std(x,ddof=1)) if len(x)>1 else None
            reps.append({'experiment_stage':stage,'model':model,'method':method,'sigma_px':sigma,'position_id':f'P{p:02d}','repeat_count':len(q),'diameter_sd_mm':sd('diameter_mm'),'center_x_sd_mm':sd('center_x_mm'),'center_y_sd_mm':sd('center_y_mm')})
    write('repeatability.csv',reps)
    # Position-level regression prevents 5 repeats from masquerading as independent positions.
    pmeans=[];reg=[]
    with (ROOT/'ket_qua'/'02b_workpiece_evaluation'/'measurements_by_image.csv').open(encoding='utf-8-sig',newline='') as f:p2=list(csv.DictReader(f))
    ref={r['filename']:r for r in p2 if r['experiment']=='geometry_isolation' and r['model']=='P1_H0_baseline_saved'}
    for stage,model,method,sigma in sorted({(r['experiment_stage'],r['model'],r['method'],r['sigma_px']) for r in rows},key=str):
        rs=[r for r in rows if (r['experiment_stage'],r['model'],r['method'],r['sigma_px'])==(stage,model,method,sigma) and r['success']=='True' and r['filename'] in ref];pos=[]
        for pid in sorted({r['position_id'] for r in rs}):
            q=[r for r in rs if r['position_id']==pid];b=[ref[r['filename']] for r in q];rec={'experiment_stage':stage,'model':model,'method':method,'sigma_px':sigma,'position_id':pid,'mean_error_mm':float(np.mean([float(r['signed_error_mm']) for r in q])),'reference_x_mm':float(np.mean([float(r['center_x_mm']) for r in b])),'reference_y_mm':float(np.mean([float(r['center_y_mm']) for r in b])),'reference_radial_mm':float(np.mean([float(r['radial_distance_mm']) for r in b]))};pos.append(rec);pmeans.append(rec)
        for factor,key in [('fixed_H0_x_mm','reference_x_mm'),('fixed_H0_y_mm','reference_y_mm'),('fixed_H0_radial_mm','reference_radial_mm')]:
            x=np.array([r[key] for r in pos]);y=np.array([r['mean_error_mm'] for r in pos]);
            if len(x)>=3 and np.std(x)>0 and np.std(y)>0:
                b=np.linalg.lstsq(np.column_stack([np.ones(len(x)),x]),y,rcond=None)[0];pr=b[0]+b[1]*x;sst=np.sum((y-y.mean())**2);reg.append({'experiment_stage':stage,'model':model,'method':method,'sigma_px':sigma,'factor':factor,'n_positions':len(x),'pearson_r':float(np.corrcoef(x,y)[0,1]),'slope_mm_per_mm':float(b[1]),'r_squared':float(1-np.sum((y-pr)**2)/sst) if sst else None})
    write('measurements_by_position.csv',pmeans);write('spatial_regression_position_means.csv',reg)
    # Paired cluster bootstrap for method-vs-M0 and model/frame interaction contrasts.
    boots=[]
    for stage,model,method,sigma in sorted({(r['experiment_stage'],r['model'],r['method'],r['sigma_px']) for r in rows},key=str):
        if method=='M0':continue
        boot=pos_bootstrap(rows,stage,model,method,'M0',rng);boots.append({'comparison':'method_vs_M0','experiment_stage':stage,'model':model,'candidate':method,'sigma_px':sigma,'reference':'M0','seed':SEED,'bootstrap_replicates':N_BOOT,**boot})
    write('paired_bootstrap.csv',boots)
    # Paired contrasts between geometry models for the same method. Coordinates
    # are compared only as diameter error; local-frame centers are not mixed.
    geom=[];models=['H0_baseline','A_H2','D_H1','D_H2'];methods=['M0','M1','M2','M3A','M3B','M4','M5']
    def gmethod(r):return 'M1' if r['method']=='M1_sigma_0.8' else r['method']
    for method in methods:
        by={(r['model'],r['position_id'],r['repeat_id']):r for r in rows if gmethod(r)==method and ((r['model']=='D_H2' and r['experiment_stage']=='stage1_D_H2') or (r['model']!='D_H2' and r['experiment_stage']=='stage2_geometry_interaction'))}
        for candidate in models[1:]:
            reference=models[0]
            pairs=[(p,rep,by.get((candidate,p,rep)),by.get((reference,p,rep))) for p in sorted({r['position_id'] for r in rows}) for rep in sorted({r['repeat_id'] for r in rows})]
            pairs=[z for z in pairs if z[2] and z[3] and z[2]['success']=='True' and z[3]['success']=='True']
            if not pairs:continue
            positions=sorted({z[0] for z in pairs}); rng2=np.random.default_rng(SEED+len(geom)); draws=rng2.integers(0,len(positions),(N_BOOT,len(positions)))
            deltas=[]
            for _,_,a,b in pairs:deltas.append((float(a['signed_error_mm']),float(b['signed_error_mm'])))
            cubes={p:[(float(a['signed_error_mm']),float(b['signed_error_mm'])) for pp,_,a,b in pairs if pp==p] for p in positions}
            d_mae=[];d_rmse=[]
            for ix in draws:
                aa=[];bb=[]
                for k in ix:
                    for x,y in cubes[positions[k]]:aa.append(x);bb.append(y)
                d_mae.append(np.mean(np.abs(aa))-np.mean(np.abs(bb)));d_rmse.append(np.sqrt(np.mean(np.square(aa)))-np.sqrt(np.mean(np.square(bb))))
            geom.append({'comparison':'candidate_vs_H0_same_method','method':method,'candidate_model':candidate,'reference_model':reference,'paired_positions':len(positions),'paired_images':len(pairs),'delta_MAE_candidate_minus_H0_mm':float(np.mean([np.mean(np.abs([x for x,y in deltas]))-np.mean(np.abs([y for x,y in deltas]))])),'delta_MAE_ci95_low':float(np.percentile(d_mae,2.5)),'delta_MAE_ci95_high':float(np.percentile(d_mae,97.5)),'delta_RMSE_ci95_low':float(np.percentile(d_rmse,2.5)),'delta_RMSE_ci95_high':float(np.percentile(d_rmse,97.5)),'seed':SEED,'bootstrap_replicates':N_BOOT})
    write('geometry_interaction/model_pair_comparison.csv',geom)
    # Failure and uncertainty cases remain explicit, without removing them from denominators.
    failures=[r for r in rows if r['success']!='True' or r['fallback']=='True'];write('failure_cases.csv',failures)
    rt=read('runtime_by_image.csv')
    if rt and 'runtime_ms' in rt[0]:
        runtime=[]
        for model,method,sigma in sorted({(r['model'],r['method'],r['sigma_px']) for r in rt},key=str):
            x=np.asarray([float(r['runtime_ms']) for r in rt if (r['model'],r['method'],r['sigma_px'])==(model,method,sigma)]);runtime.append({'model':model,'method':method,'sigma_px':sigma,'n':len(x),'runtime_mean_ms':float(x.mean()),'runtime_median_ms':float(np.median(x)),'runtime_p95_ms':float(np.percentile(x,95)),'runtime_max_ms':float(x.max())})
        write('runtime_comparison.csv',runtime)
    else:
        runtime=read('runtime_comparison.csv')
    fig=OUT/'figures';fig.mkdir(exist_ok=True)
    # Error heatmaps use one common signed-error scale centered at zero.
    good=[r for r in rows if r['success']=='True' and r['signed_error_mm'] not in ('',None)];lim=max(abs(float(r['signed_error_mm'])) for r in good)
    for stage,model,method,sigma in sorted({(r['experiment_stage'],r['model'],r['method'],r['sigma_px']) for r in rows},key=str):
        rs=[r for r in rows if (r['experiment_stage'],r['model'],r['method'],r['sigma_px'])==(stage,model,method,sigma)];cells=[]
        for rr in range(4,-1,-1):
            line=[]
            for cc in range(5):
                pid=f'P{rr*5+cc+1:02d}';q=[r for r in rs if r['position_id']==pid and r['success']=='True' and r['signed_error_mm'] not in ('',None)];v=float(np.mean([float(r['signed_error_mm']) for r in q])) if q else np.nan;norm=.5 if not np.isfinite(v) else .5+.5*np.clip(v/lim,-1,1);color=cv2.applyColorMap(np.uint8([[norm*255]]),cv2.COLORMAP_TURBO)[0,0];im=np.full((100,120,3),color,np.uint8);cv2.putText(im,pid,(7,27),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,0,0),2);cv2.putText(im,'NA' if not np.isfinite(v) else f'{v:+.3f}',(7,67),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,0,0),2);line.append(im)
            cells.append(np.hstack(line))
        cv2.imwrite(str(fig/f'{stage}_{model}_{method}_bias_5x5.png'),np.vstack(cells))
    for stage in sorted({r['experiment_stage'] for r in rows}):
        rs=[r for r in rows if r['experiment_stage']==stage and r['success']=='True' and r['signed_error_mm'] not in ('',None)];keys=sorted({(r['model'],r['method'],r['sigma_px']) for r in rs},key=str);data=[[float(r['signed_error_mm']) for r in rs if (r['model'],r['method'],r['sigma_px'])==k] for k in keys];labels=[f'{m}/{v}'+(f' σ={s}' if s not in ('',None) else '') for m,v,s in keys]
        figg,ax=plt.subplots(figsize=(max(12,len(keys)*.55),6));ax.boxplot(data,tick_labels=labels,showfliers=False);ax.axhline(0,color='black',lw=1);ax.set_ylabel('Signed diameter error (mm)');ax.set_title(f'{stage}: M0–M5 and geometry comparison');ax.tick_params(axis='x',rotation=70);figg.tight_layout();figg.savefig(fig/f'{stage}_error_boxplot.png',dpi=160);plt.close(figg)
    figg,ax=plt.subplots(figsize=(10,5));keys=[(r['model'],r['method'],r['sigma_px']) for r in runtime];med=np.array([float(r['runtime_median_ms']) for r in runtime]);p95=np.array([float(r['runtime_p95_ms']) for r in runtime]);ax.bar(range(len(keys)),med,yerr=np.vstack([np.zeros(len(med)),np.maximum(0,p95-med)]),capsize=2);ax.set_xticks(range(len(keys)),[f'{m}/{v}' for m,v,s in keys],rotation=70);ax.set_ylabel('Median runtime (ms; whisker to P95)');ax.set_title('Phase 3 module runtime');figg.tight_layout();figg.savefig(fig/'runtime_comparison.png',dpi=160);plt.close(figg)
    print(json.dumps({'summary_rows':len(sums),'bootstrap_rows':len(boots),'runtime_rows':len(runtime),'heatmaps':len({(r['experiment_stage'],r['model'],r['method'],r['sigma_px']) for r in rows})},indent=2))
if __name__=='__main__':main()
