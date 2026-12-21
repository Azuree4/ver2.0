#!/usr/bin/env python3
"""Isolated Phase 3B contour ablation and geometric-prior audit (D/H2)."""
from __future__ import annotations
import csv, json, math, sys, time
from pathlib import Path
import cv2, numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import optimize_threshold as opt
import run_phase3_boundary as p3
from vision.boundary.refine import refine, resample_closed
from vision.boundary.phase3b import refine_prior

OUT=ROOT/'ket_qua'/'03b_boundary_audit'; NOM=41.9125
P2=ROOT/'ket_qua'/'02b_workpiece_evaluation'; V=ROOT/'ket_qua'/'02b_geometry_validation'

def writecsv(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
def readcsv(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def fit(points,H,pose):
    if len(points)<30:return None
    xy=p3.plane_z(p3.trans(points,H),pose)
    f=p3.fit_circle(xy)
    if f is None:return None
    return f
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    for d in ('configs','contour_ablation','pixel_convention','geometric_prior','profile_analysis','synthetic_validation','measurements','figures','tests'):(OUT/d).mkdir(parents=True,exist_ok=True)
    cfg=p3.rdj(ROOT/'configs'/'phase3_boundary.json');BC=cfg['boundary']
    (OUT/'configs'/'phase3_boundary.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    K0D= p3.rdj(ROOT/'camera_calibration_KD_reference.json');K0=np.asarray(K0D['camera_matrix'],float);D0=np.asarray(K0D['distortion_coefficients'],float)
    cal=np.load(ROOT/'ket_qua'/'01b_calibration_target_correction'/'calibration_measured.npz');K=cal['camera_matrix'];D=cal['distortion_coefficients'].reshape(-1)
    H=np.asarray(p3.rdj(V/'homographies'/'D_H2.json')['H_undistorted_pixel_to_local_board_mm'],float)
    po=p3.pose_model('D_H2',K,H)
    conf=p3.rdj(ROOT/'best_vision_config.json')['parameters'];rawdir=ROOT/'phoi_tron'/'raw'
    bg=cv2.imread(str(rawdir/'nen.jpg'));bg=cv2.undistort(bg,K0,D0,None,K0);roi=opt.board_roi(bg)
    sample_bg={'image':bg,'lab':cv2.cvtColor(bg,cv2.COLOR_BGR2LAB),'hsv':cv2.cvtColor(bg,cv2.COLOR_BGR2HSV),'bg_lab':cv2.cvtColor(bg,cv2.COLOR_BGR2LAB),'bg_hsv':cv2.cvtColor(bg,cv2.COLOR_BGR2HSV),'roi':roi}
    paths=sorted(rawdir.glob('CIR_P*_R*.jpg'))
    if len(paths)!=125:raise RuntimeError(f'expected 125 images, got {len(paths)}')
    rows=[];diag=[];prior_audit=[];fail=[]
    for n,path in enumerate(paths,1):
        t0=time.perf_counter();m=__import__('re').search(r'CIR_P(\d+)_R(\d+)',path.stem);pos,rep=map(int,m.groups())
        raw=cv2.imread(str(path));sample=opt.prep_sample(path,pos,bg,K0,D0,K0,roi);mask=opt.candidate_mask(conf,sample)
        cs,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE);cs=sorted(cs,key=cv2.contourArea,reverse=True)
        if not cs:
            fail.append({'filename':path.name,'reason':'no contour'});continue
        src=cs[0].reshape(-1,2).astype(np.float32)
        rawpts=p3.raw_from_undist(src,K0,D0);pts=p3.undist_from_raw(rawpts,K,D)
        bmask=p3.set_contour_mask(mask.shape,pts);cs2,_=cv2.findContours(bmask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE);init=sorted(cs2,key=cv2.contourArea,reverse=True)[0].reshape(-1,2).astype(np.float32)
        gray=cv2.cvtColor(cv2.undistort(raw,K,D,None,K),cv2.COLOR_BGR2GRAY)
        variants={'M0F':pts,'M0R':np.rint(pts),'M0Raster':init,'M0S':resample_closed(pts,BC['resample_step_px']),'M0RS':resample_closed(init,BC['resample_step_px'])}
        basepoly=pts.astype(np.float32).reshape(-1,1,2)
        for name,p in variants.items():
            mt=time.perf_counter();f=fit(p,H,po); rows.append(record(path,pos,rep,name,p,f,split(pos,rep),runtime_ms=(time.perf_counter()-mt)*1000,fallback=False,**boundary_displacement(p,basepoly)))
        # Old M3B retains the original re-rasterized contour; float M3B uses same pre-raster float source.
        for name,p in (('M3B_original',init),('M3B_float',pts)):
            mt=time.perf_counter();res=refine(p,gray,bmask,BC,'M3B');good=res['refined_points'][res['valid']]
            f=fit(good,H,po);rows.append(record(path,pos,rep,name,good,f,split(pos,rep),valid_ratio=float(res['valid'].mean()),fallback=float(res['valid'].mean())<BC['minimum_valid_ratio'],runtime_ms=(time.perf_counter()-mt)*1000,**boundary_displacement(good,basepoly)))
        # Reproduce old M4's indexing error, then compare with point-evaluated prior at resampled P.
        mt=time.perf_counter();oldpred=p3.geometry_prior(init,H,K,D,po);old=refine(init,gray,bmask,BC,'M4',oldpred)
        oldpts=old['refined_points'][old['valid']];fo=fit(oldpts,H,po)
        rows.append(record(path,pos,rep,'M4_original',oldpts,fo,split(pos,rep),valid_ratio=float(old['valid'].mean()),fallback=float(old['valid'].mean())<BC['minimum_valid_ratio'],runtime_ms=(time.perf_counter()-mt)*1000,**boundary_displacement(oldpts,basepoly)))
        prior_fn=lambda q:p3.geometry_prior(q,H,K,D,po)
        mt=time.perf_counter();new=refine_prior(init,gray,bmask,BC,prior_fn,'M4R');newpts=new['refined_points'][new['valid']];fn=fit(newpts,H,po)
        rows.append(record(path,pos,rep,'M4R',newpts,fn,split(pos,rep),valid_ratio=float(new['valid'].mean()),fallback=float(new['valid'].mean())<BC['minimum_valid_ratio'],runtime_ms=(time.perf_counter()-mt)*1000,**boundary_displacement(newpts,basepoly)))
        mt=time.perf_counter();robust=refine_prior(init,gray,bmask,BC,prior_fn,'M5R');rpts=robust['refined_points'][robust['valid']];fr=fit(rpts,H,po)
        rows.append(record(path,pos,rep,'M5R',rpts,fr,split(pos,rep),valid_ratio=float(robust['valid'].mean()),fallback=len(rpts)<max(30,.35*len(robust['initial_points'])),runtime_ms=(time.perf_counter()-mt)*1000,**boundary_displacement(rpts,basepoly)))
        if len(diag)<3:
            prior_audit.append({'filename':path.name,'prior_evaluated_at':'resampled P[i]','point_count':len(new['initial_points']),'tangent_count':len(new['tangent']),'normal_count':len(new['normal']),'prior_count':len(new['prior']),'max_prior_recompute_error_px':float(np.max(np.linalg.norm(new['prior']-prior_fn(new['initial_points']),axis=1))),'old_prior_count':len(oldpred),'old_resampled_count':len(old['initial_points']),'M4R_valid_ratio':float(new['valid'].mean())})
            diag.append((path.name,gray,init,new,old))
        if n%25==0: print(f'processed {n}/125',flush=True)
    writecsv(OUT/'measurements_by_image.csv',rows);writecsv(OUT/'measurements'/'failures.csv',fail);writecsv(OUT/'geometric_prior'/'correspondence_audit.csv',prior_audit)
    summarize(rows)
    make_figures(diag)
    (OUT/'tests'/'execution.json').write_text(json.dumps({'images_processed':len(paths),'measurement_rows':len(rows),'failures':len(fail),'geometry':'D/H2 frozen','reference_used_for_evaluation_only':NOM,'production_changed':False},indent=2),encoding='utf-8')
    print(f'Wrote Phase 3B outputs to {OUT}',flush=True)

def split(pos,rep):return 'development' if pos in opt.SAMPLE_POSITIONS and rep==1 else 'repeat_seen_positions' if pos in opt.SAMPLE_POSITIONS else 'holdout_unseen_positions'
def record(path,pos,rep,method,p,f,sp,**extra):
    ok=f is not None
    return {'filename':path.name,'position_id':f'P{pos:02d}','repeat_id':f'R{rep}','split':sp,'model':'D_H2','method':method,'point_count':int(len(p)),'success':ok,'diameter_mm':float(f[1]) if ok else None,'signed_error_mm':float(f[1]-NOM) if ok else None,'center_x_mm':float(f[0][0]) if ok else None,'center_y_mm':float(f[0][1]) if ok else None,'circle_fit_rmse_mm':float(f[3]) if ok else None,**extra}
def boundary_displacement(points,basepoly):
    p=np.asarray(points,np.float32).reshape(-1,2)
    if not len(p):return {'mean_signed_normal_displacement_px':None,'mean_abs_normal_displacement_px':None,'p95_abs_normal_displacement_px':None}
    # pointPolygonTest's signed distance is positive inside; negate so outward is positive.
    d=np.array([-cv2.pointPolygonTest(basepoly,(float(q[0]),float(q[1])),True) for q in p])
    return {'mean_signed_normal_displacement_px':float(d.mean()),'mean_abs_normal_displacement_px':float(np.mean(np.abs(d))),'p95_abs_normal_displacement_px':float(np.percentile(np.abs(d),95))}
def summarize(rows):
    methods=sorted({r['method'] for r in rows});summ=[];posrows=[];repeat=[]
    for method in methods:
        rr=[r for r in rows if r['method']==method]
        for sp in ('all_125','development','repeat_seen_positions','holdout_unseen_positions'):
            a=rr if sp=='all_125' else [r for r in rr if r['split']==sp];g=[r for r in a if r['success']];e=np.array([r['signed_error_mm'] for r in g],float)
            fall=[r for r in a if r.get('fallback')];summ.append({'model':'D_H2','method':method,'split':sp,'n':len(a),'success':len(g),'failure':len(a)-len(g),'success_rate_percent':100*len(g)/len(a) if a else None,'fallback_count':len(fall),'fallback_rate_percent':100*len(fall)/len(a) if a else None,'bias_mm':float(e.mean()) if len(e) else None,'mae_mm':float(np.mean(abs(e))) if len(e) else None,'rmse_mm':float(np.sqrt(np.mean(e*e))) if len(e) else None,'p95_abs_error_mm':float(np.percentile(abs(e),95)) if len(e) else None,'max_abs_error_mm':float(np.max(abs(e))) if len(e) else None,'mean_valid_ratio':float(np.mean([r['valid_ratio'] for r in a if 'valid_ratio' in r])) if any('valid_ratio' in r for r in a) else None,'mean_runtime_ms':float(np.mean([r['runtime_ms'] for r in a if r.get('runtime_ms') is not None])) if any(r.get('runtime_ms') is not None for r in a) else None})
        for p in range(1,26):
            a=[r for r in rr if r['position_id']==f'P{p:02d}'];g=[r for r in a if r['success']];d=np.array([r['diameter_mm'] for r in g],float)
            posrows.append({'method':method,'position_id':f'P{p:02d}','n':len(a),'success':len(g),'mean_diameter_mm':float(d.mean()) if len(d) else None,'repeatability_sd_mm':float(d.std(ddof=1)) if len(d)>1 else None})
            if len(d)>1:repeat.append({'method':method,'position_id':f'P{p:02d}','n':len(d),'diameter_sd_mm':float(d.std(ddof=1)),'center_x_sd_mm':float(np.std([r['center_x_mm'] for r in g],ddof=1)),'center_y_sd_mm':float(np.std([r['center_y_mm'] for r in g],ddof=1))})
    writecsv(OUT/'method_comparison.csv',summ);writecsv(OUT/'measurements_by_position.csv',posrows);writecsv(OUT/'repeatability.csv',repeat)
    # Paired error contrasts on exact same image observations.
    base={r['filename']:r for r in rows if r['method']=='M0F' and r['success']};paired=[]
    for method in methods:
        vals=[]
        for r in rows:
            if r['method']==method and r['success'] and r['filename'] in base:vals.append((r,base[r['filename']]))
        if vals:
            paired.append({'method':method,'paired_n':len(vals),'mean_diameter_delta_vs_M0F_mm':float(np.mean([a['diameter_mm']-b['diameter_mm'] for a,b in vals])),'mean_signed_error_delta_vs_M0F_mm':float(np.mean([a['signed_error_mm']-b['signed_error_mm'] for a,b in vals]))})
    writecsv(OUT/'ablation_comparison.csv',paired)
    writecsv(OUT/'contour_ablation'/'contour_ablation.csv',paired)
    # Position-cluster paired bootstrap; resample positions, never individual repeats.
    rng=np.random.default_rng(20261214);boot=[]
    for method in methods:
        aa={r['filename']:r for r in rows if r['method']==method and r['success']};bb={r['filename']:r for r in rows if r['method']=='M0F' and r['success']}
        shared=sorted(set(aa)&set(bb));clusters=sorted({aa[k]['position_id'] for k in shared})
        if not shared or method=='M0F':continue
        diffs={metric:[] for metric in ('mae','rmse','bias')}
        for _ in range(2000):
            chosen=rng.choice(clusters,len(clusters),replace=True);sample=[]
            for pos in chosen:sample.extend(k for k in shared if aa[k]['position_id']==pos)
            e1=np.array([aa[k]['signed_error_mm'] for k in sample]);e0=np.array([bb[k]['signed_error_mm'] for k in sample])
            diffs['mae'].append(np.mean(abs(e1))-np.mean(abs(e0)));diffs['rmse'].append(np.sqrt(np.mean(e1*e1))-np.sqrt(np.mean(e0*e0)));diffs['bias'].append(np.mean(e1)-np.mean(e0))
        for metric,vals in diffs.items():boot.append({'method':method,'contrast':f'{metric}_delta_vs_M0F','paired_n':len(shared),'clusters':len(clusters),'estimate':float(np.mean(vals)),'ci95_low':float(np.percentile(vals,2.5)),'ci95_high':float(np.percentile(vals,97.5)),'bootstrap_replicates':2000,'seed':20261214})
    writecsv(OUT/'paired_bootstrap.csv',boot)
    # Spatial trend against frozen Phase 2B H0 machine coordinates; descriptive only.
    p2=readcsv(P2/'measurements_by_image.csv');coords={r['filename']:r for r in p2 if r['experiment']=='geometry_isolation' and r['model']=='P1_H0_baseline_saved'};spatial=[]
    for method in methods:
        rr=[r for r in rows if r['method']==method and r['success'] and r['filename'] in coords]
        for axis,key in (('x','center_x_mm'),('y','center_y_mm'),('radial','radial_distance_mm')):
            xx=np.array([float(coords[r['filename']][key]) for r in rr]);yy=np.array([float(r['signed_error_mm']) for r in rr])
            if len(xx)<3:continue
            b,*_=np.linalg.lstsq(np.c_[np.ones(len(xx)),xx],yy,rcond=None);pred=b[0]+b[1]*xx;sst=np.sum((yy-yy.mean())**2)
            spatial.append({'method':method,'factor':axis,'n':len(xx),'pearson_r':float(np.corrcoef(xx,yy)[0,1]) if xx.std() and yy.std() else None,'slope_mm_per_mm':float(b[1]),'r_squared':float(1-np.sum((yy-pred)**2)/sst) if sst else None})
    writecsv(OUT/'spatial_regression.csv',spatial)
    writecsv(OUT/'failure_cases.csv', [r for r in rows if not r['success']])
def make_figures(diag):
    import matplotlib.pyplot as plt
    for name,gray,init,new,old in diag:
        fig,ax=plt.subplots(figsize=(8,6));ax.imshow(gray,cmap='gray');ax.plot(init[:,0],init[:,1],color='cyan',lw=.7,label='initial contour')
        p=new['initial_points'];valid=new['valid'];ax.scatter(p[valid,0],p[valid,1],s=2,c='lime',label='M4R accepted');ax.scatter(p[~valid,0],p[~valid,1],s=2,c='red',label='rejected')
        ax.set_title(f'{name}: float contour and M4R candidate decisions');ax.legend();ax.set_axis_off();fig.tight_layout();fig.savefig(OUT/'figures'/f'{Path(name).stem}_M4R.png',dpi=140);plt.close(fig)
    rows=readcsv(OUT/'method_comparison.csv');allrows=[r for r in rows if r['split']=='all_125']
    fig,ax=plt.subplots(figsize=(10,5));x=np.arange(len(allrows));w=.25
    for j,k in enumerate(('mae_mm','rmse_mm','bias_mm')):ax.bar(x+(j-1)*w,[float(r[k]) for r in allrows],w,label=k)
    ax.set_xticks(x,[r['method'] for r in allrows],rotation=45,ha='right');ax.set_ylabel('mm');ax.legend();fig.tight_layout();fig.savefig(OUT/'figures'/'method_metrics.png',dpi=160);plt.close(fig)
    posrows=readcsv(OUT/'measurements_by_position.csv')
    for method in ('M0F','M4R','M5R'):
        vals=np.full((5,5),np.nan)
        for r in posrows:
            if r['method']!=method or r['mean_diameter_mm'] in ('',None):continue
            i=int(r['position_id'][1:])-1;vals[i//5,i%5]=float(r['mean_diameter_mm'])-NOM
        fig,ax=plt.subplots(figsize=(5,4));im=ax.imshow(vals,cmap='coolwarm',vmin=-.5,vmax=.5)
        for i in range(5):
            for j in range(5):
                if np.isfinite(vals[i,j]):ax.text(j,i,f'{vals[i,j]:+.2f}',ha='center',va='center',fontsize=8)
        ax.set_title(f'{method}: mean diameter error by capture position');ax.set_xlabel('grid column (position ordering)');ax.set_ylabel('grid row (position ordering)');fig.colorbar(im,ax=ax,label='mean signed error (mm)');fig.tight_layout();fig.savefig(OUT/'figures'/f'{method}_spatial_error_heatmap.png',dpi=150);plt.close(fig)
    rep=readcsv(OUT/'repeatability.csv');fig,ax=plt.subplots(figsize=(8,4))
    for method in ('M0F','M3B_original','M4R','M5R'):
        q=[float(r['diameter_sd_mm']) for r in rep if r['method']==method and r['diameter_sd_mm'] not in ('',None)]
        if q:ax.plot(np.arange(1,len(q)+1),q,marker='.',label=method)
    ax.set_xlabel('position index');ax.set_ylabel('repeat diameter SD (mm)');ax.legend();fig.tight_layout();fig.savefig(OUT/'figures'/'repeatability_comparison.png',dpi=150);plt.close(fig)

if __name__=='__main__':main()
