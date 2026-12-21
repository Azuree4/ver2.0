#!/usr/bin/env python3
"""Supersampled synthetic edge validation; separate from real-workpiece results."""
from __future__ import annotations
import csv,json,math
from pathlib import Path
import cv2,numpy as np
from vision.boundary.refine import refine,resample_closed

ROOT=Path(__file__).resolve().parent;OUT=ROOT/'ket_qua'/'03_boundary_refinement'/'synthetic_validation';OUT.mkdir(parents=True,exist_ok=True)
CFG=json.loads((ROOT/'configs'/'phase3_boundary.json').read_text(encoding='utf-8'))['boundary'];S=8;SIZE=192;SEED=20261214
def polygon_specs(phase):
    cx=SIZE/2+phase;cy=SIZE/2+phase
    return {
      'straight':np.array([[18,18],[72.25+phase,18],[72.25+phase,174],[18,174]],float),
      'rotated_rectangle':np.array([[cx-45,cy-24],[cx+45,cy-24],[cx+45,cy+24],[cx-45,cy+24]],float),
      'concave':np.array([[cx-55,cy-38],[cx+55,cy-38],[cx+55,cy-5],[cx+8,cy-5],[cx+8,cy+48],[cx-55,cy+48]],float),
    }
def render(shape,phase,contrast,blur,noise,seed,appearance='single_step'):
    rng=np.random.default_rng(seed);hi=np.zeros((SIZE*S,SIZE*S),np.uint8);cx=(SIZE/2+phase)*S;cy=(SIZE/2+phase)*S
    if shape=='straight':cv2.rectangle(hi,(0,0),(int((72.25+phase)*S),SIZE*S-1),255,-1)
    elif shape in ('circle','annulus','internal_hole'):
        ro=44.2*S;cv2.circle(hi,(round(cx),round(cy)),round(ro),255,-1,cv2.LINE_AA)
        if shape=='annulus':cv2.circle(hi,(round(cx),round(cy)),round(22.35*S),0,-1,cv2.LINE_AA)
        if shape=='internal_hole':cv2.circle(hi,(round(cx+10*S),round(cy-5*S)),round(12.4*S),0,-1,cv2.LINE_AA)
    else:
        pts=polygon_specs(phase)[shape];q=np.rint(pts*S).astype(np.int32);cv2.fillPoly(hi,[q],255,lineType=cv2.LINE_AA)
    occupancy=cv2.resize(hi,(SIZE,SIZE),interpolation=cv2.INTER_AREA).astype(np.float32)/255
    img=80+contrast*occupancy
    if appearance!='single_step':
        fg=occupancy>=.5;di=cv2.distanceTransform(fg.astype(np.uint8),cv2.DIST_L2,5);do=cv2.distanceTransform((~fg).astype(np.uint8),cv2.DIST_L2,5);sd=di-do;img=np.full_like(occupancy,80+contrast,dtype=np.float32);img[sd<0]=80
        if appearance in ('sidewall','sidewall_shadow'):
            band=(sd<0)&(sd>=-1.25);img[band]=80+.55*contrast
        if appearance in ('shadow','sidewall_shadow'):
            band=(sd<(-1.25 if appearance=='sidewall_shadow' else 0))&(sd>=-4.0);img[band]=max(0,80-.50*contrast)
    # Optional sidewall band plus broad cast-shadow profile; no class is assumed by the detector.
    if noise>0:img+=rng.normal(0,noise,img.shape)
    img=np.clip(img,0,255).astype(np.float32);img=cv2.GaussianBlur(img,(0,0),blur)
    mask=np.where(occupancy>=.5,255,0).astype(np.uint8)
    return img,mask,occupancy
def boundary_error(shape,p,phase):
    x=p[:,0];y=p[:,1];cx=SIZE/2+phase;cy=SIZE/2+phase
    if shape=='straight':return x-(72.25+phase)
    if shape in ('circle','annulus','internal_hole'):
        r=np.hypot(x-cx,y-cy)-44.2
        if shape=='annulus':
            ri=np.abs(np.hypot(x-cx,y-cy)-22.35);return np.where(np.abs(r)<ri,r,np.sign(22.35-np.hypot(x-cx,y-cy))*ri)
        if shape=='internal_hole':
            ri=np.abs(np.hypot(x-(cx+10),y-(cy-5))-12.4);outer=np.abs(r);return np.where(outer<ri,r,np.sign(np.hypot(x-(cx+10),y-(cy-5))-12.4)*ri)
        return r
    poly=polygon_specs(phase)[shape];dmin=np.full(len(p),np.inf);signed=np.zeros(len(p))
    for a,b in zip(poly,np.roll(poly,-1,axis=0)):
        v=b-a;u=np.clip(((p-a)@v)/(v@v),0,1);q=a+u[:,None]*v;d=np.linalg.norm(p-q,axis=1);take=d<dmin;dmin[take]=d[take];signed[take]=np.sign(v[0]*(p[take,1]-q[take,1])-v[1]*(p[take,0]-q[take,0]))*d[take]
    return signed
def main():
    rows=[];representative=None;shapes=('straight','circle','annulus','rotated_rectangle','concave','internal_hole');methods=('M0','M2','M3A','M3B','M4','M5')
    for si,shape in enumerate(shapes):
      for phase in (0.,.25,.5,.75):
       for blur in (.45,.9):
        for contrast in (50.,120.):
         for noise in (0.,3.):
          seed=SEED+si*100000+int(phase*1000)+int(blur*100)+int(contrast)+int(noise);img,mask,occ=render(shape,phase,contrast,blur,noise,seed)
          contours,hierarchy=cv2.findContours(mask,cv2.RETR_TREE,cv2.CHAIN_APPROX_NONE)
          if hierarchy is None:continue
          for ci,c in enumerate(contours):
           if len(c)<10:continue
           is_hole=bool(hierarchy[0][ci][3]>=0);m=(mask>0).astype(np.uint8)*255
           # M4 gets a calibrated synthetic prior of zero; any physical offset remains below 0.1 px here.
           base=resample_closed(c.reshape(-1,2),CFG['resample_step_px']);zero=np.zeros_like(base)
           for method in methods:
            if method=='M0':p=base;valid=np.ones(len(p),bool);q=np.ones(len(p))
            else:
             z=refine(c,img,m,CFG,method,zero if method=='M4' else None);p=z['refined_points'];valid=z['valid'];q=z['confidence']
            e=boundary_error(shape,p,phase);valid=valid&np.isfinite(e)
            if shape=='straight':valid &= (np.abs(p[:,0]-(72.25+phase))<2.5)&(p[:,1]>26)&(p[:,1]<166)
            ev=e[valid]
            rows.append({'shape':shape,'contour_role':'hole' if is_hole else 'outer_or_boundary','appearance':'single_step','subpixel_phase_px':phase,'blur_sigma_px':blur,'contrast':contrast,'noise_sigma':noise,'method':method,'n_points':len(p),'valid_points':int(valid.sum()),'valid_ratio':float(valid.sum()/max(1,len(p))),'normal_error_bias_px':float(ev.mean()) if len(ev) else None,'normal_error_mae_px':float(np.mean(np.abs(ev))) if len(ev) else None,'normal_error_rmse_px':float(np.sqrt(np.mean(ev*ev))) if len(ev) else None,'normal_error_p95_px':float(np.percentile(np.abs(ev),95)) if len(ev) else None,'ambiguous_ratio':float(z['ambiguous'].mean()) if method!='M0' else 0.,'mean_confidence':float(q[valid].mean()) if valid.any() else None,'seed':seed,'supersampling_factor':S})
    # Controlled multi-transition profiles represent sidewall and shadow hypotheses.
    for si,shape in enumerate(('circle','annulus','rotated_rectangle','concave')):
      for ai,appearance in enumerate(('sidewall','shadow','sidewall_shadow')):
        phase=.5;blur=.8;contrast=120.;noise=0.;seed=SEED+900000+si*100+ai;img,mask,occ=render(shape,phase,contrast,blur,noise,seed,appearance)
        contours,hierarchy=cv2.findContours(mask,cv2.RETR_TREE,cv2.CHAIN_APPROX_NONE)
        if hierarchy is None:continue
        for ci,c in enumerate(contours):
          if len(c)<10:continue
          base=resample_closed(c.reshape(-1,2),CFG['resample_step_px']);zero=np.zeros_like(base)
          for method in methods:
            if method=='M0':p=base;valid=np.ones(len(p),bool);q=np.ones(len(p));amb=np.zeros(len(p),bool)
            else:z=refine(c,img,mask,CFG,method,zero if method=='M4' else None);p=z['refined_points'];valid=z['valid'];q=z['confidence'];amb=z['ambiguous']
            e=boundary_error(shape,p,phase);valid &= np.isfinite(e);ev=e[valid]
            rows.append({'shape':shape,'contour_role':'hole' if hierarchy[0][ci][3]>=0 else 'outer_or_boundary','appearance':appearance,'subpixel_phase_px':phase,'blur_sigma_px':blur,'contrast':contrast,'noise_sigma':noise,'method':method,'n_points':len(p),'valid_points':int(valid.sum()),'valid_ratio':float(valid.sum()/max(1,len(p))),'normal_error_bias_px':float(ev.mean()) if len(ev) else None,'normal_error_mae_px':float(np.mean(np.abs(ev))) if len(ev) else None,'normal_error_rmse_px':float(np.sqrt(np.mean(ev*ev))) if len(ev) else None,'normal_error_p95_px':float(np.percentile(np.abs(ev),95)) if len(ev) else None,'ambiguous_ratio':float(amb.mean()),'mean_confidence':float(q[valid].mean()) if valid.any() else None,'seed':seed,'supersampling_factor':S})
            if shape=='circle' and phase==.5 and blur==.45 and contrast==120 and noise==0 and method in ('M0','M3A','M3B') and representative is None:representative=(img,mask,base,p,method)
    out=OUT/'synthetic_edge_results.csv';
    with out.open('w',newline='',encoding='utf-8-sig') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    # Aggregate by shape and method across controlled edge conditions.
    agg=[]
    for sh in shapes:
      for method in methods:
       r=[q for q in rows if q['shape']==sh and q['method']==method and q['appearance']=='single_step' and q['normal_error_mae_px'] is not None];agg.append({'shape':sh,'method':method,'condition_count':len(r),'mean_MAE_px':float(np.mean([q['normal_error_mae_px'] for q in r])) if r else None,'mean_RMSE_px':float(np.mean([q['normal_error_rmse_px'] for q in r])) if r else None,'mean_abs_bias_px':float(np.mean([abs(q['normal_error_bias_px']) for q in r])) if r else None,'mean_valid_ratio':float(np.mean([q['valid_ratio'] for q in r])) if r else None})
    with (OUT/'synthetic_summary.csv').open('w',newline='',encoding='utf-8-sig') as f:w=csv.DictWriter(f,fieldnames=list(agg[0]));w.writeheader();w.writerows(agg)
    (OUT/'synthetic_config.json').write_text(json.dumps({'supersampling':S,'seed':SEED,'shapes':shapes,'phases_px':[0,.25,.5,.75],'blur_sigma_px':[.45,.9],'contrast':[50,120],'noise_sigma':[0,3],'ground_truth_diameter_not_used':True,'scope':'synthetic algorithm validation only; not real camera metrology'},indent=2),encoding='utf-8')
    import matplotlib.pyplot as plt
    for sh in shapes:
      r=[q for q in agg if q['shape']==sh];fig,ax=plt.subplots(figsize=(8,4));ax.bar([q['method'] for q in r],[q['mean_MAE_px'] or 0 for q in r],color='#3574b5');ax.set_ylabel('Mean absolute normal error (px)');ax.set_title(f'Synthetic edge localization — {sh}');fig.tight_layout();fig.savefig(OUT/f'{sh}_synthetic_edge_mae.png',dpi=160);plt.close(fig)
    print(json.dumps({'cases':len(rows),'shape_families':len(shapes),'methods':len(methods),'out':str(OUT)},indent=2))
if __name__=='__main__':main()
