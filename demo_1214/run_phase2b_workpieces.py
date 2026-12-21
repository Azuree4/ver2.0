#!/usr/bin/env python3
"""Re-evaluate the 125 workpiece captures with fixed baseline vision parameters."""
from __future__ import annotations
import csv,json,math,time,re
from pathlib import Path
import cv2,numpy as np
import optimize_threshold as opt
from audit_homography import pose_from_h

ROOT=Path(__file__).resolve().parent; OUT=ROOT/'ket_qua'/'02b_workpiece_evaluation'; RAW=ROOT/'phoi_tron'/'raw'; VOUT=ROOT/'ket_qua'/'02b_geometry_validation'; COUT=ROOT/'ket_qua'/'01b_calibration_target_correction'; BASE=ROOT/'ket_qua'/'01_baseline'; NOM=41.9125; THICK=2.
DEV={1,3,5,6,8,10,11,13,15,16,18,20,21,23,25}
def wcsv(path,rows):
 fields=list(dict.fromkeys(k for r in rows for k in r));
 with path.open('w',newline='',encoding='utf-8-sig') as f:w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
def readj(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def tr(p,H):return cv2.perspectiveTransform(np.asarray(p,np.float32).reshape(-1,1,2),H).reshape(-1,2)
def split(pos,rep):return 'development' if pos in DEV and rep==1 else ('repeat_seen_positions' if pos in DEV else 'holdout_unseen_positions')
def circle(points):
 m=opt.ransac_circle(np.asarray(points,np.float32),tolerance=.75)
 if m is None:return None
 c,r,inn=m;res=np.linalg.norm(points-c,axis=1)-r
 return c,2*r,float(np.mean(inn)),float(np.sqrt(np.mean(res*res)))
def finish_pose(C,axis):
 ztop=math.copysign(THICK,float(C[2]));foot=C[:2]+((ztop-C[2])/axis[2])*axis[:2];return {'C':C,'axis':axis,'height':abs(C[2]),'optical_axis_top_intersection_xy':foot}
def pose_from_h2_json(d):
 p=d['H2_pose'];R=cv2.Rodrigues(np.asarray(p['rvec'],float))[0];t=np.asarray(p['tvec_mm'],float);C=-R.T@t;axis=R.T[:,2];return finish_pose(C,axis)
def plane_height_projection(base,pose,z_mm):
 C=pose['C'];f=(abs(C[2])-z_mm)/abs(C[2]);return C[:2]+(base-C[:2])*f
def corrected_plane(base,pose):return plane_height_projection(base,pose,THICK)
def gate(contour,contours,fit):
 if contour is None or fit is None:return False
 area=cv2.contourArea(contour);per=cv2.arcLength(contour,True);circularity=4*math.pi*area/(per*per) if per else 0
 significant=sum(cv2.contourArea(c)>=.12*cv2.contourArea(contours[0]) for c in contours) if contours else 0
 return significant==1 and circularity>.85 and fit[2]>=.50, circularity,significant
def metrics(rows):
 good=[r for r in rows if r['success'] and r['diameter_mm'] is not None];e=np.array([r['signed_error_mm'] for r in good],float);a=np.abs(e)
 return {'n':len(rows),'success':len(good),'failures':len(rows)-len(good),'success_rate_percent':100*len(good)/len(rows) if rows else None,'bias_mm':float(e.mean()) if len(e) else None,'mae_mm':float(a.mean()) if len(e) else None,'rmse_mm':float(np.sqrt(np.mean(e*e))) if len(e) else None,'std_error_ddof1_mm':float(e.std(ddof=1)) if len(e)>1 else None,'median_abs_error_mm':float(np.median(a)) if len(e) else None,'p95_abs_error_mm':float(np.percentile(a,95)) if len(e) else None,'max_abs_error_mm':float(a.max()) if len(e) else None}
def regression(x,y):
 x=np.asarray(x,float);y=np.asarray(y,float);b,*_=np.linalg.lstsq(np.column_stack([np.ones(len(x)),x]),y,rcond=None);pred=b[0]+b[1]*x;sst=np.sum((y-y.mean())**2);return {'pearson_r':float(np.corrcoef(x,y)[0,1]) if np.std(x)>0 and np.std(y)>0 else None,'slope':float(b[1]),'intercept':float(b[0]),'r_squared':float(1-np.sum((y-pred)**2)/sst) if sst else None}
def chart(path,title,x,y,xlabel,ylabel):
 W,H=1000,650;im=np.full((H,W,3),255,np.uint8);l,r,t,b=85,35,75,75;cv2.putText(im,title,(30,35),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,0,0),2);x=np.asarray(x,float);y=np.asarray(y,float);valid=np.isfinite(x)&np.isfinite(y);x=x[valid];y=y[valid]
 if len(x)>1:
  xmin,xmax=x.min(),x.max();ymin,ymax=y.min(),y.max();dx=max(xmax-xmin,1e-9);dy=max(ymax-ymin,1e-9);ymin-=.1*dy;ymax+=.1*dy;cv2.rectangle(im,(l,t),(W-r,H-b),(0,0,0),1)
  for xx,yy in zip(x,y):cv2.circle(im,(int(l+(xx-xmin)/dx*(W-l-r)),int(H-b-(yy-ymin)/(ymax-ymin)*(H-t-b))),4,(180,80,20),-1,cv2.LINE_AA)
  z=np.polyfit(x,y,1);pts=[(l,int(H-b-(z[0]*xx+z[1]-ymin)/(ymax-ymin)*(H-t-b))) for xx in [xmin,xmax]];pts[0]=(l,pts[0][1]);pts[1]=(W-r,pts[1][1]);cv2.line(im,pts[0],pts[1],(20,20,220),2,cv2.LINE_AA);cv2.putText(im,xlabel,(W//2,H-25),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,0,0),1);cv2.putText(im,ylabel,(8,t+10),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,0,0),1)
 cv2.imwrite(str(path),im)
def main():
 (OUT/'figures').mkdir(parents=True,exist_ok=True)
 conf=readj(ROOT/'best_vision_config.json');K0=np.array(readj(ROOT/'camera_calibration_KD_reference.json')['camera_matrix'],float);D0=np.array(readj(ROOT/'camera_calibration_KD_reference.json')['distortion_coefficients'],float);z=np.load(COUT/'calibration_measured.npz');K1=z['camera_matrix'];D1=z['distortion_coefficients']
 # Candidate geometry models use the same calibrated intrinsics/board points as Phase 2B.
 models={}
 for n,K,D in [('A',K0,D0),('B',K0,D0),('C',K1,D1),('D',K1,D1)]:
  for ht in ('H1','H2'):
   hdata=readj(VOUT/'homographies'/f'{n}_{ht}.json');H=np.asarray(hdata['H_undistorted_pixel_to_local_board_mm'],float);pose_d=readj(VOUT/'camera_poses'/f'{n}.json');p=pose_from_h(H,K) if ht=='H1' else pose_from_h2_json(pose_d);pose=finish_pose(p['C'],p['axis']);models[f'{n}_{ht}']={'K':K,'D':D,'H':H,'pose':pose,'name':f'{n}_{ht}'}
 h0data=readj(ROOT/'homography_machine.json');H0=np.asarray(h0data['homography_undistorted_pixel_to_machine_mm'],float);p=pose_from_h(H0,K0);models['H0_baseline']={'K':K0,'D':D0,'H':H0,'pose':finish_pose(p['C'],p['axis']),'name':'H0_baseline'}
 h0r=np.asarray(readj(VOUT/'H0_recomputed_fit_residuals.json')['H0_recomputed_from_K1_D1'],float);p=pose_from_h(h0r,K1);models['H0_recomputed_K1']={'K':K1,'D':D1,'H':h0r,'pose':finish_pose(p['C'],p['axis']),'name':'H0_recomputed_K1'}
 bgraw=cv2.imread(str(RAW/'nen.jpg'));obs=[];paths=sorted([p for p in RAW.iterdir() if p.name.lower().startswith('cir_p') and '_r' in p.name.lower() and p.suffix.lower() in ('.jpg','.jpeg','.png')])
 # Baseline geometry isolation observations: mask and contour are computed once with K0,D0; then mapped back to raw pixels.
 basebg=cv2.undistort(bgraw,K0,D0,None,K0);baseroi=opt.board_roi(basebg);baselab=cv2.cvtColor(basebg,cv2.COLOR_BGR2LAB);basehsv=cv2.cvtColor(basebg,cv2.COLOR_BGR2HSV)
 for path in paths:
  mat=__import__('re').match(r'CIR_P(\d+)_R(\d+)',path.stem,re.I);pos,rep=int(mat.group(1)),int(mat.group(2)); sample=opt.prep_sample(path,pos,basebg,K0,D0,K0,baseroi);sample['bg_lab']=baselab;sample['bg_hsv']=basehsv;mask=opt.candidate_mask(conf['parameters'],sample);contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE);contours=sorted(contours,key=cv2.contourArea,reverse=True);cont=contours[0] if contours else None
  if cont is None: rawpts=np.empty((0,2),np.float32)
  else:
   und0=cont.reshape(-1,2).astype(np.float32);norm=cv2.undistortPoints(und0.reshape(-1,1,2),K0,None,P=None).reshape(-1,2);ray=np.column_stack([norm,np.ones(len(norm))]).reshape(-1,1,3);rawpts=cv2.projectPoints(ray,np.zeros(3),np.zeros(3),K0,D0)[0].reshape(-1,2).astype(np.float32)
  obs.append({'path':path,'position':pos,'repeat':rep,'base_contours':contours,'base_contour':cont,'baseline_mask':mask,'raw_contour_points':rawpts})
 # End-to-end data: recompute undistortion/masks for K0 and K1, while retaining all vision parameters.
 e2e={}
 for cname,K,D in [('K0',K0,D0),('K1',K1,D1)]:
  bg=cv2.undistort(bgraw,K,D,None,K);roi=opt.board_roi(bg);lab=cv2.cvtColor(bg,cv2.COLOR_BGR2LAB);hsv=cv2.cvtColor(bg,cv2.COLOR_BGR2HSV);items=[]
  for o in obs:
   s=opt.prep_sample(o['path'],o['position'],bg,K,D,K,roi);s['bg_lab']=lab;s['bg_hsv']=hsv;mask=opt.candidate_mask(conf['parameters'],s);cs,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE);cs=sorted(cs,key=cv2.contourArea,reverse=True);items.append({'contours':cs,'contour':cs[0] if cs else None,'mask':mask,'sample':s})
  e2e[cname]=items
 allrows=[]
 # Geometry isolation: one raw contour observation set is reused for all geometry candidates.
 for exp in ('geometry_isolation','end_to_end'):
  for index,o in enumerate(obs):
   for name,m in models.items():
    if exp=='geometry_isolation':contours=o['base_contours'];cont=o['base_contour'];rawpts=o['raw_contour_points'];K,D,H,pose=m['K'],m['D'],m['H'],m['pose']
    else:
     cname='K0' if np.allclose(m['K'],K0) else 'K1'; dat=e2e[cname][index];contours=dat['contours'];cont=dat['contour'];K,D,H,pose=m['K'],m['D'],m['H'],m['pose'];rawpts=cont.reshape(-1,2).astype(np.float32) if cont is not None else np.empty((0,2),np.float32)
    rec={'experiment':exp,'model':name,'filename':o['path'].name,'position_id':f'P{o["position"]:02d}','repeat_id':f'R{o["repeat"]}','split':split(o['position'],o['repeat']),'detected':cont is not None,'success':False,'failure_reason':'','diameter_mm':None,'signed_error_mm':None,'center_x_mm':None,'center_y_mm':None,'radial_distance_mm':None,'ransac_inlier_ratio':None,'fitting_rmse_mm':None,'circularity':0.,'significant_contours':len(contours)}
    if cont is None:rec['failure_reason']='no_contour';allrows.append(rec);continue
    if exp=='geometry_isolation':
     und=cv2.undistortPoints(rawpts.reshape(-1,1,2),K,D,P=K).reshape(-1,2).astype(np.float32);base=tr(und,H)
    else:base=tr(rawpts,H)
    top=corrected_plane(base,pose);fit=circle(top)
    gateinfo=gate(cont,contours,fit)
    if fit is None:rec['failure_reason']='circle_fit_failed'
    else:
     center,dia,frac,rmse=fit;success,circ,ncont=gateinfo;rec.update(success=bool(success),failure_reason='' if success else 'baseline_quality_gate_failed',diameter_mm=float(dia),signed_error_mm=float(dia-NOM),center_x_mm=float(center[0]),center_y_mm=float(center[1]),radial_distance_mm=float(np.linalg.norm(center-m['pose']['optical_axis_top_intersection_xy'])),ransac_inlier_ratio=frac,fitting_rmse_mm=rmse,circularity=float(circ),significant_contours=int(ncont))
    allrows.append(rec)
 # Baseline-H0 report observations retained as explicit reference rows from immutable Phase 1 CSV.
 with (BASE/'measurements_125.csv').open(encoding='utf-8-sig',newline='') as f:base_rows=list(csv.DictReader(f))
 for exp in ('geometry_isolation','end_to_end'):
  for b in base_rows:
   d=float(b['diameter_mm']) if b['diameter_mm'] not in ('',None) else None;pos=int(b['position_id'][1:]);rep=int(b['repeat_id'][1:]);cx=float(b['center_x_mm']) if b['center_x_mm'] not in ('',None) else None;cy=float(b['center_y_mm']) if b['center_y_mm'] not in ('',None) else None;axisfoot=models['H0_baseline']['pose']['optical_axis_top_intersection_xy'];rd=float(np.hypot(cx-axisfoot[0],cy-axisfoot[1])) if cx is not None else None;allrows.append({'experiment':exp,'model':'P1_H0_baseline_saved','filename':b['filename'],'position_id':b['position_id'],'repeat_id':b['repeat_id'],'split':b['split'],'detected':b['detected']=='True','success':b['success']=='True','failure_reason':b['failure_reason'],'diameter_mm':d,'signed_error_mm':float(b['signed_error_mm']) if b['signed_error_mm'] not in ('',None) else None,'center_x_mm':cx,'center_y_mm':cy,'radial_distance_mm':rd,'ransac_inlier_ratio':float(b['ransac_inlier_ratio']) if b['ransac_inlier_ratio'] not in ('',None) else None,'fitting_rmse_mm':float(b['fitting_rmse_mm']) if b['fitting_rmse_mm'] not in ('',None) else None,'circularity':float(b['circularity']) if b['circularity'] not in ('',None) else None,'significant_contours':b['significant_contours'],'reference':'immutable Phase1 measurements; H0 K0'} )
 wcsv(OUT/'measurements_by_image.csv',allrows)
 # Group statistics, repeatability, position bias and spatial regressions.
 summary=[];repeat=[];reg=[]
 modelkeys=sorted(set(r['model'] for r in allrows))
 for exp in ('geometry_isolation','end_to_end'):
  for name in modelkeys:
   rows=[r for r in allrows if r['experiment']==exp and r['model']==name]
   for splitname in ('all_125','development','repeat_seen_positions','holdout_unseen_positions'):
     mrows=rows if splitname=='all_125' else [r for r in rows if r['split']==splitname];m=metrics(mrows);summary.append({'experiment':exp,'model':name,'split':splitname,**m})
   posrows=[]
   for p in range(1,26):
    group=[r for r in rows if r['position_id']==f'P{p:02d}'];good=[r for r in group if r['success'] and r['diameter_mm'] is not None];err=np.array([r['signed_error_mm'] for r in good]);xs=np.array([r['center_x_mm'] for r in good]);ys=np.array([r['center_y_mm'] for r in good]);posrows.append({'experiment':exp,'model':name,'position_id':f'P{p:02d}','row_from_bottom':(p-1)//5+1,'column_from_left':(p-1)%5+1,'n':len(group),'success':len(good),'diameter_mean_mm':float(np.mean([r['diameter_mm'] for r in good])) if good else None,'diameter_std_ddof1_mm':float(np.std([r['diameter_mm'] for r in good],ddof=1)) if len(good)>1 else None,'bias_mm':float(err.mean()) if len(err) else None,'mae_mm':float(np.abs(err).mean()) if len(err) else None,'center_x_mean_mm':float(xs.mean()) if len(xs) else None,'center_x_std_ddof1_mm':float(xs.std(ddof=1)) if len(xs)>1 else None,'center_y_mean_mm':float(ys.mean()) if len(ys) else None,'center_y_std_ddof1_mm':float(ys.std(ddof=1)) if len(ys)>1 else None})
   good=[r for r in rows if r['success'] and r['diameter_mm'] is not None]
   within=[]
   for p in range(1,26):
    q=[r for r in good if r['position_id']==f'P{p:02d}'];dd=np.array([r['diameter_mm'] for r in q]);xx=np.array([r['center_x_mm'] for r in q]);yy=np.array([r['center_y_mm'] for r in q]);
    if len(dd)>1:within.append((len(dd)-1)*np.var(dd,ddof=1))
    repeat.append({'experiment':exp,'model':name,'position_id':f'P{p:02d}','repeat_count':len(dd),'diameter_within_std_mm':float(dd.std(ddof=1)) if len(dd)>1 else None,'center_x_within_std_mm':float(xx.std(ddof=1)) if len(xx)>1 else None,'center_y_within_std_mm':float(yy.std(ddof=1)) if len(yy)>1 else None})
   numerator=sum((len([r for r in good if r['position_id']==f'P{p:02d}'])-1)*np.var([r['diameter_mm'] for r in good if r['position_id']==f'P{p:02d}'],ddof=1) for p in range(1,26) if len([r for r in good if r['position_id']==f'P{p:02d}'])>1);denom=sum(len([r for r in good if r['position_id']==f'P{p:02d}'])-1 for p in range(1,26) if len([r for r in good if r['position_id']==f'P{p:02d}'])>1);pooled=float(np.sqrt(numerator/denom)) if denom else None
   # Error trends use image estimates but position_id matched comparisons are retained.
   for factor in ('center_x_mm','center_y_mm','radial_distance_mm'):
    xx=[r[factor] for r in good if r[factor] is not None];ee=[r['signed_error_mm'] for r in good if r[factor] is not None];fit=regression(xx,ee) if len(xx)>2 else {};reg.append({'experiment':exp,'model':name,'factor':factor,'n':len(xx),**fit})
   # Between-position distribution is described by position mean error; pooled within SD stored per model.
   goodpos=[r for r in posrows if r['bias_mm'] is not None];xx=[r['center_x_mean_mm'] for r in goodpos];yy=[r['center_y_mean_mm'] for r in goodpos];ee=[r['bias_mm'] for r in goodpos]
   for factor,v in [('position_mean_x_mm',xx),('position_mean_y_mm',yy)]:reg.append({'experiment':exp,'model':name,'factor':factor,'n':len(v),**(regression(v,ee) if len(v)>2 else {})})
   for sr in summary:
    if sr['experiment']==exp and sr['model']==name and sr['split']=='all_125':sr['pooled_within_position_std_mm']=pooled;sr['between_position_sd_of_mean_bias_mm']=float(np.std(ee,ddof=1)) if len(ee)>1 else None
   # Retain per-position summary in separate collection.
   if 'pos_all' not in locals():pos_all=[]
   pos_all.extend(posrows)
 wcsv(OUT/'measurements_by_position.csv',pos_all);wcsv(OUT/'repeatability.csv',repeat);wcsv(OUT/'spatial_regression.csv',reg);wcsv(OUT/'model_comparison.csv',summary)
 # Paired comparison relative to H0 saved baseline, by same input images where both succeeded.
 paired=[]
 for exp in ('geometry_isolation','end_to_end'):
  ref={r['filename']:r for r in allrows if r['experiment']==exp and r['model']=='P1_H0_baseline_saved'}
  for name in modelkeys:
   if name=='P1_H0_baseline_saved':continue
   cand={r['filename']:r for r in allrows if r['experiment']==exp and r['model']==name};common=sorted(set(ref)&set(cand));both=[f for f in common if ref[f]['success'] and cand[f]['success']];de=[cand[f]['signed_error_mm']-ref[f]['signed_error_mm'] for f in both]
   paired.append({'experiment':exp,'model':name,'paired_samples':len(both),'baseline_mae_mm':float(np.mean([abs(ref[f]['signed_error_mm']) for f in both])) if both else None,'candidate_mae_mm':float(np.mean([abs(cand[f]['signed_error_mm']) for f in both])) if both else None,'mean_paired_signed_error_change_mm':float(np.mean(de)) if de else None,'mean_paired_absolute_error_change_mm':float(np.mean([abs(cand[f]['signed_error_mm'])-abs(ref[f]['signed_error_mm']) for f in both])) if de else None})
 wcsv(OUT/'paired_model_comparison.csv',paired)
 # Figures use shared symmetric color limits per experiment across models.
 for exp in ('geometry_isolation','end_to_end'):
  vals=[r['bias_mm'] for r in pos_all if r['experiment']==exp and r['bias_mm'] is not None];lim=max([abs(x) for x in vals]+[1e-8])
  for name in modelkeys:
   means=[next((r['bias_mm'] for r in pos_all if r['experiment']==exp and r['model']==name and r['position_id']==f'P{i+1:02d}'),None) for i in range(25)];cells=[]
   for row in range(4,-1,-1):
    line=[]
    for col in range(5):
     ix=row*5+col;v=means[ix];norm=.5 if v is None else .5+.5*v/lim;color=cv2.applyColorMap(np.uint8([[np.clip(norm,0,1)*255]]),cv2.COLORMAP_TURBO)[0,0];cell=np.full((100,145,3),color,np.uint8);cv2.putText(cell,f'P{ix+1:02d}',(8,28),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,0,0),2);cv2.putText(cell,'NA' if v is None else f'{v:+.3f}',(8,68),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,0,0),2);line.append(cell)
    cells.append(np.hstack(line))
   cv2.imwrite(str(OUT/'figures'/f'{exp}_{name}_bias_5x5.png'),np.vstack(cells))
  good=[r for r in allrows if r['experiment']==exp and r['success']]
  for axis,key in [('x','center_x_mm'),('y','center_y_mm'),('radial','radial_distance_mm')]:chart(OUT/'figures'/f'{exp}_error_vs_{axis}.png',f'{exp}: signed error vs {axis.upper()}',[r[key] for r in good],[r['signed_error_mm'] for r in good],key,'signed error (mm)')
 # Report, generated from observed data.
 lines=['# Phase 2B — đánh giá 125 ảnh phôi','',f'- Ảnh: {len(obs)}; giữ split và segmentation baseline.','- Geometry isolation giữ mask/contour baseline; end-to-end tính lại undistortion/mask với cùng tham số.','', '| Experiment | Model | Success | Bias mm | MAE mm | RMSE mm |','|---|---|---:|---:|---:|---:|']
 for r in summary:
  if r['split']=='all_125': lines.append(f"| {r['experiment']} | {r['model']} | {r['success']}/{r['n']} | {r['bias_mm']} | {r['mae_mm']} | {r['rmse_mm']} |")
 lines += ['', 'H1/H2 tọa độ gốc cục bộ trên bảng; không khẳng định gốc máy.']
 (OUT/'workpiece_evaluation_report.md').write_text('\n'.join(lines), encoding='utf-8')
 print(json.dumps({'out':str(OUT),'images':len(obs),'rows':len(allrows),'models':len(modelkeys)},indent=2),flush=True)
if __name__=='__main__': main()
