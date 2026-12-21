#!/usr/bin/env python3
"""Fit primary ChArUco transforms and independently validate on the second view."""
from __future__ import annotations
import csv,json,math
from pathlib import Path
import cv2,numpy as np

ROOT=Path(__file__).resolve().parent; OUT=ROOT/'ket_qua'/'02b_geometry_validation'; P1=ROOT/'charuco_z0'/'charuco_z0.jpg'; P2=ROOT/'charuco_z0'/'WIN_20261214_15_31_44_Pro.jpg'; COUT=ROOT/'ket_qua'/'01b_calibration_target_correction'
def wcsv(p,rows):
 f=p.open('w',newline='',encoding='utf-8-sig');fields=list(dict.fromkeys(k for r in rows for k in r));wr=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');wr.writeheader();wr.writerows(rows);f.close()
def readcal(path):
 d=json.loads(path.read_text(encoding='utf-8-sig'));return np.array(d['camera_matrix'],float),np.array(d['distortion_coefficients'],float).reshape(-1)
def tr(p,H):return cv2.perspectiveTransform(np.asarray(p,np.float32).reshape(-1,1,2),H).reshape(-1,2)
def proj_pose(rv,tv,K,D):
 R=cv2.Rodrigues(rv)[0];C=-R.T@np.asarray(tv).reshape(3);axis=R.T[:,2];return R,C,axis
def robust_pose(obj,raw,K,D):
 # Evaluate planar IPPE solutions. Retain positive-depth solutions; choose lowest reprojection error.
 solutions=cv2.solvePnPGeneric(obj.reshape(-1,1,3).astype(np.float32),raw.reshape(-1,1,2).astype(np.float32),K,D,flags=cv2.SOLVEPNP_IPPE)
 opts=[]
 if solutions[0]:
  for rv,tv in zip(solutions[1],solutions[2]):
   R,C,axis=proj_pose(rv,tv,K,D);cam=(R@obj.T+np.asarray(tv).reshape(3,1)).T; e=np.linalg.norm(cv2.projectPoints(obj,rv,tv,K,D)[0].reshape(-1,2)-raw,axis=1);opts.append({'rvec':rv,'tvec':tv,'R':R,'C':C,'axis':axis,'rms':float(np.sqrt(np.mean(e**2))),'max_depth_min':float(cam[:,2].min()),'normal_camera_dot':float(axis[2])})
 valid=[x for x in opts if x['max_depth_min']>0]
 if not valid:
  ok,rv,tv=cv2.solvePnP(obj,raw,K,D,flags=cv2.SOLVEPNP_ITERATIVE)
  if not ok:raise RuntimeError('solvePnP failed')
  R,C,axis=proj_pose(rv,tv,K,D); e=np.linalg.norm(cv2.projectPoints(obj,rv,tv,K,D)[0].reshape(-1,2)-raw,axis=1); valid=[{'rvec':rv,'tvec':tv,'R':R,'C':C,'axis':axis,'rms':float(np.sqrt(np.mean(e**2))),'max_depth_min':float((R@obj.T+np.asarray(tv).reshape(3,1)).T[:,2].min()),'normal_camera_dot':float(axis[2])}]
 best=min(valid,key=lambda x:x['rms']);return best,opts
def pnp_homography(pose,K):
 R,t=pose['R'],np.asarray(pose['tvec']).reshape(3); M=np.column_stack([R[:,0],R[:,1],t]); H=np.linalg.inv(K@M);return H/H[2,2]
def rigid_align(src,dst):
 a=np.asarray(src,float);b=np.asarray(dst,float);ac=a.mean(axis=0);bc=b.mean(axis=0);U,S,Vt=np.linalg.svd((a-ac).T@(b-bc));R=U@Vt
 if np.linalg.det(R)<0:U[:,-1]*=-1;R=U@Vt
 t=bc-ac@R;aligned=a@R+t;return R,t,aligned
def pairs_for_grid(ncols=9,nrows=6):
 rows=[]
 for r in range(nrows):
  for c in range(ncols):
   i=r*ncols+c
   for dc in range(1,ncols-c): rows.append((i,i+dc,'X',dc,0))
   for dr in range(1,nrows-r): rows.append((i,i+dr*ncols,'Y',0,dr))
   for d in range(1,min(ncols-c,nrows-r)):
    rows.append((i,i+d*ncols+d,'diagonal+',d,d));
    if c>=d: rows.append((r*ncols+c,r*ncols+c+d*ncols-d,'diagonal-',d,-d))
 return rows
def metrics(err):
 a=np.asarray(err,float);return {'n':len(a),'bias_mm':float(a.mean()) if len(a) else None,'mae_mm':float(np.mean(np.abs(a))) if len(a) else None,'rmse_mm':float(np.sqrt(np.mean(a*a))) if len(a) else None,'median_mm':float(np.median(a)) if len(a) else None,'p95_absolute_mm':float(np.percentile(np.abs(a),95)) if len(a) else None,'max_absolute_mm':float(np.max(np.abs(a))) if len(a) else None}
def detect_image(path,board):
 im=cv2.imread(str(path));
 if im is None:raise FileNotFoundError(path)
 detector=cv2.aruco.CharucoDetector(board); corners,ids,mc,mi=detector.detectBoard(im)
 if ids is None: ids=np.empty(0,np.int32);corners=np.empty((0,1,2),np.float32)
 return im,np.asarray(corners,np.float32).reshape(-1,2),np.asarray(ids,np.int32).reshape(-1),mc,mi
def main():
 for d in [OUT,OUT/'homographies',OUT/'camera_poses',OUT/'primary_charuco',OUT/'validation_charuco',OUT/'figures']:d.mkdir(parents=True,exist_ok=True)
 c=json.loads((ROOT/'camera_calibration_KD_reference.json').read_text(encoding='utf-8-sig'));K0=np.array(c['camera_matrix'],float);D0=np.array(c['distortion_coefficients'],float).reshape(-1); K0r,D0r=readcal(COUT/'calibration_nominal_reproduced.npz') if False else (None,None)
 z=np.load(COUT/'calibration_nominal_reproduced.npz');K0r=z['camera_matrix'];D0r=z['distortion_coefficients'];z=np.load(COUT/'calibration_measured.npz');K1=z['camera_matrix'];D1=z['distortion_coefficients']
 # A/B deliberately use the stored K0; C/D use corrected intrinsics.
 calmodels={'A':(K0,D0,'K0_stored','nominal'),'B':(K0,D0,'K0_stored','measured'),'C':(K1,D1,'K1_measured','nominal'),'D':(K1,D1,'K1_measured','measured')}
 ar=cv2.aruco; board=ar.CharucoBoard((10,7),.025,.018,ar.getPredefinedDictionary(ar.DICT_4X4_50));nom=np.asarray(board.getChessboardCorners(),float)*1000;mx=(201.42/8)/25.;my=(124.85/5)/25.;meas=nom.copy();meas[:,0]*=mx;meas[:,1]*=my
 pimgs={}; primary={}; validation={}
 for label,path,target in [('primary',P1,primary),('validation',P2,validation)]:
  im,raw,ids,mc,mi=detect_image(path,board);pimgs[label]=im; target.update(raw=raw,ids=ids,mc=mc,mi=mi,path=path)
  if len(ids)==0:raise RuntimeError(f'No ChArUco corners detected in {path.name}')
  vis=im.copy()
  if mi is not None and len(mi): ar.drawDetectedMarkers(vis,mc,mi,(0,220,255))
  ar.drawDetectedCornersCharuco(vis,raw.reshape(-1,1,2),ids.reshape(-1,1),(0,0,255))
  for uv,cid in zip(raw,ids):cv2.putText(vis,str(int(cid)),tuple(np.rint(uv).astype(int)+(4,-4)),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,255,0),1,cv2.LINE_AA)
  cv2.putText(vis,f'{label}: markers={0 if mi is None else len(mi)} corners={len(ids)}/54',(25,40),cv2.FONT_HERSHEY_SIMPLEX,.8,(0,0,240),2)
  cv2.imwrite(str(OUT/f'{label}_charuco'/f'{path.stem}_corners.png'),vis)
 # Corner table includes both original K0 and K1 undistorted systems.
 corners=[]
 for label,data in [('primary',primary),('validation',validation)]:
  u0=cv2.undistortPoints(data['raw'].reshape(-1,1,2),K0,D0,P=K0).reshape(-1,2);u1=cv2.undistortPoints(data['raw'].reshape(-1,1,2),K1,D1,P=K1).reshape(-1,2)
  for cid,r,a,b in zip(data['ids'],data['raw'],u0,u1):corners.append({'image_role':label,'filename':data['path'].name,'width':pimgs[label].shape[1],'height':pimgs[label].shape[0],'corner_id':int(cid),'raw_u_px':float(r[0]),'raw_v_px':float(r[1]),'K0_undist_u_px':float(a[0]),'K0_undist_v_px':float(a[1]),'K1_undist_u_px':float(b[0]),'K1_undist_v_px':float(b[1])})
 wcsv(OUT/'charuco_corners_both_images.csv',corners)
 Hs={};poses={}; training=[]
 for name,(K,D,kname,gname) in calmodels.items():
  geom=nom if gname=='nominal' else meas; pp={int(i):p for i,p in zip(primary['ids'],primary['raw'])}; ids=np.array(sorted(pp),int); raw=np.array([pp[i] for i in ids],float); obj=geom[ids].astype(np.float32);und=cv2.undistortPoints(raw.reshape(-1,1,2),K,D,P=K).reshape(-1,2)
  h1,_=cv2.findHomography(und.astype(np.float32),obj[:,:2],0)
  pnp,allsol=robust_pose(obj,raw,K,D);pnp['tvec']=cv2.Rodrigues(pnp['rvec'])[1] if False else pnp.get('tvec',None)
  # Store the selected IPPE pose and the direct H2 matrix, then keep H1/H2 distinct.
  h2=pnp_homography(pnp,K)
  for ht,H in [('H1',h1),('H2',h2)]:
   Hs[(name,ht)]=H; (OUT/'homographies'/f'{name}_{ht}.json').write_text(json.dumps({'model':name,'homography':ht,'calibration':kname,'board_geometry':gname,'H_undistorted_pixel_to_local_board_mm':H.tolist(),'local_frame':'ChArUco inner corner ID0 origin, board x/y, no machine registration'},indent=2)+'\n',encoding='utf-8')
  pose={'model':name,'calibration':kname,'board_geometry':gname,'H1_pose':None,'H2_pose':{'rvec':np.asarray(pnp['rvec']).reshape(3).tolist(),'tvec_mm':np.asarray(pnp['tvec']).reshape(3).tolist(),'camera_center_board_mm':pnp['C'].tolist(),'camera_height_abs_Cz_mm':abs(float(pnp['C'][2])),'tilt_deg':float(np.degrees(np.arccos(np.clip(abs(pnp['axis'][2]),-1,1)))),'min_point_depth_mm':pnp['max_depth_min'],'reprojection_rms_px':pnp['rms'],'normal_camera_dot':pnp['normal_camera_dot'],'all_ippe_solutions':[{'rms_px':s['rms'],'min_depth_mm':s['max_depth_min'],'camera_center_z_mm':float(s['C'][2])} for s in allsol]}}
  # Derive H1 pose from its plane homography. Convert image-to-board inverse to board-to-image.
  Hboard2pix=np.linalg.inv(h1); B=np.linalg.inv(K)@Hboard2pix; lam=2./(np.linalg.norm(B[:,0])+np.linalg.norm(B[:,1])); r1,r2,t=B[:,0]*lam,B[:,1]*lam,B[:,2]*lam; R=np.column_stack([r1,r2,np.cross(r1,r2)]);u,_,vt=np.linalg.svd(R);R=u@np.diag([1.,1.,np.linalg.det(u@vt)])@vt;C=-R.T@t;axis=R.T[:,2];pose['H1_pose']={'camera_center_board_mm':C.tolist(),'camera_height_abs_Cz_mm':float(abs(C[2])),'tilt_deg':float(np.degrees(np.arccos(np.clip(abs(axis[2]),-1,1))))}
  poses[name]=pose;(OUT/'camera_poses'/f'{name}.json').write_text(json.dumps(pose,indent=2)+'\n',encoding='utf-8')
  fit1=np.linalg.norm(tr(und,h1)-obj[:,:2],axis=1);pr=cv2.projectPoints(obj,pnp['rvec'],pnp['tvec'],K,D)[0].reshape(-1,2);fit2=np.linalg.norm(pr-raw,axis=1)
  training.extend([{'model':name,'candidate':'H1','points':len(ids),'fit_rmse_board_mm':float(np.sqrt(np.mean(fit1**2))),'fit_rmse_pixel_px':None},{'model':name,'candidate':'H2','points':len(ids),'fit_rmse_board_mm':None,'fit_rmse_pixel_px':float(np.sqrt(np.mean(fit2**2))) }])
 wcsv(OUT/'primary_fit_residuals.csv',training)
 # H0 unchanged and recomputed from recorded machine marks using K1,D1.
 oldh=json.loads((ROOT/'homography_machine.json').read_text(encoding='utf-8-sig'));H0=np.array(oldh['homography_undistorted_pixel_to_machine_mm'],float)
 names=list(oldh['image_points_raw_px']); rawmarks=np.array([oldh['image_points_raw_px'][n] for n in names],np.float32); mach=np.array([oldh['machine_points_mm'][n] for n in names],np.float32); undmarks=cv2.undistortPoints(rawmarks.reshape(-1,1,2),K1,D1,P=K1).reshape(-1,2); H0r,_=cv2.findHomography(undmarks,mach,0)
 (OUT/'homographies'/'H0_recomputed_K1.json').write_text(json.dumps({'H_undistorted_pixel_to_machine_mm':H0r.tolist(),'input_point_source':'saved manual raw clicks in homography_machine.json','machine_coordinates_source':'saved declared A,B,C,E,F coordinates (299x300 mm)'} ,indent=2)+'\n',encoding='utf-8')
 (OUT/'homographies'/'H0_original.json').write_text(json.dumps(oldh,indent=2)+'\n',encoding='utf-8')
 # Validation corners transformed by primary H; all pairwise spans compared to one measured reference.
 pairdefs=[]
 for r in range(6):
  for c0 in range(9):
   i=r*9+c0
   for dc in range(1,9-c0):pairdefs.append((i,i+dc,'X',dc,0))
   for dr in range(1,6-r):pairdefs.append((i,i+dr*9,'Y',0,dr))
   for d in range(1,min(9-c0,6-r)):
    pairdefs.append((i,i+d*9+d,'diagonal+',d,d))
    if c0>=d:pairdefs.append((i,i+d*9-d,'diagonal-',d,-d))
 val_lookup={int(i):p for i,p in zip(validation['ids'],validation['raw'])}; val_ids=np.array(sorted(val_lookup),int); val_index={int(i):k for k,i in enumerate(val_ids)}; val_raw=np.array([val_lookup[i] for i in val_ids],float); ref_obj=meas[val_ids].astype(float)
 allspacing=[];rigidrows=[];orth=[];summary=[];allmodel=[]
 for name,(K,D,kname,gname) in calmodels.items():
  for ht in ('H1','H2'):
   H=Hs[(name,ht)];vund=cv2.undistortPoints(val_raw.reshape(-1,1,2),K,D,P=K).reshape(-1,2);pred=tr(vund,H); lookup={int(i):j for j,i in enumerate(val_ids)}
   for i,j,axis,di,dj in pairdefs:
    if i not in lookup or j not in lookup:continue
    ii,jj=lookup[i],lookup[j]; expected=float(np.hypot(di*25.1775,dj*24.97)); observed=float(np.linalg.norm(pred[jj]-pred[ii]));err=observed-expected; category=('max_x' if axis=='X' and di==8 else 'max_y' if axis=='Y' and dj==5 else f'{abs(di or dj)}_cell' if axis in ('X','Y') else 'diagonal')
    allspacing.append({'model':name,'candidate':ht,'validation_file':P2.name,'corner_id_1':i,'corner_id_2':j,'axis':axis,'delta_i':di,'delta_j':dj,'span_category':category,'reference_mm':expected,'observed_mm':observed,'signed_error_mm':err,'absolute_error_mm':abs(err),'relative_error_percent':100*err/expected,'mid_u_px':float((val_raw[ii,0]+val_raw[jj,0])/2),'mid_v_px':float((val_raw[ii,1]+val_raw[jj,1])/2)})
   R,t,aligned=rigid_align(pred,ref_obj[:,:2]); residual=np.linalg.norm(aligned-ref_obj[:,:2],axis=1)
   rigidrows.extend([{'model':name,'candidate':ht,'corner_id':int(cid),'predicted_local_x_mm':float(p[0]),'predicted_local_y_mm':float(p[1]),'aligned_x_mm':float(a[0]),'aligned_y_mm':float(a[1]),'reference_x_mm':float(q[0]),'reference_y_mm':float(q[1]),'residual_mm':float(e),'rotation_deg':float(np.degrees(np.arctan2(R[1,0],R[0,0]))),'translation_x_mm':float(t[0]),'translation_y_mm':float(t[1])} for cid,p,a,q,e in zip(val_ids,pred,aligned,ref_obj,residual)])
   # Only adjacent horizontal/vertical vectors contribute to local orthogonality.
   for r in range(5):
    for col in range(8):
     base=r*9+col; wanted=[base,base+1,base+9,base+10]
     if not all(i in lookup for i in wanted):continue
     a,b,cid,did=[lookup[i] for i in wanted];vx=pred[b]-pred[a];vy=pred[cid]-pred[a];ang=float(np.degrees(np.arccos(np.clip(vx@vy/(np.linalg.norm(vx)*np.linalg.norm(vy)),-1,1))));orth.append({'model':name,'candidate':ht,'cell_row':r,'cell_column':col,'corner_id':base,'angle_deg':ang,'error_from_90_deg':ang-90})
   for ax in ('X','Y','diagonal+','diagonal-','all'):
    rr=[x['signed_error_mm'] for x in allspacing if x['model']==name and x['candidate']==ht and (ax=='all' or x['axis']==ax)]
    if rr:
     a=np.asarray(rr);summary.append({'model':name,'candidate':ht,'group':ax,'n_spans':len(rr),'bias_mm':a.mean(),'mae_mm':np.abs(a).mean(),'rmse_mm':np.sqrt(np.mean(a*a)),'median_mm':np.median(a),'p95_abs_mm':np.percentile(np.abs(a),95),'max_abs_mm':np.max(np.abs(a))})
   allmodel.append({'model':name,'candidate':ht,'calibration':kname,'board_geometry':gname,'validation_corners':len(val_ids),'rigid_rotation_deg':float(np.degrees(np.arctan2(R[1,0],R[0,0]))),'rigid_translation_x_mm':float(t[0]),'rigid_translation_y_mm':float(t[1]),'rigid_shape_rmse_mm':float(np.sqrt(np.mean(residual**2))),'rigid_shape_mae_mm':float(np.mean(residual)),'rigid_shape_p95_mm':float(np.percentile(residual,95)),'orthogonality_mean_abs_deg':float(np.mean([abs(x['error_from_90_deg']) for x in orth if x['model']==name and x['candidate']==ht]))})
 # H0 invariant validation in machine frame.
 for label,K,D,H in [('H0_original_K0',K0,D0,H0),('H0_recomputed_K1',K1,D1,H0r)]:
  vund=cv2.undistortPoints(val_raw.reshape(-1,1,2),K,D,P=K).reshape(-1,2);mp=tr(vund,H)
  for i,j,axis,di,dj in pairdefs:
   if i not in val_index or j not in val_index:continue
   ii=val_index[i];jj=val_index[j];exp=float(np.hypot(di*25.1775,dj*24.97));obs=float(np.linalg.norm(mp[jj]-mp[ii]));e=obs-exp;allspacing.append({'model':label,'candidate':'H0','validation_file':P2.name,'corner_id_1':i,'corner_id_2':j,'axis':axis,'delta_i':di,'delta_j':dj,'span_category':'max_x' if axis=='X' and di==8 else 'max_y' if axis=='Y' and dj==5 else f'{abs(di or dj)}_cell' if axis in ('X','Y') else 'diagonal','reference_mm':exp,'observed_mm':obs,'signed_error_mm':e,'absolute_error_mm':abs(e),'relative_error_percent':100*e/exp})
 # Grouped local scale, model summaries, orthogonality and rigid residual.
 for model in sorted(set(x['model'] for x in allspacing)):
  for cat in sorted(set(x['span_category'] for x in allspacing if x['model']==model)):
   rr=[x['signed_error_mm'] for x in allspacing if x['model']==model and x['span_category']==cat];a=np.asarray(rr);summary.append({'model':model,'candidate':'H0' if model.startswith('H0_') else 'H1/H2 pooled below','group':cat,'n_spans':len(rr),'bias_mm':float(a.mean()),'mae_mm':float(np.abs(a).mean()),'rmse_mm':float(np.sqrt(np.mean(a*a))),'median_mm':float(np.median(a)),'p95_abs_mm':float(np.percentile(np.abs(a),95)),'max_abs_mm':float(np.max(np.abs(a)))})
 wcsv(OUT/'spacing_errors.csv',allspacing);wcsv(OUT/'rigid_alignment_errors.csv',rigidrows);wcsv(OUT/'orthogonality_errors.csv',orth);wcsv(OUT/'geometry_comparison.csv',allmodel+summary)
 # Inverse roundtrips of fitted planar transforms: ideal-coordinate algebra and raw distortion chain.
 invrows=[]
 for name,(K,D,_,_) in calmodels.items():
  for ht in ('H1','H2'):
   H=Hs[(name,ht)]; raw=primary['raw'];und=cv2.undistortPoints(raw.reshape(-1,1,2),K,D,P=K).reshape(-1,2);local=tr(und,H);backund=tr(local,np.linalg.inv(H));normalized=cv2.undistortPoints(backund.reshape(-1,1,2),K,None).reshape(-1,2);rays=np.column_stack([normalized,np.ones(len(normalized))]).reshape(-1,1,3);backraw=cv2.projectPoints(rays,np.zeros(3),np.zeros(3),K,D)[0].reshape(-1,2);e=np.linalg.norm(backraw-raw,axis=1)
   invrows.append({'model':name,'candidate':ht,'n':len(e),'roundtrip_mean_px':float(e.mean()),'roundtrip_max_px':float(e.max()),'min_camera_depth_mm':poses[name]['H2_pose']['min_point_depth_mm']})
 wcsv(OUT/'inverse_projection_checks.csv',invrows)
 # Pose and exact H0 machine recomputation records.
 h0fit=np.linalg.norm(tr(cv2.undistortPoints(rawmarks.reshape(-1,1,2),K1,D1,P=K1).reshape(-1,2),H0r)-mach,axis=1)
 (OUT/'H0_recomputed_fit_residuals.json').write_text(json.dumps({'H0_recomputed_from_K1_D1':H0r.tolist(),'raw_clicks_from_homography_machine_json':True,'machine_dimensions_unchanged':[299,300],'fit_residuals_mm':dict(zip(names,h0fit.tolist())),'mean_fit_mm':float(h0fit.mean()),'note':'Training residuals only; clicks/declared machine point coordinates are not independent ground truth.'},indent=2)+'\n',encoding='utf-8')
 (OUT/'validation_summary.json').write_text(json.dumps({'primary_file':P1.name,'validation_file':P2.name,'primary_resolution':[pimgs['primary'].shape[1],pimgs['primary'].shape[0]],'validation_resolution':[pimgs['validation'].shape[1],pimgs['validation'].shape[0]],'primary_detected_markers':int(0 if primary['mi'] is None else len(primary['mi'])),'primary_detected_corners':len(primary['ids']),'validation_detected_markers':int(0 if validation['mi'] is None else len(validation['mi'])),'validation_detected_corners':len(validation['ids']),'validation_corner_bbox_raw_px':[float(val_raw[:,0].min()),float(val_raw[:,1].min()),float(val_raw[:,0].max()),float(val_raw[:,1].max())],'models':allmodel,'rigid_alignment_is_SE2_only':True,'validation_used_for_fit':False,'H0_machine_dimensions_unchanged':[299,300]},indent=2)+'\n',encoding='utf-8')
 report=['# Phase 2B — xác thực hình học độc lập','',f'- Primary: `{P1.name}`; validation: `{P2.name}`. Validation được phát hiện riêng và **không tham gia fit H1/H2**.',f'- Góc ChArUco primary/validation: {len(primary["ids"])}/54 và {len(validation["ids"])}/54; marker: {0 if primary["mi"] is None else len(primary["mi"])} và {0 if validation["mi"] is None else len(validation["mi"])}.', '- Các mô hình A–D dùng cùng 54 corner ID, calibration tương ứng và các tổ hợp K/D với geometry danh nghĩa/đo riêng trục. Tất cả điểm validation được chấm với reference hình học measured 25.1775×24.9700 mm.', '- H1 là direct planar H từ ảnh primary; H2 là pose IPPE/PnP từ raw pixels với đúng K,D, chọn nghiệm positive-depth có residual nhỏ nhất. H2 candidate được xuất cùng nghiệm IPPE khác để kiểm tra ambiguity.', '- Alignment validation chỉ rigid SE(2) (rotation+translation); không scale/shear. Residual sau alignment chỉ đo shape consistency, không phải machine absolute accuracy.', '- H0 original giữ nguyên. H0 recomputed K1 dùng raw clicks/machine points đã lưu; sai số tại 5 điểm là fitting residual, không phải kiểm chứng độc lập. 299×300 mm giữ nguyên.', '- Chi tiết từng span theo 1/2/4 cell, max X/Y, diagonal và all valid: `spacing_errors.csv`; residual rigid: `rigid_alignment_errors.csv`; góc: `orthogonality_errors.csv`.', '- Chưa có board-to-machine SE(2) đáng tin cậy; H1/H2 vẫn trong local board frame. Không ghép tọa độ validation vào primary frame như absolute coordinates.','']
 (OUT/'geometry_validation_report.md').write_text('\n'.join(report),encoding='utf-8')
 print(json.dumps({'out':str(OUT),'primary_corners':len(primary['ids']),'validation_corners':len(validation['ids']),'models':len(allmodel),'best_validation_shapes':sorted(allmodel,key=lambda x:x['rigid_shape_rmse_mm'])[:4],'h0_recomputed_fit_mean_mm':float(h0fit.mean())},indent=2),flush=True)
if __name__=='__main__':main()
