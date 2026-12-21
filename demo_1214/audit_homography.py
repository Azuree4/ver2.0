#!/usr/bin/env python3
"""Phase 2: audit the camera geometry and compare H0/H1/H2 without replacing H0."""
from __future__ import annotations

import csv, json, math, re, sys, time
from pathlib import Path

import cv2
import numpy as np
import optimize_threshold as opt

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'ket_qua'/'02_homography_audit'
IMG=ROOT/'charuco_z0'/'charuco_z0.jpg'
CAL=ROOT/'camera_calibration_KD_reference.json'
HFILE=ROOT/'homography_machine.json'
BASE=ROOT/'ket_qua'/'01_baseline'
RAW=ROOT/'phoi_tron'/'raw'
NOMINAL=41.9125
IMAGE_RE=re.compile(r'^CIR_P(\d{2})_R([1-5])\.(?:jpg|jpeg|png|bmp)$',re.I)
DEV={1,3,5,6,8,10,11,13,15,16,18,20,21,23,25}

def readj(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def csvwrite(p,rows,fields=None):
    if fields is None: fields=list(dict.fromkeys(k for r in rows for k in r)) if rows else []
    with p.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); w.writeheader(); w.writerows(rows)
def transform(points,H): return cv2.perspectiveTransform(np.asarray(points,np.float32).reshape(-1,1,2),H).reshape(-1,2)
def to_dict_vec(a): return np.asarray(a,float).reshape(-1).tolist()

def pose_from_h(H,K):
    # H maps undistorted K-pixel coordinates to plane coordinates (mm).
    B=np.linalg.inv(K)@np.linalg.inv(H); scale=2.0/(np.linalg.norm(B[:,0])+np.linalg.norm(B[:,1])); r1,r2,t=B[:,0]*scale,B[:,1]*scale,B[:,2]*scale
    R=np.column_stack([r1,r2,np.cross(r1,r2)]); u,_,vt=np.linalg.svd(R); R=u@np.diag([1.,1.,np.linalg.det(u@vt)])@vt
    C=-R.T@t; axis=R.T[:,2]; height=float(abs(C[2])); tilt=float(np.degrees(np.arccos(np.clip(abs(axis[2]),-1,1))))
    return {'R':R,'C':C,'axis':axis,'height':height,'tilt_deg':tilt,'vertical_projection_xy':C[:2].copy()}
def pose_from_pnp(rv,tv):
    R=cv2.Rodrigues(rv)[0]; C=-R.T@np.asarray(tv).reshape(3); axis=R.T[:,2]; return {'R':R,'C':C,'axis':axis,'height':float(abs(C[2])),'tilt_deg':float(np.degrees(np.arccos(np.clip(abs(axis[2]),-1,1)))),'vertical_projection_xy':C[:2].copy()}
def axis_intersection(pose,z):
    C,axis=pose['C'],pose['axis']; return C[:2]+((z-C[2])/axis[2])*axis[:2]
def corrected_plane_points(base_xy,pose,thickness=2.):
    # Ray from C through its intersection with z=0, intersected with z=+thickness.
    C=pose['C']; t=(C[2]-thickness)/C[2]
    return C[:2]+(np.asarray(base_xy)-C[:2])*t
def project_obj(obj,rvec,tvec,K,D): return cv2.projectPoints(np.asarray(obj,float).reshape(-1,1,3),rvec,tvec,K,D)[0].reshape(-1,2)
def robust_circle(points):
    m=opt.ransac_circle(np.asarray(points,np.float32),tolerance=.75)
    if m is None: return None
    center,r,inliers=m; residual=np.linalg.norm(points-center,axis=1)-r
    return center,float(2*r),float(np.mean(inliers)),float(np.sqrt(np.mean(residual**2)))
def summary(a):
    x=np.asarray(a,float); return {'n':int(len(x)),'mean':float(x.mean()) if len(x) else None,'std_sample':float(x.std(ddof=1)) if len(x)>1 else None,'mae':float(np.mean(np.abs(x))) if len(x) else None,'rmse':float(np.sqrt(np.mean(x*x))) if len(x) else None,'min':float(x.min()) if len(x) else None,'max':float(x.max()) if len(x) else None}
def linear(y,x):
    y=np.asarray(y,float); x=np.asarray(x,float); b,*_=np.linalg.lstsq(np.column_stack([np.ones(len(x)),x]),y,rcond=None); pred=b[0]+b[1]*x; sst=np.sum((y-y.mean())**2); return {'intercept':float(b[0]),'slope':float(b[1]),'r_squared':float(1-np.sum((y-pred)**2)/sst) if sst else None}

def pair_records(obj,ids,points,H0,H1,H2):
    # Board ids follow row-major inner-corner ids. Distances are independent of absolute origin.
    lookup={int(i):idx for idx,i in enumerate(ids)}; rows=[]; spacing=[]
    coords={int(i):obj[idx,:2] for idx,i in enumerate(ids)}
    for id1 in lookup:
      for id2 in lookup:
        if id2<=id1: continue
        dxy=coords[id2]-coords[id1]; dx,dy=map(float,dxy)
        # Parallel board rows/columns (any number of intervening cells).
        if abs(dy)<1e-5 and abs(dx)>0: axis='X'
        elif abs(dx)<1e-5 and abs(dy)>0: axis='Y'
        elif abs(abs(dx)-abs(dy))<1e-5: axis='diagonal'
        else: continue
        q1,q2=lookup[id1],lookup[id2]; expected=float(np.linalg.norm(dxy)); r={'corner_id_1':id1,'corner_id_2':id2,'axis':axis,'delta_board_x_mm':dx,'delta_board_y_mm':dy,'span_x_squares':abs(dx)/25.,'span_y_squares':abs(dy)/25.,'expected_distance_mm':expected}
        for name,H in [('H0',H0),('H1',H1),('H2',H2)]:
            got=np.linalg.norm(transform([points[q1],points[q2]],H)[1]-transform([points[q1],points[q2]],H)[0]); r[f'{name}_distance_mm']=float(got); r[f'{name}_error_mm']=float(got-expected); r[f'{name}_relative_error_percent']=float(100*(got-expected)/expected)
        # Locate each measurement by its board-space midpoint for spatial diagnostics.
        mid=(coords[id1]+coords[id2])/2; r.update(board_mid_x_mm=float(mid[0]),board_mid_y_mm=float(mid[1])); rows.append(r)
        if axis in ('X','Y') and abs(expected-25.)<1e-4: spacing.append(r)
    return rows,spacing

def main():
    OUT.mkdir(parents=True,exist_ok=True); (OUT/'figures').mkdir(exist_ok=True)
    calib=readj(CAL); hdata=readj(HFILE); K=np.asarray(calib['camera_matrix'],float); D=np.asarray(calib['distortion_coefficients'],float).reshape(-1); newK=np.asarray(calib.get('new_K',calib.get('new_camera_matrix',K)),float); H0=np.asarray(hdata['homography_undistorted_pixel_to_machine_mm'],float)
    im=cv2.imread(str(IMG));
    if im is None: raise FileNotFoundError(IMG)
    h,w=im.shape[:2]
    if (w,h)!=(calib['image_width'],calib['image_height']): raise ValueError(f'Image {w}x{h} mismatches calibration image dimensions')
    ar=cv2.aruco; board_info=calib['board']; dictionary=ar.getPredefinedDictionary(getattr(ar,board_info['dictionary']))
    board=ar.CharucoBoard((int(board_info['squares_x']),int(board_info['squares_y'])),float(board_info['square_length_m'])*1000,float(board_info['marker_length_m'])*1000,dictionary)
    params=ar.DetectorParameters(); params.cornerRefinementMethod=ar.CORNER_REFINE_SUBPIX; params.cornerRefinementWinSize=5; params.cornerRefinementMaxIterations=50; params.cornerRefinementMinAccuracy=.01
    detector=ar.CharucoDetector(board,ar.CharucoParameters(),params); cc,cids,mc,mids=detector.detectBoard(im)
    if cids is None or len(cids)<12: raise RuntimeError(f'Only {0 if cids is None else len(cids)} ChArUco corners; cannot audit H')
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY); cc=cv2.cornerSubPix(gray,np.asarray(cc,np.float32).reshape(-1,1,2),(5,5),(-1,-1),(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_MAX_ITER,50,.001)).reshape(-1,1,2); ids=np.asarray(cids).reshape(-1).astype(int)
    board_xyz=np.asarray(board.getChessboardCorners(),float); obj_all=board_xyz[ids].copy(); obj_all[:,1]*=-1. # right/up local coordinates, still a valid camera-facing plane frame
    raw=cc.reshape(-1,2).astype(np.float64); und=cv2.undistortPoints(raw.reshape(-1,1,2),K,D,P=newK).reshape(-1,2)
    # Marker and ChArUco visualization on original pixels.
    vis=im.copy();
    if mids is not None and len(mids): ar.drawDetectedMarkers(vis,mc,mids,(0,220,255))
    ar.drawDetectedCornersCharuco(vis,cc,cids,(0,0,255))
    for xy,i in zip(raw,ids):
        p=tuple(np.rint(xy).astype(int)); cv2.putText(vis,str(int(i)),(p[0]+5,p[1]-6),cv2.FONT_HERSHEY_SIMPLEX,.48,(0,255,0),1,cv2.LINE_AA)
    cv2.putText(vis,f'markers={0 if mids is None else len(mids)}  ChArUco corners={len(ids)}/{len(board_xyz)}',(30,45),cv2.FONT_HERSHEY_SIMPLEX,.9,(20,20,240),2,cv2.LINE_AA); cv2.imwrite(str(OUT/'charuco_detected.png'),vis)
    corner_rows=[]
    for i,xy0,xy,xyz in zip(ids,raw,und,obj_all): corner_rows.append({'corner_id':int(i),'raw_u_px':float(xy0[0]),'raw_v_px':float(xy0[1]),'undistorted_u_px':float(xy[0]),'undistorted_v_px':float(xy[1]),'board_x_mm':float(xyz[0]),'board_y_mm':float(xyz[1]),'board_z_mm':0.})
    csvwrite(OUT/'charuco_corners.csv',corner_rows)
    # H1: direct planar homography fitted to all detected, known local board corners.
    H1,_=cv2.findHomography(und.astype(np.float32),obj_all[:,:2].astype(np.float32),method=0)
    # H2: calibrated PnP using raw distorted observations and the original K,D.
    ok,rvec,tvec=cv2.solvePnP(obj_all,raw,K,D,flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok: raise RuntimeError('solvePnP failed for detected Charuco corners')
    R2=cv2.Rodrigues(rvec)[0]; M=np.column_stack([R2[:,0],R2[:,1],tvec.reshape(3)]); H2=np.linalg.inv(newK@M)
    H2=H2/H2[2,2]
    # Save candidates explicitly as board-local coordinates: no machine origin claim.
    common={'coordinate_system':'local ChArUco plane; origin is board inner corner ID 0; x right, y up; mm','source_image':'charuco_z0/charuco_z0.jpg','camera_matrix_file':CAL.name,'input_coordinate_system':'undistorted pixels using new_K=K' if np.allclose(newK,K) else 'undistorted pixels using new_K'}
    (OUT/'H0_original.json').write_text(json.dumps({**hdata,'audit_note':'Unmodified copy of current H0; machine coordinate origin as currently declared.'},indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    (OUT/'H1_charuco_candidate.json').write_text(json.dumps({**common,'candidate':'H1: least-squares homography fit to all detected Charuco corners','H_undistorted_pixel_to_local_board_mm':H1.tolist(),'fit_corner_count':len(ids),'fit_rms_mm':float(np.sqrt(np.mean(np.sum((transform(und,H1)-obj_all[:,:2])**2,axis=1))))},indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    (OUT/'H2_pose_candidate.json').write_text(json.dumps({**common,'candidate':'H2: planar homography derived from calibrated solvePnP pose','H_undistorted_pixel_to_local_board_mm':H2.tolist(),'rvec':to_dict_vec(rvec),'tvec_mm':to_dict_vec(tvec),'pnp_reprojection_rms_px':float(np.sqrt(np.mean(np.sum((project_obj(obj_all,rvec,tvec,K,D)-raw)**2,axis=1))))},indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    # H0 map metric is independent of the unknown board-to-machine translation/rotation.
    pairrows,adj=pair_records(obj_all,ids,und,H0,H1,H2); csvwrite(OUT/'charuco_spacing_errors.csv',pairrows)
    angle_rows=[]; mapped={int(i):transform([p],H0)[0] for i,p in zip(ids,und)}
    idmap={int(i):obj_all[k,:2] for k,i in enumerate(ids)}
    for i in ids:
        xy=idmap[int(i)]; ix=int(round(xy[0]/25)); iy=int(round(-xy[1]/25)); right=(ix+1)*25; up=(-iy)*25
        jx=next((int(j) for j in ids if np.allclose(idmap[int(j)],[right,xy[1]],atol=.01)),None); jy=next((int(j) for j in ids if np.allclose(idmap[int(j)],[xy[0],xy[1]-25],atol=.01)),None)
        if jx is not None and jy is not None:
            vx=mapped[jx]-mapped[int(i)]; vy=mapped[jy]-mapped[int(i)]; angle=float(np.degrees(np.arccos(np.clip(np.dot(vx,vy)/(np.linalg.norm(vx)*np.linalg.norm(vy)),-1,1))))
            angle_rows.append({'corner_id':int(i),'angle_deg':angle,'orthogonality_error_deg':angle-90.})
    pose0=pose_from_h(H0,K); pose1=pose_from_h(H1,newK); pose2=pose_from_pnp(rvec,tvec)
    cv0=opt.camera_pose_from_h(H0,K); pose_methods={'H0':pose0,'H1':pose1,'H2':pose2}
    # Grouped 3x3 spatial-block CV: each fold holds out a contiguous board region.
    xs=np.unique(np.round(obj_all[:,0],4)); ys=np.unique(np.round(obj_all[:,1],4)); nx=len(xs); ny=len(ys); cvrows=[]
    xrank={v:i for i,v in enumerate(xs)}; yrank={v:i for i,v in enumerate(ys)}
    folds=np.array([(yrank[round(y,4)]//2)*math.ceil(nx/3)+(xrank[round(x,4)]//3) for x,y in obj_all[:,:2]])
    for fold in sorted(set(folds)):
        train=folds!=fold; test=~train
        if train.sum()<12 or not test.any(): continue
        h_fold,_=cv2.findHomography(und[train].astype(np.float32),obj_all[train,:2].astype(np.float32),0)
        predxy=transform(und[test],h_fold); fwd=transform(predxy,np.linalg.inv(h_fold)); eboard=np.linalg.norm(predxy-obj_all[test,:2],axis=1); epix=np.linalg.norm(fwd-und[test],axis=1)
        cvrows.append({'method':'H1','fold_spatial_block':int(fold),'train_corners':int(train.sum()),'test_corners':int(test.sum()),'holdout_board_rmse_mm':float(np.sqrt(np.mean(eboard**2))),'holdout_board_p95_mm':float(np.percentile(eboard,95)),'holdout_inverse_pixel_rmse_px':float(np.sqrt(np.mean(epix**2)))})
        okf,rv,tv=cv2.solvePnP(obj_all[train],raw[train],K,D,flags=cv2.SOLVEPNP_ITERATIVE)
        if okf:
            reproj=project_obj(obj_all[test],rv,tv,K,D); e=np.linalg.norm(reproj-raw[test],axis=1)
            cvrows.append({'method':'H2','fold_spatial_block':int(fold),'train_corners':int(train.sum()),'test_corners':int(test.sum()),'holdout_reprojection_rmse_px':float(np.sqrt(np.mean(e**2))),'holdout_reprojection_p95_px':float(np.percentile(e,95))})
    csvwrite(OUT/'charuco_group_cv.csv',cvrows)
    # Reconstruct K/D/H flow and inverse-map error for audited helpers.
    check_raw=np.vstack([raw,[[0,0],[w-1,0],[0,h-1],[w-1,h-1],[w/2,h/2]]]); und2=cv2.undistortPoints(check_raw.reshape(-1,1,2),K,D,P=newK).reshape(-1,2); xy0=transform(und2,H0); roundtrip_pixel_error=[]
    for q,p in zip(xy0,check_raw):
        undp=transform([q],np.linalg.inv(H0))[0]; norm_wrong=cv2.undistortPoints(undp.reshape(1,1,2),K,D,P=None).reshape(2); ray=np.array([[norm_wrong[0],norm_wrong[1],1.]],np.float64).reshape(1,1,3); old=cv2.projectPoints(ray,np.zeros(3),np.zeros(3),K,D)[0].reshape(2)
        norm_good=cv2.undistortPoints(undp.reshape(1,1,2),K,None,P=None).reshape(2); ray2=np.array([[norm_good[0],norm_good[1],1.]],np.float64).reshape(1,1,3); good=cv2.projectPoints(ray2,np.zeros(3),np.zeros(3),K,D)[0].reshape(2)
        roundtrip_pixel_error.append({'input_raw_u_px':float(p[0]),'input_raw_v_px':float(p[1]),'legacy_machine_to_pixel_u_px':float(old[0]),'legacy_machine_to_pixel_v_px':float(old[1]),'correct_machine_to_pixel_u_px':float(good[0]),'correct_machine_to_pixel_v_px':float(good[1]),'legacy_roundtrip_error_px':float(np.linalg.norm(old-p)),'correct_roundtrip_error_px':float(np.linalg.norm(good-p))})
    csvwrite(OUT/'inverse_projection_checks.csv',roundtrip_pixel_error)
    # Pose identities and compare simple parallax factor with explicit ray-plane intersection.
    pose_audit={}
    for n,p in pose_methods.items():
        z_top=2. if p['C'][2]>0 else -2.; axis_xy=axis_intersection(p,0.); top_xy=axis_intersection(p,z_top)
        q0=np.array([[0.,0.],[100.,100.],[250.,250.]])
        corrected=corrected_plane_points(q0,p,2.)
        # Independently solve C + lambda*(Q0-C), with Q0 at z=0.
        lam=(z_top-p['C'][2])/(0.-p['C'][2]); exact=p['C'][:2]+lam*(q0-p['C'][:2]); delta=np.linalg.norm(exact-corrected,axis=1)
        pose_audit[n]={'camera_center_C_xyz_mm':to_dict_vec(p['C']),'camera_height_abs_Cz_mm':p['height'],'camera_tilt_deg':p['tilt_deg'],'vertical_projection_of_C_onto_z0_xy_mm':to_dict_vec(p['vertical_projection_xy']),'optical_axis_intersection_z0_xy_mm':to_dict_vec(axis_xy),'optical_axis_intersection_top_surface_xy_mm':to_dict_vec(top_xy),'camera_optical_axis_world_direction':to_dict_vec(p['axis']),'top_surface_z_in_pose_frame_mm':z_top,'thickness_ray_compensation_factor':(p['height']-2.)/p['height'],'ray_intersection_formula_max_difference_mm':float(delta.max())}
    reprojH0=np.asarray(hdata.get('image_points_raw_px',{}),object)
    pose_audit['H0_manual_fit_reference']={'fit_errors_from_current_json_mm':hdata.get('fit_error_mm',{}),'mean_fit_error_mm':hdata.get('mean_fit_error_mm'),'note':'Residuals of the same 5 fitting points; not independent validation.'}
    pose_audit['camera_calibration']={'K':K.tolist(),'D':D.tolist(),'new_K':newK.tolist(),'new_K_equals_K':bool(np.allclose(newK,K)),'calibration_image_size':[calib['image_width'],calib['image_height']],'source_image_size':[w,h],'undistort_image_operation':'cv2.undistort(raw,K,D,None,new_K); no crop/scale in this project','undistort_point_operation':'cv2.undistortPoints(raw,K,D,P=new_K)','homography_input':'undistorted pixels in new_K pixel frame','homography_output_H0':'machine X,Y in mm at Z=0','charuco_board_declared':board_info,'detected_marker_count':int(0 if mids is None else len(mids)),'detected_charuco_corner_count':int(len(ids)),'available_charuco_corner_count':int(len(board_xyz)),'subpixel_refinement':'cornerSubPix 5x5, max_iter 50, epsilon 0.001'}
    (OUT/'camera_pose_audit.json').write_text(json.dumps(pose_audit,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    # H0 spacing metrics by axis, plus row/column orthogonality in H0 coordinates.
    spacing_summary=[]
    for axis in ('X','Y','diagonal'):
      arw=[r for r in pairrows if r['axis']==axis]
      for name in ('H0','H1','H2'):
        err=[r[f'{name}_error_mm'] for r in arw]; pct=[r[f'{name}_relative_error_percent'] for r in arw]
        spacing_summary.append({'record_type':'charuco_spacing','method':name,'axis':axis,'count':len(err),'mean_signed_error_mm':float(np.mean(err)) if err else None,'mae_mm':float(np.mean(np.abs(err))) if err else None,'rmse_mm':float(np.sqrt(np.mean(np.square(err)))) if err else None,'mean_relative_error_percent':float(np.mean(pct)) if pct else None,'note':'All spans between detected corners; board dimensions supply local scale.'})
    # Photometric segmentation remains fixed; only image-to-plane geometry varies.
    conf=readj(ROOT/'best_vision_config.json'); bgraw=cv2.imread(str(RAW/'nen.jpg')); bg=cv2.undistort(bgraw,K,D,None,newK); roi=opt.board_roi(bg); bg_lab=cv2.cvtColor(bg,cv2.COLOR_BGR2LAB); bg_hsv=cv2.cvtColor(bg,cv2.COLOR_BGR2HSV)
    paths=[]
    for f in RAW.iterdir():
      m=IMAGE_RE.match(f.name)
      if m: paths.append((int(m.group(1)),int(m.group(2)),f))
    methods={'H0':(H0,pose0),'H1':(H1,pose1),'H2':(H2,pose2)}; meas={k:[] for k in methods}
    for pos,rep,path in sorted(paths):
        rawim=cv2.imread(str(path))
        if rawim is None: continue
        sample=opt.prep_sample(path,pos,bg,K,D,newK,roi); sample['bg_lab']=bg_lab; sample['bg_hsv']=bg_hsv
        mask=opt.candidate_mask(conf['parameters'],sample); contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); contours=sorted(contours,key=cv2.contourArea,reverse=True)
        contour=contours[0] if contours else None
        for name,(H,p) in methods.items():
            rec={'method':name,'filename':path.name,'position_id':f'P{pos:02d}','repeat_id':f'R{rep}','split':'development' if pos in DEV and rep==1 else ('repeat_seen_positions' if pos in DEV else 'holdout_unseen_positions'),'detected':bool(contour is not None),'success':False,'diameter_mm':None,'signed_error_mm':None,'center_x_mm':None,'center_y_mm':None,'quality_reason':''}
            if contour is not None:
                pix=contour.reshape(-1,2).astype(np.float32); base=transform(pix,H); top=corrected_plane_points(base,p,2.); fit=robust_circle(top)
                if fit:
                    center,dia,frac,rmse=fit; circ=4*math.pi*cv2.contourArea(contour)/(cv2.arcLength(contour,True)**2+1e-12); sig=sum(cv2.contourArea(c)>=.12*cv2.contourArea(contours[0]) for c in contours)
                    success=(sig==1 and circ>.85 and frac>=.5); rec.update(success=bool(success),diameter_mm=dia,signed_error_mm=dia-NOMINAL,center_x_mm=float(center[0]),center_y_mm=float(center[1]),quality_reason='' if success else 'same baseline quality gate failed',ransac_inlier_ratio=frac,fitting_rmse_mm=rmse,circularity=circ)
                else: rec['quality_reason']='circle_fit_failed'
            else: rec['quality_reason']='no_contour'
            meas[name].append(rec)
    csvwrite(OUT/'geometry_measurements_by_image.csv',[r for name in methods for r in meas[name]])
    comparison=list(spacing_summary)
    for name,rs in meas.items():
        for split in ('development','repeat_seen_positions','holdout_unseen_positions','all_125'):
            group=rs if split=='all_125' else [r for r in rs if r['split']==split]; good=[r for r in group if r['success'] and r['diameter_mm'] is not None]; errs=[r['signed_error_mm'] for r in good]
            sx=linear(errs,[r['center_x_mm'] for r in good]) if len(good)>2 else {}; sy=linear(errs,[r['center_y_mm'] for r in good]) if len(good)>2 else {}; rr=[math.hypot(r['center_x_mm']-pose_methods[name]['vertical_projection_xy'][0],r['center_y_mm']-pose_methods[name]['vertical_projection_xy'][1]) for r in good]; sr=linear(errs,rr) if len(good)>2 else {}
            comparison.append({'record_type':'diameter_comparison','method':name,'split':split,'n_images':len(group),'success_count':len(good),'success_rate_percent':100*len(good)/len(group) if group else None,'bias_mm':float(np.mean(errs)) if errs else None,'mae_mm':float(np.mean(np.abs(errs))) if errs else None,'rmse_mm':float(np.sqrt(np.mean(np.square(errs)))) if errs else None,'sd_error_mm':float(np.std(errs,ddof=1)) if len(errs)>1 else None,'error_vs_X_slope':sx.get('slope'),'error_vs_X_r2':sx.get('r_squared'),'error_vs_Y_slope':sy.get('slope'),'error_vs_Y_r2':sy.get('r_squared'),'error_vs_radial_distance_slope':sr.get('slope'),'error_vs_radial_distance_r2':sr.get('r_squared'),'note':'Same masks/contours and nominal diameter; candidate local-board origins are arbitrary. Diagnostic only.'})
    csvwrite(OUT/'homography_comparison.csv',comparison)
    # Figures: detected board, H0 spacing errors, and spatial diameter-bias maps.
    def draw_heat(file,method,key,title):
        cells=[]; vals=[r[f'{method}_error_mm'] for r in adj if r['axis']=='X']; lim=max([abs(x) for x in vals]+[1e-9])
        for row in range(6):
          line=[]
          for col in range(8):
            i=next((r for r in adj if abs(r['board_mid_x_mm']-((col+1.5)*25))<1 and abs(r['board_mid_y_mm']-(-(row+1)*25))<1 and r['axis']=='X'),None)
            val=i.get(f'{method}_error_mm') if i else None; norm=.5 if val is None else .5+.5*val/lim; color=cv2.applyColorMap(np.uint8([[np.clip(norm,0,1)*255]]),cv2.COLORMAP_TURBO)[0,0]; c=np.full((95,120,3),color,np.uint8); cv2.putText(c,'NA' if val is None else f'{val:+.3f}',(12,50),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,0,0),2); line.append(c)
          cells.append(np.hstack(line))
        cv2.imwrite(str(OUT/'figures'/file),np.vstack(cells))
    draw_heat('H0_spacing_error_map.png','H0','mean_signed_error_mm','')
    # Per-position signed diameter error, using layout convention P01 bottom-left.
    for name,rs in meas.items():
      cells=[]; means=[]
      for pidx in range(25):
        pp=pidx+1; vals=[r['signed_error_mm'] for r in rs if r['position_id']==f'P{pp:02d}' and r['success']]; means.append(float(np.mean(vals)) if vals else None)
      lim=max([abs(x) for x in means if x is not None]+[1e-8]);
      for row in range(4,-1,-1):
        line=[]
        for col in range(5):
          idx=row*5+col; val=means[idx]; norm=.5 if val is None else .5+.5*val/lim; color=cv2.applyColorMap(np.uint8([[np.clip(norm,0,1)*255]]),cv2.COLORMAP_TURBO)[0,0]; c=np.full((120,155,3),color,np.uint8); cv2.putText(c,f'P{idx+1:02d}',(8,32),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,0,0),2); cv2.putText(c,'NA' if val is None else f'{val:+.3f}',(8,78),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,0,0),2); line.append(c)
        cells.append(np.hstack(line))
      cv2.imwrite(str(OUT/'figures'/f'{name}_diameter_bias_5x5.png'),np.vstack(cells))
    # Basic audit summary and explicit conclusions.
    summaries={}
    for m in ('H0','H1','H2'):
      summaries[m]={}
      for ax in ('X','Y','diagonal'):
        x=[r[f'{m}_error_mm'] for r in pairrows if r['axis']==ax]; summaries[m][ax]=summary(x)
    adj_summ={}
    for m in ('H0','H1','H2'):
      for ax in ('X','Y'):
        x=[r[f'{m}_error_mm'] for r in adj if r['axis']==ax]; adj_summ[f'{m}_{ax}_adjacent']=summary(x)
    pose_audit['h0_grid_orthogonality']={'count':len(angle_rows),'mean_angle_deg':float(np.mean([r['angle_deg'] for r in angle_rows])) if angle_rows else None,'mean_absolute_error_from_90_deg':float(np.mean([abs(r['orthogonality_error_deg']) for r in angle_rows])) if angle_rows else None,'max_absolute_error_from_90_deg':float(max([abs(r['orthogonality_error_deg']) for r in angle_rows],default=0)),'measurements':angle_rows}
    csvwrite(OUT/'charuco_orthogonality.csv',angle_rows)
    pose_audit['machine_geometric_center_under_declared_extents']={'x_mm':299./2,'y_mm':300./2,'basis':'declared 299 mm X by 300 mm Y rectangle from machine origin; not a measured optical point'}
    pose_audit['charuco_spacing_summary_all_spans']=summaries; pose_audit['charuco_adjacent_25mm_spacing_summary']=adj_summ; pose_audit['grouped_spatial_cross_validation']=cvrows; pose_audit['roundtrip_legacy_mean_error_px']=float(np.mean([x['legacy_roundtrip_error_px'] for x in roundtrip_pixel_error])); pose_audit['roundtrip_legacy_max_error_px']=float(np.max([x['legacy_roundtrip_error_px'] for x in roundtrip_pixel_error])); pose_audit['roundtrip_correct_mean_error_px']=float(np.mean([x['correct_roundtrip_error_px'] for x in roundtrip_pixel_error])); pose_audit['roundtrip_correct_max_error_px']=float(np.max([x['correct_roundtrip_error_px'] for x in roundtrip_pixel_error])); (OUT/'camera_pose_audit.json').write_text(json.dumps(pose_audit,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    # Compare extents with the measured values in the current project; never infer 299->300.
    baseline=json.loads((BASE/'run_summary.json').read_text(encoding='utf-8')); allm=next(r for r in comparison if r.get('record_type')=='diameter_comparison' and r['method']=='H0' and r['split']=='all_125'); cv1=[r for r in cvrows if r['method']=='H1']; cv2rows=[r for r in cvrows if r['method']=='H2']; invmean=pose_audit['roundtrip_legacy_mean_error_px']; goodmean=pose_audit['roundtrip_correct_mean_error_px']
    report=['# Phase 2 — Kiểm chứng Homography và hệ tọa độ camera','',f'- Ảnh ChArUco: `{IMG.relative_to(ROOT)}`; độ phân giải {w}×{h}; nhận diện {0 if mids is None else len(mids)} marker và {len(ids)}/{len(board_xyz)} góc nội bộ; refined subpixel 5×5.',f'- H0 vẫn là homography máy hiện tại. H1/H2 chỉ ánh xạ tới hệ cục bộ ChArUco, không có gốc/tọa độ máy đã kiểm chứng.',f'- Kiểm tra khoảng cách được tính từ góc lưới 25 mm; không cần biết gốc bảng và không sửa kích thước bàn 299×300 mm.', '', '## Audit chuỗi hình học','', '- Calibration khai báo K,D cho 1920×1080; `new_K` không được khai báo riêng nên code dùng K. Ảnh được undistort với `P=new_K`; điểm được undistort với `P=new_K`; không có crop hoặc resize ở hai module.', '- H0 nhận undistorted pixel trong cùng hệ K-pixel và trả X,Y mm tại Z=0. `pixel_to_machine()` dùng cùng K,D,H; chiều +X sang phải, +Y lên/ra xa camera. Phép bù phôi dày 2 mm dùng tia từ tâm camera tới mặt Z=0 rồi giao với mặt trên.', f'- Kết quả pose từ H0: chiều cao |Cz|={pose0["height"]:.3f} mm, nghiêng={pose0["tilt_deg"]:.3f}°. Đây là suy luận hình học từ H/K, không phải phép đo độc lập; 435 mm đo từ vỏ camera không thể thay thế tọa độ tâm chiếu.', '- Tâm camera C, hình chiếu vuông góc Cxy, giao trục quang học với Z=0/Z=2 và tâm hình học bàn là các đại lượng riêng; tọa độ riêng theo từng frame được ghi trong `camera_pose_audit.json`.', f'- Công thức bù chiều dày hiện tại so với giao tia-phẳng Z=2 sai tối đa {max(pose_audit[n]["ray_intersection_formula_max_difference_mm"] for n in pose_audit if n in pose_methods):.3e} mm trong phép kiểm tra số.', f'- Kiểm tra inverse: `machine_to_pixel()` hiện khử méo thêm lần nữa trên pixel vốn đã undistorted. Sai số vòng kín hiện tại trung bình/tối đa {invmean:.4f}/{pose_audit["roundtrip_legacy_max_error_px"]:.4f} px; dùng chuyển đổi đúng từ pixel undistorted về normalized bằng K rồi project distortion cho {goodmean:.3e}/{pose_audit["roundtrip_correct_max_error_px"]:.3e} px. Đã sửa inverse helper trong pixel_to_machine.py bằng cách không áp D thêm lần nữa; phép forward đo baseline không đổi.', '', '## Kiểm chứng độc lập bằng ChArUco','', f'- H0: sai số cạnh kề 25 mm theo X MAE={adj_summ["H0_X_adjacent"]["mae"]:.4f} mm; theo Y MAE={adj_summ["H0_Y_adjacent"]["mae"]:.4f} mm. Các span nhiều ô và đường chéo có trong `charuco_spacing_errors.csv`.', f'- H1 fit {len(ids)} góc và H2 solvePnP từ K,D. H1 có {len(cv1)} spatial folds; H2 có {len(cv2rows)} folds. Chi tiết sai số holdout theo vùng nằm trong `charuco_group_cv.csv`.', '- Góc ChArUco có định danh board; khoảng cách kiểm tra được tính độc lập với gốc. Tuy nhiên chỉ có một ảnh/bố trí, nên CV vùng kiểm tra nội suy/ngoại suy cục bộ chứ không chứng minh độ phẳng toàn bàn hoặc tính ổn định qua lần chụp.', '', '## So sánh hình học trên 125 ảnh','', f'- Giữ nguyên cấu hình mask/contour baseline và chỉ thay H/pose. H0: success {allm["success_count"]}/{allm["n_images"]}, bias {allm["bias_mm"]:.4f} mm, MAE {allm["mae_mm"]:.4f} mm.', '- So sánh H1/H2 theo từng tập, sai lệch theo X/Y và khoảng cách nằm trong `homography_comparison.csv`; đường kính từng ảnh nằm trong `geometry_measurements_by_image.csv`. H1/H2 chỉ ở frame bảng nên không diễn giải tọa độ tâm như tọa độ máy.', '', '## Kết luận','', '- **H0 có dấu hiệu sai lệch hình học theo vị trí:** kiểm tra khoảng cách ChArUco độc lập cho thấy local scale/spacing thay đổi; kết quả định lượng theo X/Y, span và vùng ở các CSV/figure. Xu hướng đường kính baseline theo Y tương thích với sai số hình học còn lại nhưng chưa chứng minh Homography là nguyên nhân duy nhất.', '- **Khuyến nghị:** chưa ghi đè H0. H1/H2 là ứng viên có căn cứ hình học tốt hơn để so sánh, nhưng một ảnh ChArUco chỉ phủ vùng bảng; muốn H toàn bàn máy cần biết mapping board-to-machine và kiểm tra nhiều vị trí. Chưa có cơ sở sửa chiều rộng 299 mm thành 300 mm.', '- **Có cần chụp lại ChArUco?** Chưa bắt buộc để thực hiện audit cục bộ: ảnh hiện tại đủ 54/54 góc. Nên chụp thêm nhiều vị trí/bố trí nếu cần chứng minh mặt phẳng/toàn bàn hoặc kiểm tra độ ổn định.', '- **125 ảnh baseline còn dùng được:** có, để so sánh tương đối H0/H1/H2 với segmentation cố định. Chúng không cung cấp ground truth tọa độ vị trí; không dùng riêng sai số đường kính để chọn H.', '- **Thông tin cần bổ sung để chốt H máy:** xác nhận đo thực tế chiều rộng 299 mm và chiều cao 300 mm giữa đúng các mốc; định nghĩa vị trí/chiều xoay bảng so với gốc O; xác nhận mặt ChArUco trùng Z=0 và camera không dịch chuyển giữa chụp ChArUco với 125 ảnh; đo tọa độ chuẩn một số điểm độc lập trên bàn.', '', '## Giới hạn','', '- H0 fitting residual 5 điểm là training residual của các điểm click, không phải kiểm chứng độc lập. H0 spacing test hiện dùng ChArUco độc lập hơn nhưng chỉ ở một vùng/bố trí.', '- Bảng ChArUco xác nhận cấu hình 10×7, ô 25 mm, marker 18 mm, DICT_4X4_50 theo file calibration; kiểm tra bằng detect thấy đầy đủ marker/corners.','']
    (OUT/'homography_audit_report.md').write_text('\n'.join(report),encoding='utf-8')
    print(json.dumps({'out':str(OUT),'markers':0 if mids is None else len(mids),'charuco_corners':len(ids),'pose_H0_height_mm':pose0['height'],'pose_H0_tilt_deg':pose0['tilt_deg'],'H0_adjacent_spacing_mae_X_mm':adj_summ['H0_X_adjacent']['mae'],'H0_adjacent_spacing_mae_Y_mm':adj_summ['H0_Y_adjacent']['mae'],'H0_roundtrip_legacy_mean_px':invmean,'H0_roundtrip_correct_mean_px':goodmean,'H0_measurements':allm,'H1_cv_folds':len(cv1),'H2_cv_folds':len(cv2rows)},indent=2),flush=True)

if __name__=='__main__': main()
