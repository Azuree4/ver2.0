#!/usr/bin/env python3
"""Phase 3A–G controlled boundary experiments; research only."""
from __future__ import annotations
import argparse,csv,json,math,time,re
from pathlib import Path
import cv2,numpy as np
import optimize_threshold as opt
from audit_homography import pose_from_h
from vision.boundary.refine import refine,resample_closed

ROOT=Path(__file__).resolve().parent;OUT=ROOT/'ket_qua'/'03_boundary_refinement';RAW=ROOT/'phoi_tron'/'raw';COUT=ROOT/'ket_qua'/'01b_calibration_target_correction';VOUT=ROOT/'ket_qua'/'02b_geometry_validation';P2OUT=ROOT/'ket_qua'/'02b_workpiece_evaluation';BASE=ROOT/'ket_qua'/'01_baseline';NOM=41.9125;THICK=2.
CONFIG=json.loads((ROOT/'configs'/'phase3_boundary.json').read_text(encoding='utf-8'))
BC=CONFIG['boundary'];SEED=CONFIG['random_seed']
GEOMS=('H0_baseline','A_H2','D_H1','D_H2');METHODS=('M0','M1','M2','M3A','M3B','M4','M5')

def rdj(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def writecsv(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True);fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='',encoding='utf-8-sig') as f:w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
def readcsv(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def trans(p,H):return cv2.perspectiveTransform(np.asarray(p,np.float32).reshape(-1,1,2),H).reshape(-1,2)
def metrics(rows):
    good=[r for r in rows if r.get('success') and r.get('diameter_mm') is not None];e=np.asarray([r['signed_error_mm'] for r in good],float);a=np.abs(e)
    return {'n':len(rows),'success':len(good),'failures':len(rows)-len(good),'success_rate_percent':100*len(good)/len(rows) if rows else None,'mean_diameter_mm':float(np.mean([r['diameter_mm'] for r in good])) if good else None,'bias_mm':float(e.mean()) if len(e) else None,'mae_mm':float(a.mean()) if len(e) else None,'rmse_mm':float(np.sqrt(np.mean(e*e))) if len(e) else None,'std_error_ddof1_mm':float(e.std(ddof=1)) if len(e)>1 else None,'median_abs_error_mm':float(np.median(a)) if len(e) else None,'p95_abs_error_mm':float(np.percentile(a,95)) if len(e) else None,'max_abs_error_mm':float(a.max()) if len(e) else None,'fallback_rate_percent':100*np.mean([bool(r.get('fallback')) for r in rows]) if rows else None}
def regression(x,y):
    x=np.asarray(x,float);y=np.asarray(y,float)
    if len(x)<3:return {'pearson_r':None,'slope':None,'r_squared':None}
    b=np.linalg.lstsq(np.column_stack([np.ones(len(x)),x]),y,rcond=None)[0];pred=b[0]+b[1]*x;sst=np.sum((y-y.mean())**2)
    return {'pearson_r':float(np.corrcoef(x,y)[0,1]) if np.std(x)>0 and np.std(y)>0 else None,'slope':float(b[1]),'r_squared':float(1-np.sum((y-pred)**2)/sst) if sst else None}
def raw_from_undist(points,K,D):
    uv=np.asarray(points,np.float32).reshape(-1,1,2);norm=cv2.undistortPoints(uv,K,None).reshape(-1,2);rays=np.column_stack([norm,np.ones(len(norm))]).reshape(-1,1,3);return cv2.projectPoints(rays,np.zeros(3),np.zeros(3),K,D)[0].reshape(-1,2)
def undist_from_raw(points,K,D):return cv2.undistortPoints(np.asarray(points,np.float32).reshape(-1,1,2),K,D,P=K).reshape(-1,2)
def fit_circle(points):
    p=np.asarray(points,np.float32).reshape(-1,2)
    if len(p)<30:return None
    m=opt.ransac_circle(p,tolerance=BC['ransac_tolerance_mm'],iterations=BC['ransac_iterations'])
    if m is None:return None
    c,r,inn=m;res=np.linalg.norm(p[inn]-c,axis=1)-r
    return c,2*float(r),float(np.mean(inn)),float(np.sqrt(np.mean(res*res))),inn
def pose_model(name,K,H):
    if name=='H0_baseline':return pose_from_h(H,K)
    if name=='D_H1':return pose_from_h(H,K)
    key='A' if name=='A_H2' else 'D';d=rdj(VOUT/'camera_poses'/f'{key}.json')['H2_pose'];R=cv2.Rodrigues(np.asarray(d['rvec'],float))[0];t=np.asarray(d['tvec_mm'],float);C=-R.T@t;return {'R':R,'C':C,'axis':R.T[:,2],'height':abs(float(C[2]))}
def plane_z(xy,pose,z=THICK):
    C=np.asarray(pose['C'],float);return C[:2]+(np.asarray(xy,float)-C[:2])*((abs(C[2])-z)/abs(C[2]))
def set_contour_mask(shape,points):
    m=np.zeros(shape,np.uint8);p=np.rint(np.asarray(points).reshape(-1,2)).astype(np.int32)
    if len(p)>=3:cv2.fillPoly(m,[p],255)
    return m
def geometry_prior(points,H,K,D,pose):
    """Image displacement of the same board XY projected at Z=0 and Z=2."""
    xy=trans(points,H);obj0=np.column_stack([xy,np.zeros(len(xy))]);ztop=math.copysign(THICK,float(pose['C'][2]));objt=np.column_stack([xy,np.full(len(xy),ztop)])
    rv=cv2.Rodrigues(pose['R'])[0];tv=-pose['R']@pose['C']
    p0=cv2.projectPoints(obj0,rv,tv,K,D)[0].reshape(-1,2);pt=cv2.projectPoints(objt,rv,tv,K,D)[0].reshape(-1,2)
    return undist_from_raw(pt,K,D)-undist_from_raw(p0,K,D)
def gate(mask,contour,fit):
    if contour is None:return False,0.,0
    ar=cv2.contourArea(contour);per=cv2.arcLength(contour,True);circ=float(4*np.pi*ar/(per*per)) if per else 0.
    cs,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE);cs=sorted(cs,key=cv2.contourArea,reverse=True);sig=sum(cv2.contourArea(c)>=.12*cv2.contourArea(cs[0]) for c in cs) if cs else 0
    ok=bool(sig==1 and circ>.85 and fit is not None and fit[2]>=.50)
    return ok,circ,sig
def edge_summary(result):
    v=result['valid'];d=result['normal_displacement_px'];q=result['confidence'];g=result['gradient_strength'];n=max(1,len(v));
    return {'point_count':int(n),'valid_points':int(v.sum()),'valid_ratio':float(v.mean()),'rejected_ratio':float(1-v.mean()),'ambiguous_ratio':float(result['ambiguous'].mean()),'multi_peak_ratio':float(np.mean(result['gradient_peak_count']>1)),'mean_gradient_peaks':float(np.mean(result['gradient_peak_count'])),'mean_signed_normal_displacement_px':float(np.mean(d[v])) if v.any() else None,'mean_abs_normal_displacement_px':float(np.mean(np.abs(d[v]))) if v.any() else None,'p95_abs_normal_displacement_px':float(np.percentile(np.abs(d[v]),95)) if v.any() else None,'mean_gradient_strength':float(np.mean(g[v])) if v.any() else None,'mean_confidence':float(np.mean(q[v])) if v.any() else None,'mean_erf_r2':float(np.nanmean(result['erf_r2'][v])) if v.any() and np.isfinite(result['erf_r2'][v]).any() else None,'mean_edge_width_sigma_px':float(np.nanmean(result['edge_width_sigma_px'][v])) if v.any() and np.isfinite(result['edge_width_sigma_px'][v]).any() else None}
def ensure_dirs():
    for n in ('configs','baseline_audit','profile_analysis','synthetic_validation','method_comparison','geometry_interaction','representative_images','figures','tests'): (OUT/n).mkdir(parents=True,exist_ok=True)

def main():
    global OUT
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--limit',type=int,default=None,help='Smoke-test first N captures into an isolated temporary output folder');args=ap.parse_args()
    if args.limit:OUT=ROOT/'ket_qua'/'03_boundary_refinement_smoke'
    ensure_dirs();(OUT/'configs'/'phase3_boundary.json').write_text(json.dumps(CONFIG,indent=2),encoding='utf-8')
    cal0=rdj(ROOT/'camera_calibration_KD_reference.json');K0=np.asarray(cal0['camera_matrix'],float);D0=np.asarray(cal0['distortion_coefficients'],float).reshape(-1)
    c1=np.load(COUT/'calibration_measured.npz');K1=c1['camera_matrix'];D1=c1['distortion_coefficients'].reshape(-1)
    H0=np.asarray(rdj(ROOT/'homography_machine.json')['homography_undistorted_pixel_to_machine_mm'],float)
    gm={'H0_baseline':{'K':K0,'D':D0,'H':H0,'pose':pose_model('H0_baseline',K0,H0)}}
    for n in ('A_H2','D_H1','D_H2'):
        if n=='A_H2':K,D=K0,D0;hfile='A_H2.json'
        else:K,D=K1,D1;hfile=f'{n}.json'
        H=np.asarray(rdj(VOUT/'homographies'/hfile)['H_undistorted_pixel_to_local_board_mm'],float)
        gm[n]={'K':K,'D':D,'H':H,'pose':pose_model(n,K,H)}
    # Baseline samples, cached segmentation logic and the exact Phase 2B comparison set.
    conf=rdj(ROOT/'best_vision_config.json')['parameters'];bgraw=cv2.imread(str(RAW/'nen.jpg'));bg0=cv2.undistort(bgraw,K0,D0,None,K0);roi=opt.board_roi(bg0)
    bglab=cv2.cvtColor(bg0,cv2.COLOR_BGR2LAB);bghsv=cv2.cvtColor(bg0,cv2.COLOR_BGR2HSV)
    records=readcsv(P2OUT/'measurements_by_image.csv');base_ref={(r['filename'],r['model']):r for r in records if r['experiment']=='geometry_isolation'}
    paths=sorted([p for p in RAW.iterdir() if re.match(r'^CIR_P\d+_R\d+\.(jpg|jpeg|png|bmp)$',p.name,re.I)])
    if not args.limit and len(paths)!=125:raise RuntimeError(f'Expected 125 workpiece images; found {len(paths)}')
    if args.limit:paths=paths[:args.limit]
    image_rows=[];quality_rows=[];runtime_rows=[];diag=[];profile_summ=[];audit_rows=[];physical_prior_rows=[];representative=set()
    # Preselect center, corners, edges and extreme Phase 2B errors for diagnostics only.
    p2d=[r for r in records if r['experiment']=='geometry_isolation' and r['model']=='D_H2' and r['success']=='True'];representative|={'CIR_P01_R1.jpg','CIR_P05_R1.jpg','CIR_P21_R1.jpg','CIR_P25_R1.jpg','CIR_P13_R1.jpg','CIR_P03_R1.jpg','CIR_P11_R1.jpg','CIR_P15_R1.jpg','CIR_P23_R1.jpg'}
    representative.add(max(p2d,key=lambda r:abs(float(r['signed_error_mm'])))['filename']);representative.add(min(p2d,key=lambda r:abs(float(r['signed_error_mm'])))['filename'])
    # M0 baseline rows are the immutable Phase 2B geometry-isolation observations.
    for model in GEOMS:
        modelkey={'H0_baseline':'H0_baseline','A_H2':'A_H2','D_H1':'D_H1','D_H2':'D_H2'}[model]
        for p in paths:
            r=base_ref.get((p.name,modelkey));
            if r is None:continue
            image_rows.append({'experiment_stage':'stage1_D_H2' if model=='D_H2' else 'stage2_geometry_interaction','model':model,'method':'M0','sigma_px':None,'filename':p.name,'position_id':r['position_id'],'repeat_id':r['repeat_id'],'split':r['split'],'detected':r['detected'],'refinement_success':True,'fallback':False,'success':r['success'],'diameter_mm':float(r['diameter_mm']) if r['diameter_mm'] else None,'signed_error_mm':float(r['signed_error_mm']) if r['signed_error_mm'] else None,'center_x_mm':float(r['center_x_mm']) if r['center_x_mm'] else None,'center_y_mm':float(r['center_y_mm']) if r['center_y_mm'] else None,'inlier_ratio':float(r['ransac_inlier_ratio']) if r['ransac_inlier_ratio'] else None,'circle_fit_rmse_mm':float(r['fitting_rmse_mm']) if r['fitting_rmse_mm'] else None,'runtime_ms':None,'reference':'Phase2B immutable geometry-isolation M0'})
    for ii,path in enumerate(paths):
        match=re.match(r'CIR_P(\d+)_R(\d+)',path.stem,re.I);pos,rep=int(match.group(1)),int(match.group(2));tstart=time.perf_counter()
        raw=cv2.imread(str(path),cv2.IMREAD_COLOR)
        if raw is None:raise OSError(f'Unreadable image {path}')
        sample=opt.prep_sample(path,pos,bg0,K0,D0,K0,roi);sample['bg_lab']=bglab;sample['bg_hsv']=bghsv
        mask0=opt.candidate_mask(conf,sample);cs,_=cv2.findContours(mask0,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE);cs=sorted(cs,key=cv2.contourArea,reverse=True);cont=cs[0] if cs else None
        if cont is None:continue
        p0=cont.reshape(-1,2).astype(np.float32);rawpts=raw_from_undist(p0,K0,D0)
        # Document initial topology and the effects of the fixed morphology stage.
        hsv=sample['hsv'].astype(np.int16);hsvbg=sample['bg_hsv'].astype(np.int16);delta=np.abs(hsv-hsvbg).astype(np.float32);delta[:,:,0]=np.minimum(delta[:,:,0],180-delta[:,:,0])*2;scalar=np.rint(np.sum(delta*np.asarray(conf['weights'],np.float32),axis=2)).clip(0,255).astype(np.uint8);scalar=cv2.GaussianBlur(scalar,(conf['blur'],conf['blur']),0);thr=opt.threshold_otsu(scalar[roi>0]);premask=np.where(scalar>thr,255,0).astype(np.uint8);premask=cv2.bitwise_and(premask,roi);pre_n,pre_lab,pre_stats,pre_cent=cv2.connectedComponentsWithStats(premask);tree,_=cv2.findContours(mask0,cv2.RETR_TREE,cv2.CHAIN_APPROX_NONE);holecount=max(0,len(tree)-len(cs))
        audit_rows.append({'filename':path.name,'position_id':f'P{pos:02d}','repeat_id':f'R{rep}','split':('development' if pos in opt.SAMPLE_POSITIONS and rep==1 else 'repeat_seen_positions' if pos in opt.SAMPLE_POSITIONS else 'holdout_unseen_positions'),'raw_resolution':'1920x1080','undistorted_resolution':f'{sample["image"].shape[1]}x{sample["image"].shape[0]}','processing_space':'K0-undistorted pixel frame','contour_dtype':str(cont.dtype),'contour_chain':'CHAIN_APPROX_NONE','contour_retrieval':'RETR_EXTERNAL','contour_points':len(p0),'mask_area_pre_morph_px':int(np.count_nonzero(premask)),'mask_area_post_morph_px':int(np.count_nonzero(mask0)),'morphology_kernel':conf['morph'],'components_pre_morph':int(pre_n-1),'components_post_morph':len(cs),'hole_components_topology_audit':holecount,'contour_area_px':float(cv2.contourArea(cont)),'contour_perimeter_px':float(cv2.arcLength(cont,True)),'repeated_image_resampling_for_baseline':False,'integer_quantization_in_baseline_contour':True,'contour_subpixel_in_baseline':False,'segmentation_threshold':float(thr),'initial_mask_bbox_xywh':json.dumps(cv2.boundingRect(cont))})
        if path.name in representative:
            ov=sample['image'].copy();cv2.drawContours(ov,[cont],-1,(0,220,255),1,cv2.LINE_AA);cv2.imwrite(str(OUT/'representative_images'/f'{path.stem}_raw.png'),raw);cv2.imwrite(str(OUT/'representative_images'/f'{path.stem}_M0_initial_contour_overlay.png'),ov);cv2.imwrite(str(OUT/'representative_images'/f'{path.stem}_M0_mask.png'),mask0)
            x,y=map(int,np.rint(p0[len(p0)//4]));rr=18;patch=sample['image'][max(0,y-rr):y+rr+1,max(0,x-rr):x+rr+1];cv2.imwrite(str(OUT/'representative_images'/f'{path.stem}_M0_zoom12x_nearest.png'),cv2.resize(patch,None,fx=12,fy=12,interpolation=cv2.INTER_NEAREST))
        # M1 masks: Gaussian-filter foreground and static background symmetrically before the unchanged segmentation.
        sigma_masks={}
        for sig in BC['sigma_values_px']:
            bgblur=cv2.GaussianBlur(bg0,(0,0),sig);imgblur=cv2.GaussianBlur(sample['image'],(0,0),sig);ss=dict(sample);ss['image']=imgblur;ss['lab']=cv2.cvtColor(imgblur,cv2.COLOR_BGR2LAB);ss['hsv']=cv2.cvtColor(imgblur,cv2.COLOR_BGR2HSV);ss['bg_lab']=cv2.cvtColor(bgblur,cv2.COLOR_BGR2LAB);ss['bg_hsv']=cv2.cvtColor(bgblur,cv2.COLOR_BGR2HSV)
            sigma_masks[sig]=opt.candidate_mask(conf,ss)
        for model,m in gm.items():
            K,D,H,pose=m['K'],m['D'],m['H'],m['pose'];img=cv2.undistort(raw,K,D,None,K);gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
            # Baseline contour is warped only by camera undistortion; no area resampling or integer coercion enters output.
            pts=undist_from_raw(rawpts,K,D);bmask=set_contour_mask(mask0.shape,pts);cs2,_=cv2.findContours(bmask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE);init=cs2[0] if cs2 else None
            # M1 variants on Stage 1, fixed sigma=0.8 px for geometry interaction.
            sigmas=BC['sigma_values_px'] if model=='D_H2' else [0.8]
            for sig in sigmas:
                t0=time.perf_counter();mmask=sigma_masks[sig];mcs,_=cv2.findContours(mmask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE);mcs=sorted(mcs,key=cv2.contourArea,reverse=True);mc=mcs[0] if mcs else None
                if mc is not None:
                    mr=undist_from_raw(raw_from_undist(mc.reshape(-1,2),K0,D0),K,D);fit=fit_circle(plane_z(trans(mr,H),pose));ok,circ,nsig=gate(mmask,mc,fit)
                    rec={'experiment_stage':'stage1_D_H2' if model=='D_H2' else 'stage2_geometry_interaction','model':model,'method':f'M1_sigma_{sig:g}' if model=='D_H2' else 'M1','sigma_px':sig,'filename':path.name,'position_id':f'P{pos:02d}','repeat_id':f'R{rep}','split':('development' if pos in opt.SAMPLE_POSITIONS and rep==1 else 'repeat_seen_positions' if pos in opt.SAMPLE_POSITIONS else 'holdout_unseen_positions'),'detected':True,'refinement_success':True,'fallback':False,'success':ok,'diameter_mm':float(fit[1]) if fit else None,'signed_error_mm':float(fit[1]-NOM) if fit else None,'center_x_mm':float(fit[0][0]) if fit else None,'center_y_mm':float(fit[0][1]) if fit else None,'inlier_ratio':fit[2] if fit else None,'circle_fit_rmse_mm':fit[3] if fit else None,'runtime_ms':(time.perf_counter()-t0)*1000}
                    image_rows.append(rec)
                runtime_rows.append({'filename':path.name,'position_id':f'P{pos:02d}','repeat_id':f'R{rep}','model':model,'method':'M1','sigma_px':sig,'runtime_ms':(time.perf_counter()-t0)*1000})
            for method in ('M2','M3A','M3B','M4','M5'):
                if init is None:continue
                cp=init.reshape(-1,2).astype(np.float32);pred=geometry_prior(cp,H,K,D,pose) if method=='M4' else None
                if method=='M4' and pred is not None:physical_prior_rows.append({'model':model,'filename':path.name,'position_id':f'P{pos:02d}','predicted_shift_median_px':float(np.median(np.linalg.norm(pred,axis=1))),'predicted_shift_p95_px':float(np.percentile(np.linalg.norm(pred,axis=1),95)),'predicted_shift_max_px':float(np.max(np.linalg.norm(pred,axis=1))),'top_surface_z_pose_mm':math.copysign(THICK,float(pose['C'][2])),'camera_center_z_pose_mm':float(pose['C'][2]),'source':'pinhole projection using frozen K,D,H/PnP; soft prior only'})
                t0=time.perf_counter();res=refine(cp,gray,bmask,BC,method,pred);eref=(time.perf_counter()-t0)*1000
                valid=res['valid'];coverage=float(valid.mean());fallback=coverage<BC['minimum_valid_ratio'];used=res['initial_points'] if fallback else res['refined_points'][valid]
                # Transform only the refined contour points; fit remains the same RANSAC circle model and gates.
                mm=plane_z(trans(used,H),pose);fit=fit_circle(mm);ok,circ,nsig=gate(bmask,init,fit)
                rec={'experiment_stage':'stage1_D_H2' if model=='D_H2' else 'stage2_geometry_interaction','model':model,'method':method,'sigma_px':None,'filename':path.name,'position_id':f'P{pos:02d}','repeat_id':f'R{rep}','split':('development' if pos in opt.SAMPLE_POSITIONS and rep==1 else 'repeat_seen_positions' if pos in opt.SAMPLE_POSITIONS else 'holdout_unseen_positions'),'detected':True,'refinement_success':not fallback,'fallback':fallback,'success':ok,'diameter_mm':float(fit[1]) if fit else None,'signed_error_mm':float(fit[1]-NOM) if fit else None,'center_x_mm':float(fit[0][0]) if fit else None,'center_y_mm':float(fit[0][1]) if fit else None,'inlier_ratio':fit[2] if fit else None,'circle_fit_rmse_mm':fit[3] if fit else None,'runtime_ms':eref,'used_points':int(len(used))}
                image_rows.append(rec);qrow={'experiment_stage':rec['experiment_stage'],'model':model,'method':method,'filename':path.name,'position_id':rec['position_id'],'repeat_id':rec['repeat_id'],**edge_summary(res),'boundary_coverage_ratio':coverage,'fallback':fallback,'boundary_roughness_rms_px':float(np.sqrt(np.mean(np.diff(res['normal_displacement_px'][valid],n=1)**2))) if valid.sum()>2 else None,'corner_preservation_mean_frame_confidence':float(np.mean(res['frame_confidence']))};quality_rows.append(qrow);runtime_rows.append({'filename':path.name,'position_id':rec['position_id'],'repeat_id':rec['repeat_id'],'model':model,'method':method,'sigma_px':None,'runtime_ms':eref})
                if path.name in representative and model in ('D_H2','H0_baseline') and rep==1:
                    diag.append({'path':path,'model':model,'method':method,'image':img,'mask':bmask,'initial':res['initial_points'],'result':res})
                    if model=='D_H2' and method in ('M2','M3A','M3B','M4'):
                        pixrows=np.flatnonzero(res['valid']);
                        for jj in pixrows[::max(1,len(pixrows)//12)][:16]:
                            profile_summ.append({'filename':path.name,'position_id':rec['position_id'],'method':method,'sample_index':int(jj),'initial_x_px':float(res['initial_points'][jj,0]),'initial_y_px':float(res['initial_points'][jj,1]),'normal_x':float(res['normal'][jj,0]),'normal_y':float(res['normal'][jj,1]),'displacement_px':float(res['normal_displacement_px'][jj]),'confidence':float(res['confidence'][jj]),'ambiguous':bool(res['ambiguous'][jj]),'t_samples_px':json.dumps(res['profiles_t'].tolist()),'gray_profile':json.dumps(res['profiles'][jj,:,0].tolist()),'gradient_strength':float(res['gradient_strength'][jj]),'erf_r2':float(res['erf_r2'][jj]) if np.isfinite(res['erf_r2'][jj]) else None})
        if ii%25==0:print(f'processed {ii+1}/{len(paths)} images',flush=True)
    writecsv(OUT/'measurements_by_image.csv',image_rows);writecsv(OUT/'baseline_audit'/'contour_audit.csv',audit_rows);writecsv(OUT/'boundary_quality.csv',quality_rows);writecsv(OUT/'profile_analysis'/'profile_statistics.csv',profile_summ);writecsv(OUT/'runtime_comparison.csv',runtime_rows);writecsv(OUT/'geometry_interaction'/'sidewall_projection_prior.csv',physical_prior_rows)
    # Per-position and model aggregates; all attempted images, including failures, stay in the source table.
    summaries=[];positions=[];spatial=[]
    for key in sorted({(r['experiment_stage'],r['model'],r['method'],r.get('sigma_px')) for r in image_rows},key=str):
        stage,model,method,sigma=key;rs=[r for r in image_rows if (r['experiment_stage'],r['model'],r['method'],r.get('sigma_px'))==key]
        for splitname in ('all_125','development','repeat_seen_positions','holdout_unseen_positions'):
            sr=rs if splitname=='all_125' else [r for r in rs if r['split']==splitname];summaries.append({'experiment_stage':stage,'model':model,'method':method,'sigma_px':sigma,'split':splitname,**metrics(sr)})
        for p in range(1,26):
            q=[r for r in rs if r['position_id']==f'P{p:02d}'];good=[r for r in q if r['success'] and r['diameter_mm'] is not None];err=np.array([r['signed_error_mm'] for r in good],float);positions.append({'experiment_stage':stage,'model':model,'method':method,'sigma_px':sigma,'position_id':f'P{p:02d}','n':len(q),'success':len(good),'mean_diameter_mm':float(np.mean([r['diameter_mm'] for r in good])) if good else None,'bias_mm':float(err.mean()) if len(err) else None,'mae_mm':float(np.mean(np.abs(err))) if len(err) else None,'repeatability_diameter_sd_mm':float(np.std([r['diameter_mm'] for r in good],ddof=1)) if len(good)>1 else None,'repeatability_center_x_sd_mm':float(np.std([r['center_x_mm'] for r in good],ddof=1)) if len(good)>1 else None,'repeatability_center_y_sd_mm':float(np.std([r['center_y_mm'] for r in good],ddof=1)) if len(good)>1 else None})
        good=[r for r in rs if r['success'] and r['diameter_mm'] is not None]
        # Fixed position coordinates come from Phase 2B H0 baseline; identical coordinate reference for all methods.
        ref={r['filename']:r for r in records if r['experiment']=='geometry_isolation' and r['model']=='P1_H0_baseline_saved'}
        for fac,keyx in [('baseline_machine_x_mm','center_x_mm'),('baseline_machine_y_mm','center_y_mm'),('baseline_machine_radial_mm','radial_distance_mm')]:
            xx=[float(ref[r['filename']][keyx]) for r in good if r['filename'] in ref];ee=[r['signed_error_mm'] for r in good if r['filename'] in ref];spatial.append({'experiment_stage':stage,'model':model,'method':method,'sigma_px':sigma,'factor':fac,**regression(xx,ee)})
    writecsv(OUT/'method_comparison.csv',summaries);writecsv(OUT/'measurements_by_position.csv',positions);writecsv(OUT/'spatial_regression.csv',spatial)
    # Representative image diagnostics: no synthetic smoothing is used as geometric evidence.
    saved=set()
    for q in diag:
        path=q['path'];model=q['model'];method=q['method']
        if model=='H0_baseline' and path.name not in ('CIR_P13_R1.jpg',max(p2d,key=lambda r:abs(float(r['signed_error_mm'])))['filename']):continue
        key=f'{path.stem}_{model}_{method}'
        if key in saved:continue
        saved.add(key);im=q['image'].copy();res=q['result'];p=res['initial_points'];r=res['refined_points'];v=res['valid']
        if len(p)>2:cv2.polylines(im,[np.rint(p).astype(np.int32)],True,(255,180,0),1,cv2.LINE_AA)
        for j in range(len(p)):
            col=(0,220,0) if v[j] else (0,0,255);cv2.circle(im,tuple(np.rint(r[j]).astype(int)),1,col,-1,cv2.LINE_AA)
        take=np.linspace(0,len(p)-1,min(28,len(p)),dtype=int)
        for j in take:
            end=np.rint(p[j]+12*res['normal'][j]).astype(int);cv2.arrowedLine(im,tuple(np.rint(p[j]).astype(int)),tuple(end), (255,0,255),1,cv2.LINE_AA,tipLength=.25)
        cv2.putText(im,f'{model}/{method}: green accepted, red rejected; normal arrows x1',(20,32),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),2,cv2.LINE_AA)
        cv2.imwrite(str(OUT/'representative_images'/f'{key}_overlay.png'),im);cv2.imwrite(str(OUT/'representative_images'/f'{path.stem}_Kundistorted.png'),q['image']);cv2.imwrite(str(OUT/'representative_images'/f'{path.stem}_mask.png'),q['mask'])
        if len(take):
            j=int(take[len(take)//2]);x,y=np.rint(p[j]).astype(int);rad=18;patch=im[max(0,y-rad):min(im.shape[0],y+rad+1),max(0,x-rad):min(im.shape[1],x+rad+1)];zoom=cv2.resize(patch,None,fx=12,fy=12,interpolation=cv2.INTER_NEAREST);cv2.imwrite(str(OUT/'representative_images'/f'{key}_zoom12x_nearest.png'),zoom)
    # Profile figures retain raw sampled values and mark selected locations.
    import matplotlib.pyplot as plt
    for rec in profile_summ[:32]:
        t=np.asarray(json.loads(rec['t_samples_px']));y=np.asarray(json.loads(rec['gray_profile']));fig,ax=plt.subplots(figsize=(6,3));ax.plot(t,y,color='#344054');ax.axvline(rec['displacement_px'],color='#d92d20',label='selected edge');ax.axvline(0,color='#1570ef',ls='--',label='initial contour');ax.set_xlabel('Normal distance (px; positive outward)');ax.set_ylabel('Gray intensity');ax.set_title(f"{rec['filename']} {rec['method']} confidence={rec['confidence']:.2f} ambiguous={rec['ambiguous']}");ax.legend();fig.tight_layout();fig.savefig(OUT/'profile_analysis'/f"{Path(rec['filename']).stem}_{rec['method']}_{rec['sample_index']}.png",dpi=150);plt.close(fig)
    print(json.dumps({'images':len(paths),'measurement_rows':len(image_rows),'boundary_quality_rows':len(quality_rows),'profiles':len(profile_summ),'models':list(GEOMS),'out':str(OUT)},indent=2),flush=True)

if __name__=='__main__':main()
