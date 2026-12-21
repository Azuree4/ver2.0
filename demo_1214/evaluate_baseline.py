#!/usr/bin/env python3
"""Run the locked vision baseline on the complete demo_1214 dataset."""
from __future__ import annotations

import argparse, csv, hashlib, json, math, re, sys, time, zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import cv2
import numpy as np
import optimize_threshold as opt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "ket_qua" / "01_baseline"
RAW = ROOT / "phoi_tron" / "raw"
NOMINAL = 41.9125
SEED = 20261214
DEV = {1,3,5,6,8,10,11,13,15,16,18,20,21,23,25}
HOLD = {2,4,7,9,12,14,17,19,22,24}
RE = re.compile(r"^CIR_P(\d{2})_R([1-5])\.(jpg|jpeg|png|bmp)$", re.I)
FIELDS = ["filename","position_id","repeat_id","split","detected","success","failure_reason","otsu_threshold","center_u_px","center_v_px","center_x_mm","center_y_mm","diameter_mm","signed_error_mm","absolute_error_mm","relative_error_percent","circularity","contour_area_px","contour_point_count","significant_contours","ransac_inlier_ratio","fitting_rmse_mm","processing_time_ms","quality_flag","distance_to_principal_point_px","distance_to_optical_axis_foot_mm","distance_to_machine_center_mm","image_brightness","local_background_brightness"]

def write_csv(path, rows, fields=None):
    if fields is None: fields = list(dict.fromkeys(k for row in rows for k in row)) if rows else []
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w=csv.DictWriter(f, fieldnames=fields, extrasaction='ignore'); w.writeheader(); w.writerows(rows)

def get_split(p,r):
    return 'development' if p in DEV and r==1 else ('repeat_seen_positions' if p in DEV else 'holdout_unseen_positions')

def percentile(a, q): return float(np.percentile(np.asarray(a,float),q)) if len(a) else None
def metrics(rows):
    valid=[x for x in rows if x['success'] and x['diameter_mm'] is not None]
    err=np.array([x['signed_error_mm'] for x in valid],float)
    ae=np.abs(err)
    return {'sample_count':len(rows),'success_count':len(valid),'success_rate_percent':100*len(valid)/len(rows) if rows else None,
      'bias_mm':float(err.mean()) if len(err) else None,'mae_mm':float(ae.mean()) if len(err) else None,
      'rmse_mm':float(np.sqrt(np.mean(err**2))) if len(err) else None,'standard_deviation_mm':float(err.std(ddof=1)) if len(err)>1 else None,
      'median_absolute_error_mm':float(np.median(ae)) if len(err) else None,'p95_absolute_error_mm':percentile(ae,95),'maximum_absolute_error_mm':float(ae.max()) if len(err) else None}

def rankdata(a):
    a=np.asarray(a); order=np.argsort(a,kind='mergesort'); ranks=np.empty(len(a),float); i=0
    while i<len(a):
        j=i+1
        while j<len(a) and a[order[j]]==a[order[i]]: j+=1
        ranks[order[i:j]]=(i+j-1)/2+1; i=j
    return ranks
def fit(y, X):
    X=np.column_stack([np.ones(len(y)),np.asarray(X,float)]); b,*_=np.linalg.lstsq(X,y,rcond=None); pred=X@b
    sse=float(np.sum((y-pred)**2)); sst=float(np.sum((y-y.mean())**2)); dof=max(1,len(y)-X.shape[1])
    return b,pred,1-sse/sst if sst else 0.,math.sqrt(sse/dof),sse
def corr(a,b):
    return float(np.corrcoef(a,b)[0,1]) if np.std(a)>0 and np.std(b)>0 else None

def create_xlsx(path, sheets):
    # Minimal Office Open XML workbook, no third party dependency.
    def col(n):
        s=''
        while n: n,r=divmod(n-1,26); s=chr(65+r)+s
        return s
    files={}
    files['[Content_Types].xml']='''<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'''+''.join(f'<Override PartName="/xl/worksheets/sheet{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>' for i in range(1,len(sheets)+1))+'''</Types>'''
    files['_rels/.rels']='''<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/></Relationships>'''
    files['xl/workbook.xml']='''<?xml version="1.0" encoding="UTF-8"?><workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>'''+''.join(f'<sheet name="{escape(name[:31])}" sheetId="{i}" r:id="rId{i}"/>' for i,(name,_) in enumerate(sheets.items(),1))+'''</sheets></workbook>'''
    files['xl/_rels/workbook.xml.rels']='''<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'''+''.join(f'<Relationship Id="rId{i}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet{i}.xml"/>' for i in range(1,len(sheets)+1))+'''</Relationships>'''
    for si,(name,rows) in enumerate(sheets.items(),1):
        data=[]
        for ri,row in enumerate(rows,1):
            vals=list(row) if not isinstance(row,dict) else list(row.values())
            cells=[]
            for ci,v in enumerate(vals,1):
                ref=f'{col(ci)}{ri}'
                if v is None: continue
                if isinstance(v,(int,float,bool)) and not isinstance(v,str):
                    value=int(v) if isinstance(v,bool) else v
                    cells.append(f'<c r="{ref}"><v>{value}</v></c>')
                else: cells.append(f'<c r="{ref}" t="inlineStr"><is><t>{escape(str(v))}</t></is></c>')
            data.append(f'<row r="{ri}">'+''.join(cells)+'</row>')
        files[f'xl/worksheets/sheet{si}.xml']='''<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'''+''.join(data)+'''</sheetData></worksheet>'''
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
        for n,c in files.items(): z.writestr(n,c)

def chart(path, title, x, y, xlabel, ylabel):
    W,H=1000,650; img=np.full((H,W,3),255,np.uint8); left,right,top,bottom=100,40,80,90
    cv2.putText(img,title,(40,40),cv2.FONT_HERSHEY_SIMPLEX,.75,(20,20,20),2,cv2.LINE_AA)
    x=np.asarray(x,float); y=np.asarray(y,float); good=np.isfinite(x)&np.isfinite(y); x=x[good]; y=y[good]
    if len(x)<2: cv2.imwrite(str(path),img); return
    xmin,xmax=x.min(),x.max(); ymin,ymax=y.min(),y.max(); dx=max(xmax-xmin,1e-9); dy=max(ymax-ymin,1e-9); ymin-=.12*dy; ymax+=.12*dy
    cv2.rectangle(img,(left,top),(W-right,H-bottom),(30,30,30),1)
    for a,b in zip(x,y):
        u=int(left+(a-xmin)/dx*(W-left-right)); v=int(H-bottom-(b-ymin)/(ymax-ymin)*(H-top-bottom)); cv2.circle(img,(u,v),5,(190,80,20),-1,cv2.LINE_AA)
    slope,inter=np.polyfit(x,y,1); xx=np.array([xmin,xmax]); yy=inter+slope*xx
    pts=[(int(left+(a-xmin)/dx*(W-left-right)),int(H-bottom-(b-ymin)/(ymax-ymin)*(H-top-bottom))) for a,b in zip(xx,yy)]; cv2.line(img,pts[0],pts[1],(20,20,220),2,cv2.LINE_AA)
    cv2.putText(img,xlabel,(W//2,H-25),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,0,0),1,cv2.LINE_AA); cv2.putText(img,ylabel,(8,top+5),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,0),1,cv2.LINE_AA); cv2.imwrite(str(path),img)

def main():
    global OUT
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output-dir',type=Path,default=OUT,help='Write outputs here (defaults to ket_qua/01_baseline)')
    OUT=ap.parse_args().output_dir.resolve()
    np.random.seed(SEED); OUT.mkdir(parents=True,exist_ok=True); (OUT/'figures').mkdir(exist_ok=True); (OUT/'overlays').mkdir(exist_ok=True)
    conf=json.loads((ROOT/'best_vision_config.json').read_text(encoding='utf-8-sig')); (OUT/'baseline_config.json').write_text(json.dumps(conf,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    paths={}; audit=[]
    for p in RAW.iterdir():
        m=RE.match(p.name)
        if m: paths[(int(m.group(1)),int(m.group(2)))]=p
    expected={(p,r) for p in range(1,26) for r in range(1,6)}
    missing=expected-set(paths); duplicates=[]
    hashes={}; dims={}; sharp=[]; bright=[]; rows=[]
    calib=opt.load_json(ROOT/'camera_calibration_KD_reference.json'); K=np.asarray(opt.get_first(calib,'K','camera_matrix'),float); D=np.asarray(opt.get_first(calib,'dist','distortion_coefficients'),float).reshape(-1); nk=np.asarray(calib.get('new_K',calib.get('new_camera_matrix',K)),float); Hm=opt.resolve_homography(calib,ROOT/'homography_machine.json'); hcam,oxy,tilt=opt.camera_pose_from_h(Hm,nk)
    bg0=cv2.imread(str(RAW/'nen.jpg')); bg=cv2.undistort(bg0,K,D,None,nk); roi=opt.board_roi(bg); bggray=cv2.cvtColor(bg,cv2.COLOR_BGR2GRAY); bg_lab=cv2.cvtColor(bg,cv2.COLOR_BGR2LAB); bg_hsv=cv2.cvtColor(bg,cv2.COLOR_BGR2HSV)
    invH=np.linalg.inv(Hm); optpx=(nk[0,2],nk[1,2]); board_center=np.array([149.5,150.0]);
    # Intersect the calibrated camera optical axis with the workpiece top plane Z=2 mm.
    B=np.linalg.inv(nk)@np.linalg.inv(Hm); scale=2.0/(np.linalg.norm(B[:,0])+np.linalg.norm(B[:,1])); r1,r2,t=B[:,0]*scale,B[:,1]*scale,B[:,2]*scale; Rcam=np.column_stack([r1,r2,np.cross(r1,r2)]); uu,_,vv=np.linalg.svd(Rcam); Rcam=uu@np.diag([1.,1.,np.linalg.det(uu@vv)])@vv; Ccam=-Rcam.T@t; axis=Rcam.T[:,2]; optical_surface_xy=Ccam[:2]+((opt.DELTA_Z_MM-Ccam[2])/axis[2])*axis[:2]
    for p,r in sorted(expected):
        file=paths.get((p,r)); rec={'filename':file.name if file else f'CIR_P{p:02d}_R{r}.jpg','position_id':f'P{p:02d}','repeat_id':f'R{r}','split':get_split(p,r),'exists':bool(file),'readable':False,'width':None,'height':None,'sha256':None,'duplicate_hash':False,'blur_laplacian_variance':None,'mean_brightness':None,'exposure_proxy':None,'issue':''}
        if file:
            raw=cv2.imread(str(file));
            if raw is not None:
                rec.update(readable=True,width=raw.shape[1],height=raw.shape[0]); digest=hashlib.sha256(file.read_bytes()).hexdigest(); rec['sha256']=digest; rec['duplicate_hash']=digest in hashes; hashes[digest]=file.name
                gray=cv2.cvtColor(raw,cv2.COLOR_BGR2GRAY); rec['blur_laplacian_variance']=float(cv2.Laplacian(gray,cv2.CV_64F).var()); rec['mean_brightness']=float(gray.mean()); rec['exposure_proxy']=float(np.mean((gray<5)|(gray>250))); dims.setdefault(raw.shape,[]).append(file.name); sharp.append(rec['blur_laplacian_variance']); bright.append(rec['mean_brightness'])
                if raw.shape[:2]!=bg.shape[:2]: rec['issue']='wrong_image_size'
            else: rec['issue']='unreadable_image'
        else: rec['issue']='missing_image'
        audit.append(rec)
    image_shapes=list(dims); shape_ok=bg.shape[:2]
    for (p,r),file in sorted(paths.items()):
        raw=cv2.imread(str(file)); start=time.perf_counter(); split=get_split(p,r)
        base={k:None for k in FIELDS}; base.update(filename=file.name,position_id=f'P{p:02d}',repeat_id=f'R{r}',split=split,detected=False,success=False,failure_reason='',quality_flag='')
        if raw is None or raw.shape[:2]!=shape_ok:
            base['failure_reason']='unreadable_image' if raw is None else 'wrong_image_size'; base['quality_flag']='audit_error'; base['processing_time_ms']=(time.perf_counter()-start)*1000; rows.append(base); continue
        sample=opt.prep_sample(file,p,bg,K,D,nk,roi); gray=cv2.cvtColor(sample['image'],cv2.COLOR_BGR2GRAY); candidate=conf['parameters']; mask=opt.candidate_mask(candidate,sample)
        det=opt.detect(mask,sample,Hm,hcam,oxy,p,file); contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); contours=sorted(contours,key=cv2.contourArea,reverse=True); c=contours[0] if contours else None
        otsu=opt.threshold_otsu(cv2.GaussianBlur(np.rint(np.sum(np.abs(sample['hsv'].astype(np.int16)-sample['bg_hsv'].astype(np.int16)).astype(np.float32)*np.array(candidate['weights'],np.float32),axis=2)).clip(0,255).astype(np.uint8),(candidate['blur'],candidate['blur']),0)[roi>0])
        d=det.diameter_mm; cx,cy=det.center_mm if det.center_mm else (None,None); err=d-NOMINAL if d is not None else None
        u=v=None
        if c is not None:
            center=np.array([[c.reshape(-1,2).mean(axis=0)]],np.float32); u,v=map(float,center.reshape(2));
        centerxy=np.array([cx,cy]) if cx is not None else None
        dpix=float(np.hypot(u-optpx[0],v-optpx[1])) if u is not None else None; doaxis=float(np.linalg.norm(centerxy-optical_surface_xy)) if centerxy is not None else None; dboard=float(np.linalg.norm(centerxy-board_center)) if centerxy is not None else None
        residual=None
        if c is not None and det.center_mm and d is not None:
            pix=c.reshape(-1,2).astype(np.float32); bed=cv2.perspectiveTransform(pix.reshape(-1,1,2),Hm).reshape(-1,2); part=np.array(oxy)+(bed-np.array(oxy))*((hcam-opt.DELTA_Z_MM)/hcam); radial=np.linalg.norm(part-np.array(det.center_mm),axis=1); residual=float(np.sqrt(np.mean((radial-d/2)**2)))
        brightval=float(gray.mean());
        if u is not None:
            x0=max(0,int(u)-40); x1=min(bggray.shape[1],int(u)+41); y0=max(0,int(v)-40); y1=min(bggray.shape[0],int(v)+41); bgpatch=bggray[y0:y1,x0:x1]; localbg=float(bgpatch.mean()) if bgpatch.size else None
        else: localbg=None
        base.update(detected=bool(c is not None),success=bool(det.success),failure_reason='' if det.success else ('no_contour' if c is None else 'quality_gate_or_circle_fit'),otsu_threshold=otsu,center_u_px=u,center_v_px=v,center_x_mm=cx,center_y_mm=cy,diameter_mm=d,signed_error_mm=err,absolute_error_mm=abs(err) if err is not None else None,relative_error_percent=100*err/NOMINAL if err is not None else None,circularity=det.circularity,contour_area_px=float(cv2.contourArea(c)) if c is not None else None,contour_point_count=int(len(c)) if c is not None else None,significant_contours=det.significant_contours,ransac_inlier_ratio=det.inlier_fraction,fitting_rmse_mm=residual,processing_time_ms=(time.perf_counter()-start)*1000,quality_flag='pass' if det.success else 'failed',distance_to_principal_point_px=dpix,distance_to_optical_axis_foot_mm=doaxis,distance_to_machine_center_mm=dboard,image_brightness=brightval,local_background_brightness=localbg)
        cv2.drawContours(det.overlay,[c],-1,(0,255,0),2) if c is not None else None
        cv2.imwrite(str(OUT/'overlays'/file.name),det.overlay); rows.append(base)
    write_csv(OUT/'dataset_audit.csv',audit); write_csv(OUT/'split_manifest.csv',[{'filename':r['filename'],'position_id':r['position_id'],'repeat_id':r['repeat_id'],'split':r['split']} for r in rows]); write_csv(OUT/'measurements_125.csv',rows,FIELDS)
    with (ROOT/'optimization_results.csv').open(encoding='utf-8-sig',newline='') as f: old={r['image']:r for r in csv.DictReader(f)}
    rep=[]
    for x in rows:
        if x['split']=='development':
            o=old.get(x['filename']); oldd=float(o['diameter_mm']) if o and o['diameter_mm'] else None; delta=x['diameter_mm']-oldd if oldd is not None and x['diameter_mm'] is not None else None
            rep.append({'filename':x['filename'],'old_diameter_mm':oldd,'new_diameter_mm':x['diameter_mm'],'diameter_difference_mm':delta,'old_success':o.get('success') if o else None,'new_success':x['success'],'old_center_x_mm':float(o['center_x_mm']) if o and o['center_x_mm'] else None,'new_center_x_mm':x['center_x_mm'],'old_center_y_mm':float(o['center_y_mm']) if o and o['center_y_mm'] else None,'new_center_y_mm':x['center_y_mm'],'status':'match' if delta is not None and abs(delta)<1e-8 and bool(o['success'])==x['success'] else 'difference_or_missing'})
    write_csv(OUT/'reproducibility_check.csv',rep)
    positions=[]
    for p in range(1,26):
        group=[x for x in rows if x['position_id']==f'P{p:02d}']; ok=[x for x in group if x['success'] and x['diameter_mm'] is not None]; dia=np.array([x['diameter_mm'] for x in ok],float); xs=np.array([x['center_x_mm'] for x in ok],float); ys=np.array([x['center_y_mm'] for x in ok],float); errs=np.array([x['signed_error_mm'] for x in ok],float)
        positions.append({'position_id':f'P{p:02d}','row_from_bottom':(p-1)//5+1,'column_from_left':(p-1)%5+1,'sample_count':len(group),'success_count':len(ok),'success_rate_percent':100*len(ok)/len(group),'diameter_mean_mm':float(dia.mean()) if len(dia) else None,'diameter_std_ddof1_mm':float(dia.std(ddof=1)) if len(dia)>1 else None,'diameter_min_mm':float(dia.min()) if len(dia) else None,'diameter_max_mm':float(dia.max()) if len(dia) else None,'diameter_range_mm':float(np.ptp(dia)) if len(dia) else None,'bias_mm':float(errs.mean()) if len(errs) else None,'mae_mm':float(np.abs(errs).mean()) if len(errs) else None,'rmse_mm':float(np.sqrt(np.mean(errs**2))) if len(errs) else None,'center_x_mean_mm':float(xs.mean()) if len(xs) else None,'center_x_std_mm':float(xs.std(ddof=1)) if len(xs)>1 else None,'center_y_mean_mm':float(ys.mean()) if len(ys) else None,'center_y_std_mm':float(ys.std(ddof=1)) if len(ys)>1 else None,'mean_distance_to_principal_px':float(np.mean([x['distance_to_principal_point_px'] for x in ok])) if ok else None,'mean_otsu_threshold':float(np.mean([x['otsu_threshold'] for x in group])),'mean_image_brightness':float(np.mean([x['image_brightness'] for x in group])),'mean_local_background_brightness':float(np.mean([x['local_background_brightness'] for x in group if x['local_background_brightness'] is not None]))})
    write_csv(OUT/'summary_25_positions.csv',positions)
    write_csv(ROOT/'phoi_tron'/'notes'/'vi_tri_5x5.csv',[{'position_id':x['position_id'],'row_from_bottom':x['row_from_bottom'],'column_from_left':x['column_from_left'],'estimated_center_x_mm':x['center_x_mean_mm'],'estimated_center_y_mm':x['center_y_mean_mm'],'coordinate_source':'mean detected center; estimated, not ground truth'} for x in positions])
    bysplit=[]
    for split in ('development','repeat_seen_positions','holdout_unseen_positions'):
        bysplit.append({'split':split,**metrics([x for x in rows if x['split']==split])})
    bysplit.append({'split':'all_125',**metrics(rows)})
    bysplit.append({'split':'mean_of_25_positions',**metrics([{'success':x['success_count']>0,'diameter_mm':x['diameter_mean_mm'],'signed_error_mm':x['bias_mm']} for x in positions])})
    # Pool repeatability separately from between-position variation.
    num=den=0
    for p in range(1,26):
        es=[x['signed_error_mm'] for x in rows if x['position_id']==f'P{p:02d}' and x['success']]
        if len(es)>1: num+=(len(es)-1)*np.var(es,ddof=1); den+=len(es)-1
    pooled=math.sqrt(num/den) if den else None
    write_csv(OUT/'summary_by_split.csv',bysplit)
    # Position-level spatial/regression diagnostics.
    posok=[x for x in positions if x['bias_mm'] is not None]; X=np.array([x['center_x_mean_mm'] for x in posok]); Y=np.array([x['center_y_mean_mm'] for x in posok]); E=np.array([x['bias_mm'] for x in posok]); R=np.hypot(X-oxy[0],Y-oxy[1]); R2=R*R
    factors={'X_mm':X,'Y_mm':Y,'radial_distance_mm':R,'radial_distance_squared_mm2':R2,'otsu_threshold':np.array([x['mean_otsu_threshold'] for x in posok]),'image_brightness':np.array([x['mean_image_brightness'] for x in posok]),'local_background_brightness':np.array([x['mean_local_background_brightness'] for x in posok])}
    regs=[]
    for name,z in factors.items():
        b,pred,r2,rmse,sse=fit(E,z[:,None]); regs.append({'analysis':'correlation_and_univariate','model':name,'pearson_r':corr(E,z),'spearman_rho':corr(rankdata(E),rankdata(z)),'intercept':float(b[0]),'slope':float(b[1]),'r_squared':r2,'rmse_mm':rmse,'n_positions':len(E)})
    for name,mat in [('M1_error=a+b*r',R[:,None]),('M2_error=a+b*r2',R2[:,None]),('M3_error=a+b*X+c*Y',np.column_stack([X-X.mean(),Y-Y.mean()])),('M4_error=a+b*X+c*Y+d*r2',np.column_stack([X-X.mean(),Y-Y.mean(),R2-R2.mean()]))]:
        b,pred,r2,rmse,sse=fit(E,mat); regs.append({'analysis':'spatial_model','model':name,'coefficients_json':json.dumps(b.tolist()),'r_squared':r2,'rmse_mm':rmse,'n_positions':len(E)})
    # Leave-one-position-out error for model comparison.
    for name,mat in [('M1',R[:,None]),('M2',R2[:,None]),('M3',np.column_stack([X-X.mean(),Y-Y.mean()])),('M4',np.column_stack([X-X.mean(),Y-Y.mean(),R2-R2.mean()]))]:
        preds=[]
        for i in range(len(E)):
            keep=np.arange(len(E))!=i; b,*_=fit(E[keep],mat[keep]); preds.append(np.r_[1,mat[i]]@b)
        regs.append({'analysis':'LOPO_CV','model':name,'cv_rmse_mm':float(np.sqrt(np.mean((E-np.array(preds))**2))),'n_positions':len(E)})
    for name,mat in [('M3',np.column_stack([X-X.mean(),Y-Y.mean()])),('M4',np.column_stack([X-X.mean(),Y-Y.mean(),R2-R2.mean()]))]:
        corrmat=np.corrcoef(mat,rowvar=False); regs.append({'analysis':'multicollinearity','model':name,'predictor_correlation_matrix_json':json.dumps(corrmat.tolist()),'condition_number_standardized':float(np.linalg.cond((mat-mat.mean(axis=0))/(mat.std(axis=0)+1e-12))),'vif_json':json.dumps(np.diag(np.linalg.pinv(corrmat)).tolist()),'n_positions':len(E)})
    write_csv(OUT/'regression_analysis.csv',regs)
    failed=[x for x in rows if not x['success']]; write_csv(OUT/'failed_samples.csv',failed,FIELDS)
    # Contact sheet ordered with machine +Y at top; image +Y convention is documented in H.
    thumbs=[]
    for p in range(1,26):
        file=paths.get((p,1)); im=cv2.imread(str(file)) if file else None
        if im is None: im=np.full((180,240,3),210,np.uint8)
        im=cv2.resize(im,(240,180)); cv2.putText(im,f'P{p:02d}',(8,23),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,0,255),2); thumbs.append(im)
    sheet=np.vstack([np.hstack(thumbs[i:i+5]) for i in (20,15,10,5,0)]); cv2.imwrite(str(OUT/'figures'/'contact_sheet_5x5.jpg'),sheet)
    def heat(name,key):
        vals=np.array([x[key] if x[key] is not None else np.nan for x in positions]); lo=np.nanmin(vals); hi=np.nanmax(vals); norm=np.nan_to_num((vals-lo)/(hi-lo+1e-9)); cells=[]
        for rr in range(4,-1,-1):
            row=[]
            for cc in range(5):
                i=rr*5+cc; color=cv2.applyColorMap(np.uint8([[norm[i]*255]]),cv2.COLORMAP_TURBO)[0,0]; cell=np.full((120,160,3),color,np.uint8); val=positions[i][key]; txt='NA' if val is None else f'{val:.3f}'; cv2.putText(cell,f'P{i+1:02d}',(8,32),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,0,0),2); cv2.putText(cell,txt,(8,78),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,0,0),2); row.append(cell)
            cells.extend(row)
        cv2.imwrite(str(OUT/'figures'/name),np.vstack([np.hstack(cells[i:i+5]) for i in range(0,25,5)]))
    heat('heatmap_signed_error.jpg','bias_mm'); heat('heatmap_mae.jpg','mae_mm'); heat('heatmap_std.jpg','diameter_std_ddof1_mm'); heat('heatmap_otsu.jpg','mean_otsu_threshold')
    valid=[x for x in rows if x['success']]; chart(OUT/'figures'/'error_vs_x.jpg','Signed error vs machine X',[x['center_x_mm'] for x in valid],[x['signed_error_mm'] for x in valid],'X (mm)','Error (mm)'); chart(OUT/'figures'/'error_vs_y.jpg','Signed error vs machine Y',[x['center_y_mm'] for x in valid],[x['signed_error_mm'] for x in valid],'Y (mm)','Error (mm)'); chart(OUT/'figures'/'error_vs_radius.jpg','Signed error vs optical-axis distance',[x['distance_to_optical_axis_foot_mm'] for x in valid],[x['signed_error_mm'] for x in valid],'Radius (mm)','Error (mm)')
    # Diameter means with ±1 sample SD.
    canvas=np.full((650,1100,3),255,np.uint8); cv2.putText(canvas,'Diameter by position: mean +/- sample SD',(35,40),cv2.FONT_HERSHEY_SIMPLEX,.8,(0,0,0),2); lo=NOMINAL-1; hi=NOMINAL+1
    for i,x in enumerate(positions):
        xx=80+i*40; yy=int(560-(x['diameter_mean_mm']-lo)/(hi-lo)*460) if x['diameter_mean_mm'] is not None else 560; sd=x['diameter_std_ddof1_mm'] or 0; dy=int(sd/(hi-lo)*460); cv2.line(canvas,(xx,yy-dy),(xx,yy+dy),(180,90,20),2); cv2.circle(canvas,(xx,yy),4,(20,20,220),-1)
    cv2.imwrite(str(OUT/'figures'/'diameter_errorbar_positions.jpg'),canvas)
    # Boxplot of repeated valid diameters, preserving all 25 position groups.
    box=np.full((650,1100,3),255,np.uint8); cv2.putText(box,'Within-position diameter repeatability',(35,40),cv2.FONT_HERSHEY_SIMPLEX,.8,(0,0,0),2); ylo=NOMINAL-1; yhi=NOMINAL+1
    for i in range(25):
        vals=np.array([x['diameter_mm'] for x in rows if x['position_id']==f'P{i+1:02d}' and x['success'] and x['diameter_mm'] is not None],float)
        if not len(vals): continue
        xx=70+i*40; q1,q2,q3=np.percentile(vals,[25,50,75]); mn,mx=vals.min(),vals.max()
        py=lambda z:int(560-(z-ylo)/(yhi-ylo)*460)
        cv2.line(box,(xx,py(mn)),(xx,py(mx)),(50,50,50),2); cv2.rectangle(box,(xx-9,py(q3)),(xx+9,py(q1)),(180,90,20),2); cv2.line(box,(xx-9,py(q2)),(xx+9,py(q2)),(20,20,220),2)
    cv2.imwrite(str(OUT/'figures'/'repeatability_boxplot.jpg'),box)
    # Corner/center crop panels from detected contour samples.
    crop_parts=[]
    for p in [1,5,13,21,25]:
        x=next((r for r in rows if r['position_id']==f'P{p:02d}' and r['repeat_id']=='R1'),None)
        if x:
            im=cv2.imread(str(RAW/x['filename']));
            if im is not None:
                u=int(x['center_u_px'] or im.shape[1]//2); v=int(x['center_v_px'] or im.shape[0]//2); z=im[max(0,v-100):v+101,max(0,u-100):u+101]; crop_parts.append(cv2.resize(z,(200,200)))
    if crop_parts: cv2.imwrite(str(OUT/'figures'/'edge_crops_corners_center.jpg'),np.hstack(crop_parts))
    report={'nominal_diameter_mm':NOMINAL,'camera_height_mm':hcam,'optical_axis_foot_z0_machine_mm':oxy,'optical_axis_intersection_z2_machine_mm':optical_surface_xy.tolist(),'principal_point_px':optpx,'pooled_within_position_std_mm':pooled,'missing_files':len(missing),'duplicate_hashes':sum(x['duplicate_hash'] for x in audit),'dataset_shapes':{str(k):len(v) for k,v in dims.items()},'brightness_min_max':[min(bright),max(bright)] if bright else None,'sharpness_min_max':[min(sharp),max(sharp)] if sharp else None,'reproducibility_exact_match_count':sum(x['status']=='match' for x in rep),'reproducibility_rows':len(rep),'failure_count':len(failed),'by_split':bysplit,'position_summaries':positions,'split_definition':{'development':sorted(DEV),'holdout_unseen_positions':sorted(HOLD),'repeat_seen_positions':'R2-R5 at development positions'}}
    (OUT/'run_summary.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    xls={'Measurements':[[*FIELDS]]+[[r.get(k) for k in FIELDS] for r in rows],'Position summary':[[*positions[0].keys()]]+[[x[k] for k in positions[0]] for x in positions],'Split summary':[[*bysplit[0].keys()]]+[[x.get(k) for k in bysplit[0]] for x in bysplit],'Regression':[[*regs[0].keys()]]+[[x.get(k) for k in regs[0]] for x in regs],'Reproducibility':[[*rep[0].keys()]]+[[x.get(k) for k in rep[0]] for x in rep],'Failed samples':[[*FIELDS]]+[[r.get(k) for k in FIELDS] for r in failed]}
    create_xlsx(OUT/'results_baseline.xlsx',xls)
    # Vietnamese report built from measured values.
    lines=['# Báo cáo baseline Phase 1','',f'- Cấu hình khóa: `{conf["parameters"]}`',f'- Số ảnh tìm thấy theo regex: {len(paths)}/125; ảnh thiếu: {len(missing)}; lỗi/ảnh không đúng kích thước được ghi trong audit.',f'- Thành công: {len([x for x in rows if x["success"]])}/ {len(rows)}; lỗi phát hiện: {len(failed)}.',f'- Pooled within-position SD (đường kính): {pooled:.6f} mm' if pooled is not None else '- Không đủ dữ liệu để tính pooled within-position SD.',f'- Tái lập 15 ảnh development khớp chính xác: {sum(x["status"]=="match" for x in rep)}/{len(rep)}.','', '## Chỉ số theo tập','', '| Tập | Thành công | Bias (mm) | MAE (mm) | RMSE (mm) | SD (mm) | P95 AE (mm) |', '|---|---:|---:|---:|---:|---:|---:|']
    for s in bysplit: lines.append(f'| {s["split"]} | {s["success_count"]}/{s["sample_count"]} ({s["success_rate_percent"]:.1f}%) | {s["bias_mm"] if s["bias_mm"] is not None else "NA"} | {s["mae_mm"] if s["mae_mm"] is not None else "NA"} | {s["rmse_mm"] if s["rmse_mm"] is not None else "NA"} | {s["standard_deviation_mm"] if s["standard_deviation_mm"] is not None else "NA"} | {s["p95_absolute_error_mm"] if s["p95_absolute_error_mm"] is not None else "NA"} |')
    ry=next(x for x in regs if x['analysis']=='correlation_and_univariate' and x['model']=='Y_mm'); m3cv=next(x['cv_rmse_mm'] for x in regs if x['analysis']=='LOPO_CV' and x['model']=='M3'); m4cv=next(x['cv_rmse_mm'] for x in regs if x['analysis']=='LOPO_CV' and x['model']=='M4')
    lines+=['','## Phân tích xu hướng','', f'- Sai số có tương quan Pearson với Y là {ry["pearson_r"]:.3f}, Spearman {ry["spearman_rho"]:.3f}; hồi quy đơn theo Y có slope {ry["slope"]:.6f} mm/mm và R²={ry["r_squared"]:.3f}. Theo X, tương quan yếu hơn rõ rệt; xem bảng hồi quy để biết các yếu tố khác.', f'- Trong bốn mô hình không gian, M3/M4 cần được so sánh bằng LOPO: RMSE M3={m3cv:.4f} mm, M4={m4cv:.4f} mm. Hệ số khớp trên 25 vị trí không chứng minh nguyên nhân và không được dùng bù sai số.', '- Mẫu hình theo Y là dấu hiệu chẩn đoán phù hợp với sai số chiếu/hiệu chuẩn còn lại theo vùng bàn; cũng có thể liên quan sai khác mặt phẳng Z, biên phân đoạn hoặc độ phẳng/bố trí bàn. Dữ liệu hiện tại chưa đủ để kết luận nguyên nhân; cần phép đo tọa độ/đường kính độc lập tại các vị trí.', '', '## Kiểm tra dữ liệu và giới hạn','',f'- Hash trùng: {report["duplicate_hashes"]}; shape ảnh: {report["dataset_shapes"]}.',f'- Độ sáng ảnh trung bình quan sát từ {min(bright):.2f} đến {max(bright):.2f}; phương sai Laplacian từ {min(sharp):.2f} đến {max(sharp):.2f}.', '- `vi_tri_5x5.csv` ghi tâm phát hiện trung bình theo vị trí để lập chỉ mục, được gắn nhãn ước lượng; không xem là ground truth.', '- Khoảng cách principal point được tính trên ảnh undistort; khoảng cách optical-axis foot được tính trên mặt phẳng máy; hai đại lượng không đồng nhất.', '- Độ sáng nền cục bộ là trung bình patch 81×81 px tại vị trí tâm trong ảnh nền `nen.jpg`; chỉ có một ảnh nền chung nên không đo được biến động nền theo lần chụp.', '- Các biểu đồ overlay và các bảng được tạo từ ảnh/kết quả đo thực tế; không nội suy dữ liệu.','']
    (OUT/'baseline_report.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({'output':str(OUT),'n_images':len(rows),'success':sum(x['success'] for x in rows),'failed':len(failed),'missing':len(missing),'pooled_within_std_mm':pooled,'reproduction_matches':sum(x['status']=='match' for x in rep)},ensure_ascii=False,indent=2))

if __name__=='__main__': main()
