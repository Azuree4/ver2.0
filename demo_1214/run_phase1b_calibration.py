#!/usr/bin/env python3
"""Reproduce nominal and anisotropically corrected ChArUco camera calibrations."""
from __future__ import annotations
import csv,json,math
from pathlib import Path
import cv2,numpy as np

ROOT=Path(__file__).resolve().parent; OUT=ROOT/'ket_qua'/'01b_calibration_target_correction'; IMDIR=ROOT.parent/'Anh_calib'
CONFIG={'board':{'squares_x':10,'squares_y':7,'nominal_square_length_mm':25.0,'nominal_marker_length_mm':18.0,'dictionary':'DICT_4X4_50'},'measurements':{'outer_width_10_squares_mm':251.5,'outer_height_7_squares_mm':174.5,'internal_8_pitch_x_mm':201.42,'internal_5_pitch_y_mm':124.85},'derived':{'pitch_x_mm':201.42/8,'pitch_y_mm':124.85/5,'scale_x':(201.42/8)/25.,'scale_y':(124.85/5)/25.},'assumptions':['per-axis uniform print scale is a research hypothesis, not proven','board physical axes are assumed orthogonal','no caliper uncertainty was supplied; none is assigned','nominal target remains the detector board for all modes'],'calibration_source':'calib_charuco.py: default detector, same image observations, flags=0, criteria=(100,1e-9)','image_size_expected':[1920,1080]}
def writecsv(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='',encoding='utf-8-sig') as f: w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def reproj_summary(errors):
    a=np.asarray(errors,float);return {'count':int(a.size),'rmse_px':float(np.sqrt(np.mean(a*a))),'mean_px':float(a.mean()),'median_px':float(np.median(a)),'p95_px':float(np.percentile(a,95)),'max_px':float(a.max())}
def fit_calibration(observations, mode):
    factor=(1.,1.) if mode=='nominal' else (CONFIG['derived']['scale_x'],CONFIG['derived']['scale_y'])
    objs=[(o['obj_nominal_mm']*np.array([factor[0],factor[1],1.],np.float32)).reshape(-1,1,3) for o in observations]
    imgs=[o['image_points'].reshape(-1,1,2).astype(np.float32) for o in observations]
    size=(1920,1080); criteria=(cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER,100,1e-9)
    result=cv2.calibrateCameraExtended(objs,imgs,size,None,None,flags=0,criteria=criteria)
    rms,K,D,rvecs,tvecs,stdI,stdE,perView=result
    per=[]; residual_vectors=[]; allerr=[]
    for o,obj,img,rv,tv,pve in zip(observations,objs,imgs,rvecs,tvecs,perView.reshape(-1)):
        pred=cv2.projectPoints(obj,rv,tv,K,D)[0].reshape(-1,2); obs=img.reshape(-1,2); err=pred-obs; mag=np.linalg.norm(err,axis=1); allerr.extend(mag.tolist())
        per.append({'filename':o['filename'],'corner_count':len(obj),'rms_px':float(np.sqrt(np.mean(mag**2))),'mean_px':float(mag.mean()),'median_px':float(np.median(mag)),'p95_px':float(np.percentile(mag,95)),'max_px':float(mag.max()),'opencv_per_view_rms_px':float(pve)})
        for point,vec,cid in zip(obs,err,o['ids']): residual_vectors.append({'filename':o['filename'],'corner_id':int(cid),'u_px':float(point[0]),'v_px':float(point[1]),'du_px':float(vec[0]),'dv_px':float(vec[1]),'norm_px':float(np.linalg.norm(vec))})
    # Leave-one-image-out CV. A held-out view contributes no intrinsics during fit.
    cvrows=[]
    for hold in range(len(observations)):
        train=[i for i in range(len(observations)) if i!=hold]
        cvres=cv2.calibrateCamera([objs[i] for i in train],[imgs[i] for i in train],size,None,None,flags=0,criteria=criteria)
        _,kc,dc,_,_=cvres; ob=objs[hold]; ip=imgs[hold]; ok,rv,tv=cv2.solvePnP(ob,ip,kc,dc,flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok: cvrows.append({'held_out':observations[hold]['filename'],'success':False});continue
        pred=cv2.projectPoints(ob,rv,tv,kc,dc)[0].reshape(-1,2); mag=np.linalg.norm(pred-ip.reshape(-1,2),axis=1)
        cvrows.append({'held_out':observations[hold]['filename'],'success':True,'train_image_count':len(train),'test_corner_count':len(ob),'holdout_rms_px':float(np.sqrt(np.mean(mag**2))),'holdout_mean_px':float(mag.mean()),'holdout_p95_px':float(np.percentile(mag,95)),'holdout_max_px':float(mag.max())})
    return {'K':K,'D':D.reshape(-1),'rms':float(rms),'objects':objs,'rvecs':rvecs,'tvecs':tvecs,'stdI':stdI.reshape(-1),'stdE':stdE,'per':per,'residuals':residual_vectors,'summary':reproj_summary(allerr),'cv':cvrows}

def main():
    OUT.mkdir(parents=True,exist_ok=True); (OUT/'figures').mkdir(exist_ok=True)
    (OUT/'measured_board_config.json').write_text(json.dumps(CONFIG,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    old=json.loads((ROOT/'camera_calibration_KD_reference.json').read_text(encoding='utf-8-sig')); K0=np.asarray(old['camera_matrix'],float);D0=np.asarray(old['distortion_coefficients'],float)
    ar=cv2.aruco; board=ar.CharucoBoard((10,7),.025,.018,ar.getPredefinedDictionary(ar.DICT_4X4_50)); det=ar.CharucoDetector(board); nominal=np.asarray(board.getChessboardCorners(),np.float32)*1000
    observations=[]; rejected=[]
    for p in sorted(IMDIR.glob('*.jpg')):
        im=cv2.imread(str(p))
        if im is None: rejected.append({'filename':p.name,'reason':'imread_failed'});continue
        if im.shape[:2]!=(1080,1920): rejected.append({'filename':p.name,'reason':f'wrong_size_{im.shape[1]}x{im.shape[0]}'});continue
        corners,ids,_,_=det.detectBoard(im)
        if ids is None or len(ids)<6: rejected.append({'filename':p.name,'reason':f'only_{0 if ids is None else len(ids)}_corners'});continue
        ii=np.asarray(ids).reshape(-1).astype(int); observations.append({'filename':p.name,'ids':ii,'image_points':np.asarray(corners,np.float32).reshape(-1,2),'obj_nominal_mm':nominal[ii]})
    if len(observations)<3: raise RuntimeError('Insufficient original calibration views')
    nominal_run=fit_calibration(observations,'nominal'); measured_run=fit_calibration(observations,'measured')
    # Compare exact K0/D0 predictions using these same observations (poses refit per view).
    oldper=[]; olderrs=[]
    for o in observations:
        obj=o['obj_nominal_mm'].reshape(-1,1,3);img=o['image_points'].reshape(-1,1,2);ok,rv,tv=cv2.solvePnP(obj,img,K0,D0,flags=cv2.SOLVEPNP_ITERATIVE); pred=cv2.projectPoints(obj,rv,tv,K0,D0)[0].reshape(-1,2); e=np.linalg.norm(pred-img.reshape(-1,2),axis=1);olderrs.extend(e.tolist());oldper.append({'filename':o['filename'],'corner_count':len(obj),'rms_px':float(np.sqrt(np.mean(e**2))),'mean_px':float(e.mean()),'p95_px':float(np.percentile(e,95)),'max_px':float(e.max())})
    for name,res in [('calibration_nominal_reproduced.npz',nominal_run),('calibration_measured.npz',measured_run)]: np.savez(OUT/name,camera_matrix=res['K'],distortion_coefficients=res['D'],image_size=np.array([1920,1080]),global_rms_px=res['rms'],std_intrinsics=res['stdI'])
    comparisons=[]
    for label,K,D,res in [('K0_stored',K0,D0,None),('K0_reproduced',nominal_run['K'],nominal_run['D'],nominal_run),('K1_measured',measured_run['K'],measured_run['D'],measured_run)]:
        sm=reproj_summary(olderrs) if label=='K0_stored' else res['summary']; std=res['stdI'] if res else [None]*len(D)
        row={'model':label,'fx':K[0,0],'fy':K[1,1],'cx':K[0,2],'cy':K[1,2],'fx_fy':K[0,0]/K[1,1],'global_rms_px':sm['rmse_px'],'mean_point_error_px':sm['mean_px'],'median_point_error_px':sm['median_px'],'p95_point_error_px':sm['p95_px'],'max_point_error_px':sm['max_px'],'image_count':len(observations),'corner_count':sum(len(o['ids']) for o in observations),'std_fx':(std[0] if len(std)>0 else None),'std_fy':(std[1] if len(std)>1 else None),'std_cx':(std[2] if len(std)>2 else None),'std_cy':(std[3] if len(std)>3 else None)}
        for i,v in enumerate(D): row[f'dist_{i+1}']=float(v)
        comparisons.append(row)
    writecsv(OUT/'calibration_comparison.csv',comparisons)
    writecsv(OUT/'per_image_reprojection.csv',[{'model':'K0_stored',**x} for x in oldper]+[{'model':'K0_reproduced',**x} for x in nominal_run['per']]+[{'model':'K1_measured',**x} for x in measured_run['per']]+[{'model':'K0_reproduced_LOIO',**x} for x in nominal_run['cv']]+[{'model':'K1_measured_LOIO',**x} for x in measured_run['cv']])
    writecsv(OUT/'residual_vectors.csv',[{'model':'K0_reproduced',**x} for x in nominal_run['residuals']]+[{'model':'K1_measured',**x} for x in measured_run['residuals']])
    writecsv(OUT/'object_points_audit.csv',[{'corner_id':i,'x_nominal_mm':nominal[i,0],'y_nominal_mm':nominal[i,1],'x_measured_mm':nominal[i,0]*CONFIG['derived']['scale_x'],'y_measured_mm':nominal[i,1]*CONFIG['derived']['scale_y'],'z_mm':0.,'nominal_id_to_point_index':i} for i in range(len(nominal))])
    writecsv(OUT/'calibration_observations.csv',[{'filename':o['filename'],'corner_id':int(i),'raw_u_px':float(p[0]),'raw_v_px':float(p[1]),'x_nominal_mm':float(nominal[i,0]),'y_nominal_mm':float(nominal[i,1])} for o in observations for i,p in zip(o['ids'],o['image_points'])])
    # Intrinsic-model undistortion displacement at a common grid, no image crop/scale.
    grid=np.array([[x,y] for y in np.linspace(0,1079,19) for x in np.linspace(0,1919,33)],np.float32); u0=cv2.undistortPoints(grid.reshape(-1,1,2),K0,D0,P=K0).reshape(-1,2);u1=cv2.undistortPoints(grid.reshape(-1,1,2),nominal_run['K'],nominal_run['D'],P=nominal_run['K']).reshape(-1,2);u2=cv2.undistortPoints(grid.reshape(-1,1,2),measured_run['K'],measured_run['D'],P=measured_run['K']).reshape(-1,2)
    writecsv(OUT/'undistortion_grid.csv',[{'raw_u_px':float(p[0]),'raw_v_px':float(p[1]),'K0_dx_px':float(a[0]-p[0]),'K0_dy_px':float(a[1]-p[1]),'K0rep_dx_px':float(b[0]-p[0]),'K0rep_dy_px':float(b[1]-p[1]),'K1_dx_px':float(c[0]-p[0]),'K1_dy_px':float(c[1]-p[1]),'K1_minus_K0rep_px':float(np.linalg.norm(c-b))} for p,a,b,c in zip(grid,u0,u1,u2)])
    # Parameter confidence exists for each fit; flag OpenCV's returned std intrinsics, no invented uncertainty.
    payload={'config':CONFIG,'opencv_version':cv2.__version__,'calibration_source_images':len(list(IMDIR.glob('*.jpg'))),'used_images':[o['filename'] for o in observations],'rejected_images':rejected,'total_corners':sum(len(o['ids']) for o in observations),'stored_K0':K0.tolist(),'stored_D0':D0.tolist(),'stored_json_RMS_px':old.get('rms_reprojection_error_px'),'stored_calibration_reported_per_view':old.get('per_image_reprojection_error'),'nominal_reproduced':{'K':nominal_run['K'].tolist(),'D':nominal_run['D'].tolist(),'global_rms_px':nominal_run['rms'],'std_intrinsics':nominal_run['stdI'].tolist(),'std_extrinsics_shape':list(nominal_run['stdE'].shape),'training_point_error_summary':nominal_run['summary'],'leave_one_image_out':nominal_run['cv']},'measured_geometry':{'K':measured_run['K'].tolist(),'D':measured_run['D'].tolist(),'global_rms_px':measured_run['rms'],'std_intrinsics':measured_run['stdI'].tolist(),'std_extrinsics_shape':list(measured_run['stdE'].shape),'training_point_error_summary':measured_run['summary'],'leave_one_image_out':measured_run['cv']},'K1_minus_K0_reproduced':(measured_run['K']-nominal_run['K']).tolist(),'D1_minus_D0_reproduced':(measured_run['D']-nominal_run['D']).tolist(),'fit_flags':0,'criteria_max_iterations':100,'criteria_epsilon':1e-9,'object_point_unit':'mm','images_not_resized_or_cropped':True}
    (OUT/'calibration_results.json').write_text(json.dumps(payload,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    # Draw residual displacement field from all nominal/measured training views (averaged by image grid bins).
    W,Hh=1200,760; panel=np.full((Hh,W,3),255,np.uint8); cv2.putText(panel,'Calibration residual field: nominal (blue), measured (red)',(30,35),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,0,0),2); cv2.rectangle(panel,(70,70),(1130,680),(0,0,0),1)
    for data,color in [(nominal_run['residuals'],(220,80,10)),(measured_run['residuals'],(20,20,220))]:
        for r in data:
            x=int(70+r['u_px']/1919*1060);y=int(70+r['v_px']/1079*610); end=(int(x+np.clip(r['du_px']*30,-18,18)),int(y+np.clip(r['dv_px']*30,-18,18)));cv2.arrowedLine(panel,(x,y),end,color,1,cv2.LINE_AA,tipLength=.3)
    cv2.imwrite(str(OUT/'figures'/'residual_vector_field.png'),panel)
    # Undistortion displacement comparison on 33x19 grid.
    disp=np.full((760,1200,3),255,np.uint8);cv2.putText(disp,'Undistortion displacement: K0 blue, K0-reproduced orange, K1 red',(25,35),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,0,0),2);cv2.rectangle(disp,(70,70),(1130,680),(0,0,0),1)
    for points,color in [(u0,(230,70,0)),(u1,(0,150,240)),(u2,(0,0,220))]:
        for p,q in zip(grid,points):
            x=int(70+p[0]/1919*1060);y=int(70+p[1]/1079*610);dx=float(np.clip((q[0]-p[0])*8,-22,22));dy=float(np.clip((q[1]-p[1])*8,-22,22));cv2.arrowedLine(disp,(x,y),(int(x+dx),int(y+dy)),color,1,cv2.LINE_AA,tipLength=.3)
    cv2.imwrite(str(OUT/'figures'/'distortion_displacement_comparison.png'),disp)
    # Stats + report.
    delta=np.array([nominal_run['K'][0,0]-K0[0,0],nominal_run['K'][1,1]-K0[1,1],measured_run['K'][0,0]-nominal_run['K'][0,0],measured_run['K'][1,1]-nominal_run['K'][1,1]])
    median_cv0=float(np.median([x['holdout_rms_px'] for x in nominal_run['cv'] if x['success']]));median_cv1=float(np.median([x['holdout_rms_px'] for x in measured_run['cv'] if x['success']]))
    report=f'''# Phase 1B — hiệu chỉnh hình học bảng calibration

## Dữ liệu và phương pháp

- Dùng lại {len(observations)} ảnh gốc trong `Anh_calib/`, độ phân giải 1920×1080, {sum(len(o['ids']) for o in observations)} quan sát góc. Ảnh bị loại: {len(rejected)}.
- Giữ detector `CharucoDetector` mặc định và board nhận diện 10×7, ô danh nghĩa 25 mm, marker danh nghĩa 18 mm, DICT_4X4_50. Không thêm cornerSubPix hay làm mượt.
- Tạo hai tập object points theo cùng corner ID và cùng imagePoints. Mode nominal dùng pitch 25/25; mode measured dùng pitch {CONFIG['derived']['pitch_x_mm']:.4f}/{CONFIG['derived']['pitch_y_mm']:.4f} mm. Dùng `calibrateCameraExtended`, flags=0, criterion 100 vòng/1e-9. Không ép fx=fy.
- Calibration trước đó được tạo bằng code `calib_charuco.py`; code lưu rõ default detector, không có cornerSubPix, không có outlier rejection, flags=0, và calibrateCamera thường. K0 reproduction dùng chính sách đó với cùng tập view.
- K0 stored RMS trong JSON={old.get('rms_reprojection_error_px')}; K0 reproduced RMS={nominal_run['rms']:.6f}px; K1 measured RMS={measured_run['rms']:.6f}px. Median leave-one-image-out RMS lần lượt nominal={median_cv0:.6f}px, measured={median_cv1:.6f}px. CV không dùng ảnh test để fit intrinsics; pose riêng của ảnh test được solvePnP.

## Intrinsic và residual

| Model | fx | fy | cx | cy | fx/fy | train point RMSE (px) | LOIO median RMSE (px) |
|---|---:|---:|---:|---:|---:|---:|---:|
| K0 stored | {K0[0,0]:.4f} | {K0[1,1]:.4f} | {K0[0,2]:.4f} | {K0[1,2]:.4f} | {K0[0,0]/K0[1,1]:.6f} | {reproj_summary(olderrs)['rmse_px']:.6f} | — |
| K0 reproduced | {nominal_run['K'][0,0]:.4f} | {nominal_run['K'][1,1]:.4f} | {nominal_run['K'][0,2]:.4f} | {nominal_run['K'][1,2]:.4f} | {nominal_run['K'][0,0]/nominal_run['K'][1,1]:.6f} | {nominal_run['summary']['rmse_px']:.6f} | {median_cv0:.6f} |
| K1 measured | {measured_run['K'][0,0]:.4f} | {measured_run['K'][1,1]:.4f} | {measured_run['K'][0,2]:.4f} | {measured_run['K'][1,2]:.4f} | {measured_run['K'][0,0]/measured_run['K'][1,1]:.6f} | {measured_run['summary']['rmse_px']:.6f} | {median_cv1:.6f} |

K0->reproduced max intrinsic absolute difference={np.max(np.abs(nominal_run['K']-K0)):.6f}; reproduced->K1 max intrinsic absolute difference={np.max(np.abs(measured_run['K']-nominal_run['K'])):.6f}. Full D, standard errors, per-view errors and CV are in the JSON/CSV outputs.

## Giới hạn

Các phép đo target 251.5×174.5 mm ở mép ngoài không hoàn toàn trùng với pitch nội bộ suy ra 25.1775×24.9700 mm; dùng pitch kẹp nội bộ theo yêu cầu, không gộp hai phép đo. Chưa có độ không đảm bảo thước nên không dựng uncertainty budget tuyệt đối. Detector vẫn dùng board nominal để interpolate corners, nên imagePoints có thể mang bias do nội suy theo geometry sai; đây là giới hạn chung của hai lần fit. Training/CV residual không chứng minh target phẳng hoặc pitch uniform.
'''
    (OUT/'calibration_report.md').write_text(report,encoding='utf-8')
    print(json.dumps({'out':str(OUT),'images_used':len(observations),'corners':sum(len(o['ids']) for o in observations),'K0_reproduced_RMS':nominal_run['rms'],'K1_RMS':measured_run['rms'],'K0_LOIO_median':median_cv0,'K1_LOIO_median':median_cv1,'fx0r':nominal_run['K'][0,0],'fy0r':nominal_run['K'][1,1],'fx1':measured_run['K'][0,0],'fy1':measured_run['K'][1,1]},indent=2),flush=True)
if __name__=='__main__': main()
