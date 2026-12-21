"""Save a small set of D/H2 grayscale and Lab boundary profiles."""
import sys,csv
from pathlib import Path
import cv2,numpy as np
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT))
import optimize_threshold as opt, run_phase3_boundary as p3
from vision.boundary.refine import contour_frame,normal_profiles
OUT=ROOT/'ket_qua'/'03b_boundary_audit'; picks=['CIR_P01_R1.jpg','CIR_P13_R1.jpg','CIR_P25_R1.jpg']
def main():
    cfg=p3.rdj(ROOT/'best_vision_config.json')['parameters'];cal=p3.rdj(ROOT/'camera_calibration_KD_reference.json');K0=np.array(cal['camera_matrix']);D0=np.array(cal['distortion_coefficients'])
    cc=np.load(ROOT/'ket_qua'/'01b_calibration_target_correction'/'calibration_measured.npz');K=cc['camera_matrix'];D=cc['distortion_coefficients'].reshape(-1);H=np.array(p3.rdj(ROOT/'ket_qua'/'02b_geometry_validation'/'homographies'/'D_H2.json')['H_undistorted_pixel_to_local_board_mm']);po=p3.pose_model('D_H2',K,H)
    rawdir=ROOT/'phoi_tron'/'raw';bg=cv2.undistort(cv2.imread(str(rawdir/'nen.jpg')),K0,D0,None,K0);roi=opt.board_roi(bg);rows=[];import matplotlib.pyplot as plt
    for name in picks:
        path=rawdir/name;pos=int(name.split('_P')[1][:2]);raw=cv2.imread(str(path));s=opt.prep_sample(path,pos,bg,K0,D0,K0,roi);mask=opt.candidate_mask(cfg,s);c,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE);c=max(c,key=cv2.contourArea).reshape(-1,2).astype(np.float32);rawpts=p3.raw_from_undist(c,K0,D0);pts=p3.undist_from_raw(rawpts,K,D);bm=p3.set_contour_mask(mask.shape,pts);cont,_=cv2.findContours(bm,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE);init=max(cont,key=cv2.contourArea).reshape(-1,2).astype(np.float32)
        img=cv2.undistort(raw,K,D,None,K);lab=cv2.cvtColor(img,cv2.COLOR_BGR2LAB);p,t,norm,fc=contour_frame(init,bm,5.);ids=np.linspace(0,len(p)-1,3,dtype=int)
        overlay=img.copy();cv2.polylines(overlay,[np.rint(pts).astype(np.int32)],True,(255,80,0),1,cv2.LINE_AA);cv2.polylines(overlay,[init.astype(np.int32)],True,(0,255,255),1,cv2.LINE_AA);cv2.putText(overlay,'float transformed contour (blue); rounded fillPoly/findContours (yellow)',(12,24),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),2,cv2.LINE_AA);cv2.imwrite(str(OUT/'figures'/f'{Path(name).stem}_float_vs_raster_contour.png'),overlay)
        channels=[('gray',cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)),('L',lab[:,:,0]),('a',lab[:,:,1]),('b',lab[:,:,2])];fig,axs=plt.subplots(1,4,figsize=(14,3))
        for ax,(ch,im) in zip(axs,channels):
            ts,v=normal_profiles(im,p[ids],norm[ids],5.,.25)
            for j in range(len(ids)):
                prof=v[j,:,0].astype(float);rows.extend({'filename':name,'sample_index':int(ids[j]),'channel':ch,'normal_t_px':float(x),'value':float(y),'frame_confidence':float(fc[ids[j]])} for x,y in zip(ts,prof));ax.plot(ts,prof,label=f'sample {ids[j]}')
            ax.set_title(ch);ax.set_xlabel('normal offset (px)');ax.legend(fontsize=6)
        fig.suptitle(f'{name}: fixed initial contour profiles');fig.tight_layout();fig.savefig(OUT/'figures'/f'{Path(name).stem}_gray_lab_profiles.png',dpi=140);plt.close(fig)
    with (OUT/'profile_analysis'/'gray_lab_profiles.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
