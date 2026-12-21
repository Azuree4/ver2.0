"""Synthetic M3B localization audit using explicit pixel-area integration."""
import sys,csv
from pathlib import Path
import cv2,numpy as np
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT))
from vision.boundary.refine import _erf_fit
OUT=ROOT/'ket_qua'/'03b_boundary_audit'/'synthetic_validation'

def render(kind,phase,ss=12,invert=False,blur=0,contrast=140):
    h=w=96; yy,xx=np.mgrid[:h*ss,:w*ss];x=(xx+.5)/ss-.5;y=(yy+.5)/ss-.5
    ph=float(phase)
    if kind=='vertical':inside=x<48+ph; edge=np.array([48+ph,48.]) ;normal=np.array([1.,0.])
    elif kind=='horizontal':inside=y<48+ph;edge=np.array([48.,48+ph]);normal=np.array([0.,1.])
    elif kind=='rotated':
        normal=np.array([.6,.8]);edge=np.array([48.,48.])+normal*ph;inside=((x-edge[0])*normal[0]+(y-edge[1])*normal[1])<0
    elif kind in ('circle','annulus'):
        R=27+ph;cx=cy=48.;rad=np.sqrt((x-cx)**2+(y-cy)**2);inside=(rad<R) if kind=='circle' else ((rad<R)&(rad>14));edge=np.array([cx+R,cy]);normal=np.array([1.,0.])
    elif kind=='rectangle':
        R=39+ph;inside=(x<48+R)&(x>9)&(y>18)&(y<78);edge=np.array([48+R,48.]);normal=np.array([1.,0.])
    frac=inside.reshape(h,ss,w,ss).mean(axis=(1,3));im=(120-contrast/2+contrast*frac).astype(np.float32)
    if invert:im=240-im
    if blur:im=cv2.GaussianBlur(im,(0,0),blur)
    return im,edge,normal

def profile(im,edge,norm):
    t=np.arange(-5,5.001,.1);q=edge[None,:]+t[:,None]*norm[None,:]
    v=cv2.remap(im,q[:,0].astype(np.float32).reshape(-1,1),q[:,1].astype(np.float32).reshape(-1,1),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).reshape(-1)
    est,r2,sig=_erf_fit(t,v,0.,2.0)
    return float(est),float(r2),float(sig),t,v

def synthetic_transition(kind,t,invert=False):
    # Controlled top/sidewall/background or top/shadow/background 1-D profiles.
    if kind=='sidewall':y=np.where(t<0,220.,np.where(t<1.2,150.,80.))
    else:y=np.where(t<0,220.,np.where(t<1.4,55.,100.))
    if invert:y=300-y
    return cv2.GaussianBlur(y.astype(np.float32).reshape(1,-1),(0,0),.45).reshape(-1)

def main():
    OUT.mkdir(parents=True,exist_ok=True);rows=[];phases=np.arange(10)/10;conditions=[('area_integrated',False,0.,140),('blur_sigma_0.8',False,.8,140),('inverted',True,0.,140),('low_contrast',False,0.,35)]
    for kind in ('vertical','horizontal','rotated','circle','annulus','rectangle'):
        for phase in phases:
            for condition,invert,blur,contrast in conditions:
                im,e,n=render(kind,phase,invert=invert,blur=blur,contrast=contrast);err,r2,sig,t,v=profile(im,e,n)
                rows.append({'shape':kind,'subpixel_phase':phase,'condition':condition,'estimator':'erf_fit_center','signed_error_normal_px':err,'r2':r2,'sigma_px':sig,'pixel_area_supersampling':12})
    t=np.arange(-5,5.001,.1)
    for kind in ('sidewall','shadow'):
        for inv in (False,True):
            y=synthetic_transition(kind,t,inv);err,r2,sig=_erf_fit(t,y,0.,2.)[:3]
            rows.append({'shape':kind,'subpixel_phase':0,'condition':'blurred_'+('inverted' if inv else 'native'),'estimator':'erf_fit_center','signed_error_normal_px':float(err),'r2':float(r2),'sigma_px':float(sig),'pixel_area_supersampling':'analytic profile'})
    with (OUT/'synthetic_localization.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    # Compact representative profile figure; no thousands of intermediate renderings retained.
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,3,figsize=(11,3))
    for ax,kind in zip(axs,('vertical','circle','annulus')):
        im,e,n=render(kind,.4,blur=.8);err,r2,sig,t,v=profile(im,e,n);ax.plot(t,v);ax.axvline(0,color='black',ls='--',label='physical edge');ax.axvline(err,color='red',label=f'erf={err:+.3f}px');ax.set_title(f'{kind}: R2={r2:.3f}');ax.set_xlabel('normal offset (px)');ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(ROOT/'ket_qua'/'03b_boundary_audit'/'figures'/'synthetic_profile_examples.png',dpi=150);plt.close(fig)
    print(f'synthetic rows={len(rows)}')
if __name__=='__main__':main()
