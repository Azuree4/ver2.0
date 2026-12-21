"""Float-preserving contour geometry and local normal-profile edge refiners.

Positive profile distance points away from foreground material. The routine
does not use a known circle/radius or reference diameter.
"""
from __future__ import annotations
import math
from typing import Any
import cv2
import numpy as np

def resample_closed(points: np.ndarray, step_px: float=1.5) -> np.ndarray:
    p=np.asarray(points,np.float64).reshape(-1,2)
    if len(p)<3 or step_px<=0: return p.copy()
    q=np.vstack([p,p[:1]]);d=np.linalg.norm(np.diff(q,axis=0),axis=1);keep=d>1e-9
    starts=q[:-1][keep];vec=np.diff(q,axis=0)[keep];d=d[keep]
    if len(d)<3:return p.copy()
    cum=np.r_[0.,np.cumsum(d)];n=max(3,int(np.ceil(cum[-1]/step_px)));s=np.arange(n)*cum[-1]/n
    ix=np.minimum(np.searchsorted(cum[1:],s,side='right'),len(d)-1);f=(s-cum[ix])/d[ix]
    return starts[ix]+vec[ix]*f[:,None]

def bilinear(image: np.ndarray, xy: np.ndarray) -> np.ndarray:
    a=np.asarray(image);p=np.asarray(xy,np.float32).reshape(-1,2)
    mx=p[:,0].reshape(-1,1);my=p[:,1].reshape(-1,1)
    return cv2.remap(a,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0).reshape(len(p),-1)

def contour_frame(points: np.ndarray, mask: np.ndarray, window_px: float=5.0) -> tuple[np.ndarray,np.ndarray,np.ndarray,np.ndarray]:
    """Local TLS tangent + foreground-oriented normal; corners get low confidence."""
    p=np.asarray(points,np.float64).reshape(-1,2);n=len(p);t=np.zeros((n,2));normal=np.zeros((n,2));conf=np.ones(n)
    if n<3:return p,t,normal,np.zeros(n)
    # Arc-length resampling makes this symmetric local TLS approximation uniform.
    d=np.linalg.norm(np.roll(p,-1,axis=0)-p,axis=1);step=float(np.median(d));k=max(1,int(round(window_px/max(step,1e-6))))
    prev=p-np.roll(p,k,axis=0);nxt=np.roll(p,-k,axis=0)-p;raw=prev+nxt;norm=np.linalg.norm(raw,axis=1);t=raw/np.maximum(norm[:,None],1e-12)
    zero=np.linalg.norm(t,axis=1)<.1
    if np.any(zero):
        raw2=np.roll(p,-1,axis=0)-np.roll(p,1,axis=0);t[zero]=raw2[zero]/np.maximum(np.linalg.norm(raw2[zero],axis=1)[:,None],1e-12)
    normal=np.column_stack([-t[:,1],t[:,0]])
    fgmask=np.asarray(mask)>0;plus=np.rint(p+1.25*normal).astype(int);minus=np.rint(p-1.25*normal).astype(int)
    def sample(q):
        ok=(q[:,0]>=0)&(q[:,0]<fgmask.shape[1])&(q[:,1]>=0)&(q[:,1]<fgmask.shape[0]);v=np.zeros(n,bool);v[ok]=fgmask[q[ok,1],q[ok,0]];return v
    fp,fm=sample(plus),sample(minus);flip=fp&~fm;normal[flip]*=-1
    conf[fp&fm]*=.35;conf[~fp&~fm]*=.15
    u1=prev/np.maximum(np.linalg.norm(prev,axis=1)[:,None],1e-12);u2=nxt/np.maximum(np.linalg.norm(nxt,axis=1)[:,None],1e-12);turn=np.sum(u1*u2,axis=1);conf[turn<.5]*=.3
    return p,t,normal,conf

def normal_profiles(image: np.ndarray, points: np.ndarray, normals: np.ndarray, search_px: float=5., step_px: float=.25) -> tuple[np.ndarray,np.ndarray]:
    ts=np.arange(-search_px,search_px+step_px*.5,step_px);xy=points[:,None,:]+ts[None,:,None]*normals[:,None,:]
    vals=bilinear(image,xy.reshape(-1,2)).reshape(len(points),len(ts),-1)
    return ts,vals

def _gradient_candidates(profile: np.ndarray, ts: np.ndarray, min_peak: float=0.) -> tuple[np.ndarray,np.ndarray]:
    z=np.asarray(profile,float).reshape(len(ts),-1).mean(axis=1);g=np.gradient(z,ts);mag=np.abs(g)
    peak=[i for i in range(1,len(g)-1) if mag[i]>=mag[i-1] and mag[i]>mag[i+1] and mag[i]>=min_peak]
    if not peak:peak=[int(np.argmax(mag))]
    peak=np.asarray(peak,int);return peak,mag

def _quadratic_peak(ts: np.ndarray, mag: np.ndarray, i: int) -> float:
    if i<=0 or i>=len(ts)-1:return float(ts[i])
    y=mag[i-1:i+2];den=y[0]-2*y[1]+y[2]
    off=.5*(y[0]-y[2])/den if abs(den)>1e-12 else 0.
    return float(ts[i]+np.clip(off,-1,1)*(ts[i+1]-ts[i]))

def _erf_fit(ts: np.ndarray, profile: np.ndarray, center: float, width_px: float=2.) -> tuple[float,float,float]:
    """Deterministic grid fit of one error-function step; returns t0, quality, sigma."""
    y=np.asarray(profile,float).reshape(len(ts),-1).mean(axis=1);lo=max(float(ts[0]),center-width_px);hi=min(float(ts[-1]),center+width_px)
    use=(ts>=lo)&(ts<=hi)
    if use.sum()<7:return center,0.,float('nan')
    x=ts[use];v=y[use];t0s=np.arange(max(lo,center-.60),min(hi,center+.60)+.005,.05);sigmas=np.array([.15,.22,.32,.46,.65,.9,1.25,1.8])
    zarg=(x[None,None,:]-t0s[None,:,None])/(np.sqrt(2)*sigmas[:,None,None])
    # Vectorized Abramowitz-Stegun erf approximation; sufficient for profile model selection.
    az=np.abs(zarg);sg=np.sign(zarg);tt=1/(1+.3275911*az);erf=sg*(1-(((((1.061405429*tt-1.453152027)*tt)+1.421413741)*tt-.284496736)*tt+.254829592)*tt*np.exp(-az*az));z=.5*(1+erf)
    zm=z.mean(axis=2,keepdims=True);vm=v.mean();den=np.sum((z-zm)**2,axis=2)+1e-12;b=np.sum((z-zm)*(v[None,None,:]-vm),axis=2)/den;a=vm-b*zm[:,:,0];pred=a[:,:,None]+b[:,:,None]*z;rss=np.sum((pred-v[None,None,:])**2,axis=2);si,ti=np.unravel_index(int(np.argmin(rss)),rss.shape);best=(float(rss[si,ti]),float(t0s[ti]),float(sigmas[si]))
    sst=float(np.sum((v-v.mean())**2));quality=float(1-best[0]/sst) if sst>1e-12 else 0.
    return best[1],quality,best[2]

def refine(points: np.ndarray, image: np.ndarray, mask: np.ndarray, config: dict[str,Any], method: str='M3A', predicted_offset: np.ndarray|None=None) -> dict[str,np.ndarray]:
    """Refine float contour points. Methods: M2, M3A, M3B, M4, M5."""
    cfg=config;P=resample_closed(points,float(cfg['resample_step_px']));P,T,N,frame_conf=contour_frame(P,mask,float(cfg['tangent_window_px']))
    ts,profiles=normal_profiles(image,P,N,float(cfg['search_px']),float(cfg['sample_step_px']));out=P.copy();disp=np.zeros(len(P));quality=np.zeros(len(P));amb=np.zeros(len(P),bool);valid=np.ones(len(P),bool);grad_strength=np.zeros(len(P));fit_quality=np.zeros(len(P));width=np.full(len(P),np.nan);peak_count=np.zeros(len(P),int)
    for i,profile in enumerate(profiles):
        peaks,mag=_gradient_candidates(profile,ts,float(cfg.get('minimum_gradient',0.)));order=peaks[np.argsort(mag[peaks])[::-1]];peak_count[i]=len(peaks);grad_strength[i]=float(mag[order[0]])
        if len(order)>1:
            amb[i]=mag[order[1]]>=float(cfg['ambiguity_ratio'])*mag[order[0]] and abs(ts[order[1]]-ts[order[0]])>float(cfg['ambiguity_separation_px'])
        best=int(order[0]);loc=float(ts[best]);q=0.
        if method=='M2':q=float(mag[best]/(np.max(mag)+1e-12))
        if method=='M3A':loc=_quadratic_peak(ts,mag,best);q=float(mag[best]/(np.max(mag)+1e-12))
        elif method in ('M3B','M4','M5'):
            loc,q,sig=_erf_fit(ts,profile,loc,float(cfg['erf_fit_half_width_px']));fit_quality[i]=q;width[i]=sig
            if method=='M3B' and (q<float(cfg['erf_min_r2']) or not np.isfinite(sig)):valid[i]=False
        if method=='M4' and predicted_offset is not None:
            prior=float(np.dot(np.asarray(predicted_offset)[i],N[i]));candidate_locs=np.array([_quadratic_peak(ts,mag,int(j)) for j in order[:int(cfg['max_edge_candidates'])]])
            scores=[]
            for loc0 in candidate_locs:
                # Physical prior is soft; a subpixel predicted separation is below resolvable sampling.
                scores.append(-abs(loc0-prior)/float(cfg['m4_prior_scale_px'])+float(mag[np.argmin(abs(ts-loc0))]/(mag[order[0]]+1e-12)))
            loc=float(candidate_locs[int(np.argmax(scores))]);q=float(np.exp(-abs(loc-prior)/float(cfg['m4_prior_scale_px'])))
        if method=='M5':
            q*=frame_conf[i]
            if q<float(cfg['erf_min_r2'])*frame_conf[i]:valid[i]=False
        if amb[i] or frame_conf[i]<float(cfg['min_frame_confidence']):valid[i]=False
        if method in ('M2','M3A','M3B','M4','M5') and valid[i]:disp[i]=loc;out[i]=P[i]+loc*N[i];quality[i]=q*frame_conf[i]
    if method=='M5':
        good=valid&(quality>=float(cfg['m5_min_confidence']))
        if np.any(good):
            med=float(np.median(disp[good]));mad=float(np.median(np.abs(disp[good]-med)))+1e-9;good &= np.abs(disp-med)<=float(cfg['m5_mad_scale'])*1.4826*mad
        valid=good;quality[~valid]=0.;out[~valid]=P[~valid]
    return {'initial_points':P,'refined_points':out,'tangent':T,'normal':N,'normal_displacement_px':disp,'confidence':quality,'valid':valid,'ambiguous':amb,'gradient_strength':grad_strength,'gradient_peak_count':peak_count,'erf_r2':fit_quality,'edge_width_sigma_px':width,'profiles_t':ts,'profiles':profiles,'frame_confidence':frame_conf}
