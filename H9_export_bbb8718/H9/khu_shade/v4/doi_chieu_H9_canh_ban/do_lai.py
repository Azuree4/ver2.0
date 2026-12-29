import sys,csv,cv2,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import geometry_v4 as g
import do_bien_dang_v4 as m
from fit_parts_v4 import circle, fit_part
K,D,H,size,C=g.load_calibration()
out=g.ROOT/'doi_chieu_H9_canh_ban'
out.mkdir(exist_ok=True)
def samples(img):
    left,right,top,tip=g.plate_samples(img)
    green=cv2.inRange(cv2.cvtColor(img,cv2.COLOR_BGR2HSV),(60,90,50),(95,255,255))
    bottom=[]
    for x in range(650,1290,3):
        ys=np.flatnonzero(green[865:950,x])
        if len(ys): bottom.append((x,ys[-1]+865.5))
    return [left,right,top,np.array(bottom).reshape(-1,2)],tip
def plane(s):
    return g.warp(g.undistort(s,K,D),H)
def corners(s):
    l,r,t,b=map(g.line,s)
    return np.array([g.intersection(*pair) for pair in [(l,t),(r,t),(r,b),(l,b)]])


def read(file):
    return list(csv.DictReader((g.ROOT/file).open(encoding='utf-8-sig')))
def write(file,records):
    with (out/file).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
def scan():
    scans={}
    for dataset in ['raw','anh_phoi']:
        for path in sorted((g.ROOT.parent/dataset).glob('*.jpg')):
            img=cv2.imread(str(path))
            sides,tip=samples(img)
            if len(sides[3])<100:
                raise ValueError(path)
            parts,_=m.segment(img)
            scans[path.stem]=(dataset,corners([plane(a) for a in sides]),parts)
    return scans

def reconstruct(scans):
    # Transfer the angle between top and bottom, independent of translation and scale.
    def angle(v):
        return np.arctan2(v[1],v[0])
    angles=[]
    for name,(_,points,_) in scans.items():
        if name=='nen':
            continue
        tl,tr,br,bl=points
        angles.append(angle(br-bl)-angle(tr-tl))
    delta=np.median(angles)
    samples9,tip=samples(cv2.imread(str(g.ROOT/'charuco9x9.jpg')))
    left,right,top=map(lambda pts:g.line(plane(pts)),samples9[:3])
    x,y=top[0]
    normal=np.array([x*np.cos(delta)-y*np.sin(delta),x*np.sin(delta)+y*np.cos(delta)])
    bottom=(normal,float(np.median(plane(tip)@normal)))
    origin=g.intersection(left,bottom)
    target=np.array([g.intersection(left,top),g.intersection(right,top),g.intersection(right,bottom),origin])
    return target,delta,angles

def measure(part,h,c,z):
    _,outer,holes,marks,*_=part
    def mm(p):
        return g.project_to_top_plane(p,K,D,h,c,z)
    model=fit_part(mm(outer),[mm(hole) for hole in holes],[mm(mark) for mark in marks])
    if len(holes)==2:
        ci=model['inner_circle'][0]
        axis=mm(holes[1]).mean(0)-ci
        q=mm(outer)-ci
        arc=q[q@axis<np.cos(np.deg2rad(65))*np.linalg.norm(axis)*np.linalg.norm(q,axis=1)]
        model['d_ngoai_mm']=2*circle(arc)[1]
    keys=('d_ngoai_mm','d_trong_mm') if holes else ('d_ngoai_mm',) if model['loai']=='tron_dac' else ('chieu_dai_mm','chieu_rong_mm')
    return model['center'],np.array([model[k] for k in keys])

def pixel(p,h=H):
    return g.plane_to_pixels(p,K,D,h,C,0)
def run(scans):
    target,angle,angles=reconstruct(scans)
    origin=target[3]
    T=np.eye(3)
    T[:2,2]=-origin
    h9=T@H
    center=C.copy()
    center[:2]-=origin
    goal=target-origin
    print('Angle, origin mm, px',np.degrees(angle),origin,pixel([origin]))
    print('Corners',goal)
    raw={r['anh']:r for r in read('ket_qua_raw_H9_doi_chieu.csv')}
    multi={(r['anh'],int(r['component_id'])):r for r in read('ket_qua_anh_phoi_H9_doi_chieu.csv')}
    detail=[]
    registration=[]
    for name,(ds,pts,parts) in scans.items():
        # Map the four measured corners to the H9 plane after lens correction.
        A,_=cv2.findHomography(pts,goal,0)
        adjusted=A@H
        assert np.max(abs(g.warp(pts,A)-goal))<.0001
        reg=dict(bo=ds,anh=name)
        for key,xy in zip(['A','B','C','O'],pixel(pts)):
            reg[key+'_x_px'],reg[key+'_y_px']=xy
        reg['rong_mm_H9_cu']=np.linalg.norm(pts[1]-pts[0])
        reg['cao_mm_H9_cu']=np.linalg.norm(pts[1]-pts[2])
        reg['lech_O_px']=float(np.linalg.norm(pixel([pts[3]])-pixel([origin])))
        registration.append(reg)
        for part in parts:
            circ=ds=='raw'
            ref=raw[name] if circ else multi[name,part[0]]
            code='CIR' if circ else ref['ma_ghep']
            for mode in ['chua_bu','bu_thi_sai']:
                z=float(ref['z_'+mode+'_mm']) if circ else (float(ref['day_mm']) if mode=='bu_thi_sai' else 0.)
                old=np.array([float(ref['d_'+mode+'_mm'])] if circ else [float(ref[f'{mode}_do_{j}_mm']) for j in [1,2]])
                std=[41.9125] if circ else [float(ref[f'chuan_{j}_mm']) if ref[f'chuan_{j}_mm'] else None for j in [1,2]]
                pos,before=measure(part,H,C,z)
                pos2,after=measure(part,adjusted,center,z)
                assert len(old)==len(before)==len(after)
                for j,(v0,v1,v2,s) in enumerate(zip(old,before,after,std),1):
                    row=dict(bo=ds,anh=name,id=part[0],ma=code,che_do=mode,kich_thuoc='D' if circ else ref[f'kich_thuoc_{j}'],chuan_mm=s,H9_csv_mm=v0,H9_cu_mm=v1,doi_O_mm=v1,H9_bon_canh_mm=v2,tam_x_cu_mm=pos[0],tam_y_cu_mm=pos[1],tam_x_moi_mm=pos2[0],tam_y_moi_mm=pos2[1])
                    for key,v in [('cu',v1),('moi',v2)]:
                        row['sai_so_'+key+'_mm']=v-s if s else None
                    detail.append(row)
    print('baseline diff',max(abs(r['H9_csv_mm']-r['H9_cu_mm']) for r in detail))
    write('kich_thuoc.csv',detail)
    write('goc_ban.csv',registration)
    return detail,registration

def summarize(detail,registration):
    summary=[]
    for ds in ['raw','anh_phoi']:
        for mode in ['chua_bu','bu_thi_sai']:
            for typ in (['CIR'] if ds=='raw' else ['VK','HCN','MB','tat_ca']):
                rows=[r for r in detail if r['bo']==ds and r['che_do']==mode and r['chuan_mm'] and (typ=='tat_ca' or r['ma'].startswith(typ))]
                for key in ['cu','moi']:
                    e=np.array([float(r['sai_so_'+key+'_mm']) for r in rows])
                    groups={}
                    for r,err in zip(rows,e):
                        pair=(r['anh'],r['id'])
                        groups[pair]=max(groups.get(pair,0),abs(err))
                    summary.append(dict(bo=ds,che_do=mode,loai=typ,H9=key,n=len(groups),dat=sum(int(x<=.5) for x in groups.values()),so_do=len(e),MAE_mm=np.mean(abs(e)),RMSE_mm=np.sqrt(np.mean(e**2)),max_abs_mm=max(abs(e)),tb_duong_kinh_mm=np.mean([float(r['chuan_mm']) for r in rows])+e.mean() if ds=='raw' else ''))
                    print(ds,mode,typ,key,len(groups),summary[-1]['dat'],round(np.mean(abs(e)),5),round(max(abs(e)),5))
    write('tong_hop.csv',summary)

def save_geometry(scans):
    target,angle,angles=reconstruct(scans)
    o=target[3]
    shift=np.eye(3)
    shift[:2,2]=-o
    center=C.copy()
    center[:2]-=o
    config=dict(source='charuco9x9.jpg',median_angle_deg=float(np.degrees(angle)),
                origin_H9_px=pixel([[0,0]])[0].tolist(),origin_inferred_px=pixel([o])[0].tolist(),
                inferred_corners_px=pixel(target).tolist(),target_corners_mm=(target-o).tolist(),
                H9_reanchored= (shift@H).tolist(),center_reanchored_mm=center.tolist(),
                note='Experimental four-edge registration only. Use K,D before each matrix. Heights and camera center are nominal after image registration.')
    for ds in ['raw','anh_phoi']:
        pts=[p for name,(group,p,_) in scans.items() if group==ds and name!='nen']
        def slope(v):
            return np.arctan2(v[1],v[0])
        delta=np.median([slope(c-b)-slope(t-a) for a,t,c,b in pts])
        config[ds+'_angle_deg']=float(np.degrees(delta))
    config['images']={}
    for name,(_,src,_) in scans.items():
        A,_=cv2.findHomography(src,target-o,0)
        config['images'][name]=(A@H).tolist()
    g.save_json(out/'H9_thu_nghiem.json',config)
if __name__=='__main__':
    scans=scan()
    save_geometry(scans)
    detail,registration=run(scans)
    summarize(detail,registration)

