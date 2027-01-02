from pathlib import Path
import csv, sys
import cv2
import numpy as np
out = Path(__file__).resolve().parent.parent
sys.path.insert(0,str(out.parent))
import do_bien_dang_v4 as v4
from do_bien_dang_v4 import channel, board_mask, find_contours, MIN_AREA, HOLE_MIN
from geometry_v4 import ROOT, load_calibration, marker_origin, plate_corners, plate_samples

ALPHA = 0.424

def segment(img, ch="R"):
    C = channel(img, ch)
    bm = board_mask(img)
    v = C[bm > 0].astype(np.uint8).reshape(-1, 1)
    T0, _ = cv2.threshold(v, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bw = ((C > T0) & (bm > 0)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    border = (bm > 0) & (cv2.erode(bm, np.ones((3, 3), np.uint8)) == 0)
    components = []
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if area < MIN_AREA or (border & (lab == i)).any():
            continue
        pad = 8
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(C.shape[1], x + w + pad), min(C.shape[0], y + h + pad)
        sub = C[y0:y1, x0:x1]
        own = (lab[y0:y1, x0:x1] == i).astype(np.uint8)
        near = cv2.dilate(own, np.ones((11, 11), np.uint8)) > 0
        far = cv2.dilate(own, np.ones((7, 7), np.uint8)) == 0
        core = cv2.erode(own, np.ones((5, 5), np.uint8)) > 0
        if not core.any() or not (near & far).any():
            continue
        bg = np.median(sub[near & far])
        T = bg + ALPHA * (np.median(sub[core]) - bg)
        s2 = np.where(near, sub, sub.min())
        contours = []
        for c in find_contours(s2, T):
            p = c[:, ::-1] + [x0, y0]
            q = p - p[0]
            a = 0.5 * abs(np.dot(q[:, 0], np.roll(q[:, 1], -1)) - np.dot(q[:, 1], np.roll(q[:, 0], -1)))
            if a >= HOLE_MIN:
                contours.append((a, p))
        if not contours:
            continue
        contours.sort(key=lambda z: -z[0])
        outer = contours[0][1]
        inner = [p for a, p in contours[1:] if a > MIN_AREA]
        small = [p for a, p in contours[1:] if HOLE_MIN <= a < 150]
        components.append((i, outer, inner, small, T, [p for _, p in contours]))
    return components, float(T0)


def main():
    K,D,H,size,C = load_calibration()
    assert C[2]==445
    cv2.setNumThreads(2)
    with (out/'H9_anh_phoi_chi_bu_thi_sai/so_sanh.csv').open(encoding='utf-8-sig') as f:
        refs={(r['anh'],r['id']):r for r in csv.DictReader(f)}
    files=sorted((ROOT.parent/'anh_phoi').glob('*.jpg'))
    assert len(files)==45 and len(refs)==74
    rows,details,previews=[],[],{}
    for path in files:
        img=cv2.imread(str(path))
        assert img.shape[1::-1]==size
        origin=marker_origin(img,plate_corners(plate_samples(img))[3])
        assert origin is not None
        parts=[]
        for component in segment(img)[0]:
            record,overlay=v4.fit_component(component,K,D,H,C,True)
            ref=refs[path.stem,str(record['component_id'])]
            assert ref['loai']==record['loai'] and record['status']=='ok'
            parts.append((record,overlay))
            rows.append(dict(anh=path.stem,hieu_chuan='H9',**record))
            item=dict(anh=path.stem,id=ref['id'],ma=ref['ma'],loai=ref['loai'],alpha=ALPHA,T=record['nguong_cuc_bo'])
            dims=('chieu_dai_mm','chieu_rong_mm') if ref['loai']=='chu_nhat' else ('d_ngoai_mm','d_trong_mm')
            errors=[]
            for i,field in enumerate(dims,1):
                std=ref[f'chuan_{i}_mm']
                measurement=record[field]
                err=measurement-float(std) if std else None
                item[f'kt_{i}']=ref[f'kt_{i}']
                item[f'chuan_{i}_mm']=std
                item[f'goc_{i}_mm']=ref[f'sau_{i}_mm']
                item[f'moi_{i}_mm']=measurement
                item[f'e_goc_{i}_mm']=ref[f'e_sau_{i}_mm']
                item[f'e_moi_{i}_mm']=err
                if err is not None:
                    errors.append(err)
            item['dat_goc']=ref['dat_sau']
            item['dat_moi']=int(max(map(abs,errors))<=.5) if len(errors)==2 else None
            details.append(item)
        preview=v4.debug_image(img,parts,origin,'H9 / Cz=445 mm / parallax / T=42.4%')
        previews[path.stem]=cv2.imencode('.png',preview,[cv2.IMWRITE_PNG_COMPRESSION,2])[1]
    known=[r for r in details if r['dat_moi'] is not None]
    assert len(details)==74 and len(known)==72 and len(previews)==45
    assert {(r['anh'],r['id']) for r in details}==set(refs)
    if not all(r['dat_moi'] for r in known):
        print('Not saved',[(r['anh'],r['ma']) for r in known if not r['dat_moi']])
        return
    for k in ['goc','moi']:
        errors=np.array([[float(r[f'e_{k}_{i}_mm']) for i in (1,2)] for r in known])
        print(k, sum(int(r['dat_'+k]) for r in known),np.mean(abs(errors)),np.max(abs(errors)))
    for r in known:
        if r['dat_goc']=='0' or max(abs(r['e_moi_1_mm']),abs(r['e_moi_2_mm']))>.47:
            print(r['anh'],r['ma'],r['e_moi_1_mm'],r['e_moi_2_mm'])
    target=out/'H9_anh_phoi_nguong_424'
    target.mkdir(exist_ok=True)
    v4.write_csv(target/'so_sanh.csv',list(details[0]),details)
    v4.write_csv(target/'ket_qua.csv',v4.FIELDS,rows)
    for name,img in previews.items():
        (target/(name+'_ketqua.png')).write_bytes(img.tobytes())

if __name__=='__main__':
    main()