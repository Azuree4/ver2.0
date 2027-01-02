from pathlib import Path
import json
import cv2 as cv
import numpy as np

root = Path(__file__).resolve().parent
size = (1920, 1080)
ar = cv.aruco
old_file = root.parent / 'camera_calibration_KD_reference.json'
ref = json.loads(old_file.read_text(encoding='utf-8-sig'))
old = np.array(ref['camera_matrix']), np.array(ref['distortion_coefficients'])
board = ar.CharucoBoard((9,9),30,22,ar.getPredefinedDictionary(ar.DICT_5X5_50))

# Board IDs define physical axes even when the target is rotated.
measurement_frame = 'Anh homo'
span = (179.68,180.62)
pitch = np.array(span if measurement_frame=='Anh homo' else span[::-1])/6
description = dict(squares_x=9,squares_y=9,nominal_square_mm=30,nominal_marker_mm=22,
                   dictionary='DICT_5X5_50',measurement_frame=measurement_frame,
                   six_cells_horizontal_vertical_mm=span,pitch_board_xy_mm=pitch.tolist())

def measured(views):
    return [(p,(xyz*[pitch[0]/30,pitch[1]/30,1]).astype('f'),uv) for p,xyz,uv in views]

def detect(files, target=board):
    det = ar.CharucoDetector(target)
    result = []
    for p in files:
        img = cv.imread(str(p))
        if img.shape[1::-1] != size:
            raise ValueError(p)
        uv, ids, _, _ = det.detectBoard(img)
        if ids is None or len(ids)<6:
            raise ValueError(p)
        result.append((p, target.getChessboardCorners()[ids.ravel()], uv.reshape(-1,2)))
    return result

def fit(views, flags=0):
    _, obj, uv = zip(*views)
    rms, K, D, _, _ = cv.calibrateCamera(obj,uv,size,None,None,flags=flags|cv.CALIB_USE_LU,
        criteria=(cv.TERM_CRITERIA_COUNT+cv.TERM_CRITERIA_EPS,100,1e-9))
    return (K,D.ravel()),rms

def pose(view,kd):
    _, obj, uv = view
    obj, uv = obj.astype(float),uv.astype(float)
    ok,r,t = cv.solvePnP(obj,uv,*kd)
    if not ok:
        raise ValueError(view[0])
    error = cv.projectPoints(obj,r,t,*kd)[0].reshape(-1,2)-uv
    return np.linalg.norm(error,axis=1),r,t

def rms(e):
    return float(np.sqrt(np.mean(np.square(e))))

def load():
    return [detect(sorted((root/name).glob('*.jpg'))) for name in ('Anh calib 2','Anh homo')]

def save(name,data):
    (root/name).write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8')

def und(x,kd):
    return cv.undistortPoints(np.asarray(x,float).reshape(-1,1,2),*kd,P=kd[0]).reshape(-1,2)

def warp(x,H):
    return cv.perspectiveTransform(np.asarray(x,float).reshape(-1,1,2),H).reshape(-1,2)

def grid(view,kd):
    _,obj,uv = view
    points = und(uv,kd)
    xy = obj[:,:2]
    H = cv.findHomography(points,xy,0)[0]
    e = np.linalg.norm(warp(points,H)-xy,axis=1)
    held = []
    for i in range(4):
        test = np.arange(len(xy))%4==i
        h = cv.findHomography(points[~test],xy[~test],0)[0]
        held.extend(np.linalg.norm(warp(points[test],h)-xy[test],axis=1))
    return H,dict(rms=rms(e),max=float(max(e)),held_out_rms=rms(held))

def compare(views,nominal):
    # Consecutive exposures are held out together.
    errors = [[],[],[]]
    rows = []
    for group in np.array_split(np.arange(len(views)),5):
        train = [v for i,v in enumerate(views) if i not in group]
        trial = fit(train)[0]
        baseline = fit([v for i,v in enumerate(nominal) if i not in group])[0]
        for i in group:
            row = [views[i][0].name,len(views[i][1])]
            for j,u in enumerate([old,trial,baseline]):
                e = pose(views[i],u)[0]
                errors[j].extend(e)
                row.append(rms(e))
            rows.append(row)
    import csv
    with (root/'validation.csv').open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['file','corners','old_px','v5_held_out_px','nominal_KD_held_out_px'])
        w.writerows(rows)
    return dict(old_px=rms(errors[0]),v5_px=rms(errors[1]),nominal_KD_px=rms(errors[2]),wins=sum(a<b for _,_,b,a,_ in rows))

def stability(views,n):
    rng = np.random.default_rng(42)
    params, maps = [],[]
    pixels = np.mgrid[600:1351:50,160:911:50].reshape(2,-1).T
    for _ in range(50):
        K,D = fit([views[i] for i in rng.choice(len(views),n,replace=False)])[0]
        params.append([K[0,0],K[1,1],*K[:2,2],*D])
        maps.append(und(pixels,(K,D)))
    return dict(n=n,sd=dict(zip('fx fy cx cy k1 k2 p1 p2 k3'.split(),np.std(params,axis=0,ddof=1).tolist())),
                table_rms_spread_px=rms(np.linalg.norm(maps-np.mean(maps,axis=0),axis=2)))

def register(img,H,kd,height):
    # Only the upper-left corner and the upper edge remain exposed.
    mask = cv.inRange(cv.cvtColor(img,cv.COLOR_BGR2HSV),(55,50,40),(105,255,255))
    top, left = [],[]
    for x in [*range(600,760), *range(1100,1320)]:
        y = np.flatnonzero(mask[150:167,x])
        if len(y)>=2:
            top.append((x,y[0]+149.5))
    for y in range(164,215):
        x = np.flatnonzero(mask[y,586:598])
        if len(x):
            left.append((x[0]+585.5,y))
    if len(top)<200 or len(left)<8:
        raise ValueError((len(top),len(left)))
    a,b = [warp(und(s,kd),H) for s in (top,left)]
    ex = cv.fitLine(a.astype('f'),cv.DIST_HUBER,0,.001,.001).ravel()[:2].astype(float)
    ex /= np.linalg.norm(ex)
    if ex[0]<0:
        ex *= -1
    ey = np.array([ex[1],-ex[0]])
    B = np.eye(3)
    B[:2,:2] = [ex,ey]
    B[:2,2] = [-np.median(b@ex),height-np.median(a@ey)]
    return B, top+left

def main():
    nominal,raw_homos = load()
    nominal_kd = fit(nominal)[0]
    views,homos = measured(nominal),measured(raw_homos)
    kd,err = fit(views)
    K,D = kd
    name = old_file.name
    save(name,dict(camera_matrix=K.tolist(),distortion_coefficients=D.tolist(),image_width=size[0],
        image_height=size[1],rms_reprojection_error_px=err,opencv_version=cv.__version__,
        board=description,
        images_used=[p.name for p,_,_ in views],total_corners=sum(len(x) for _,x,_ in views)))
    folder = root/'undistorted_calib'
    folder.mkdir(exist_ok=True)
    maps = cv.initUndistortRectifyMap(K,D,None,K,size,cv.CV_16SC2)
    for p,_,_ in views:
        corrected = cv.remap(cv.imread(str(p)),*maps,cv.INTER_LINEAR)
        if not cv.imwrite(str(folder/p.name),corrected,[cv.IMWRITE_JPEG_QUALITY,97]):
            raise IOError(p)
    v4 = root.parent/'v4'
    prev = measured(detect([v4/'charuco9x9.jpg']))[0]
    corners = json.loads((v4/'homography_machine.json').read_text())['registration']['plate_corners_raw_px']
    tl,tr,br,bl = warp(und(corners,kd),grid(prev,kd)[0])
    height = float(np.linalg.norm((tl+tr-br-bl)/2))
    out = root/'homo'
    out.mkdir(exist_ok=True)
    summary = {}
    for view in homos:
        p,x,y = view
        if len(x)!=64:
            raise ValueError(p)
        img = cv.imread(str(p))
        H,stats = grid(view,kd)
        B,samples = register(img,H,kd,height)
        M = B@H
        M /= M[2,2]
        obj = np.column_stack((warp(x[:,:2],B),np.zeros(len(x))))
        e,r,t = pose((p,obj,y),kd)
        C = -cv.Rodrigues(r)[0].T@t.ravel()
        axes = warp([[0,0],[50,0],[0,50]],np.linalg.inv(M))
        rays = np.column_stack([axes,np.ones(3)])@np.linalg.inv(K).T
        raw = cv.projectPoints(rays,np.zeros(3),np.zeros(3),K,D)[0].reshape(-1,2)
        w,h = 9*pitch
        grid_xy = warp([[0,0],[w,0],[w,h],[0,h]],B)
        data = dict(source_image=p.relative_to(root).as_posix(),image_size=size,z_mm=0,camera_calibration=name,
            charuco=description,
            homography_undistorted_pixel_to_machine_mm=M.tolist(),board_to_machine=B.tolist(),
            homography_undistorted_pixel_to_board_mm=H.tolist(),fit_error_all_mm=stats,
            pose=dict(camera_center_C_xyz_mm=C.tolist(),rvec=r.ravel().tolist(),t_mm=t.ravel().tolist(),
                      reprojection_px=dict(rms=rms(e),max=float(max(e)))),
            registration=dict(origin_raw_px=raw[0].tolist(),grid_corners_machine_mm=grid_xy.tolist(),
                method='Estimated from green top and left edges, plate height inferred from v4 using v5 intrinsics',
                estimated_plate_height_mm=height))
        save(p.stem+'.json',data)
        if p==homos[-1][0]:
            save('homography_machine.json',data)
        summary[p.name]=dict(nominal_KD_pose_px=rms(pose(view,nominal_kd)[0]),nominal_KD_mm=grid(view,nominal_kd)[1],old_mm=grid(view,old)[1],v5_mm=stats,old_pose_px=rms(pose(view,old)[0]),
                             v5_pose_px=rms(e),C=C.tolist(),origin=raw[0].tolist())
        if not cv.imwrite(str(out/(p.stem+'_undistorted.png')),cv.undistort(img,K,D,None,K)):
            raise IOError(p)
        for u,v in y:
            cv.circle(img,(round(u),round(v)),4,(0,255,255),1)
        for u,v in samples:
            cv.circle(img,(int(u),int(v)),1,(0,255,255),-1)
        o,X,Y = np.rint(raw).astype(int)
        for end,label in [(o,'O est.'),(X,'+X'),(Y,'+Y')]:
            cv.arrowedLine(img,o,end,(255,0,255),2)
            cv.putText(img,label,end,0,.7,(20,30,230),2)
        if not cv.imwrite(str(out/(p.stem+'_debug.jpg')),img):
            raise IOError(p)
    earlier = detect([root.parent.parent/'Anh_calib'/p for p in ref['images_used']],
                     ar.CharucoBoard((10,7),25,18,ar.getPredefinedDictionary(ar.DICT_4X4_50)))
    report = dict(homo=summary,validation=compare(views,nominal),old15=stability(earlier,15),
                  new15=stability(views,15),new30=stability(views,30))
    save('comparison.json',report)
    print(report)

if __name__=='__main__':
    main()

