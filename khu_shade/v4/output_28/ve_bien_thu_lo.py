"""Plot the measured image contours for the 0.5 px radial offset experiment."""
import csv
import zipfile
from thu_bien_1px import OUT, ROOT, cv2, np, v4, load_calibration, plane_to_pixels, project_to_top_plane, circle

def main():
    cv2.setNumThreads(2)
    K,D,H,_,C=load_calibration()
    dest=OUT/"bien_thu_lo_05px"
    dest.mkdir(exist_ok=True)
    with (OUT/"thu_bien_1px.csv").open(encoding="utf-8-sig") as stream:
        rings=[r for r in csv.DictReader(stream) if r["loai"]=="vanh_khuyen"]
    tiles=[]
    for name in sorted({r["anh"] for r in rings}):
        img=cv2.imread(str(ROOT.parent/"anh_phoi"/(name+".jpg")))
        parts={str(p[0]):p for p in v4.segment(img)[0]}
        for row in [r for r in rings if r["anh"]==name]:
            idx=row["id"]
            outer,hole=parts[idx][1],parts[idx][2][0]
            z=float(row["z_mm"])
            def mm(p):
                return project_to_top_plane(p,K,D,H,C,z)
            center=plane_to_pixels([circle(mm(hole))[0]],K,D,H,C,z)[0]
            delta=hole-center
            new=hole-.5*delta/np.linalg.norm(delta,axis=1)[:,None]
            before,after=[2*circle(mm(curve))[1] for curve in (hole,new)]
            np.testing.assert_allclose([before,after],[float(row["sau_2_mm"]),float(row["thu_lo_nua_px_mm"])],rtol=0,atol=1e-6)
            def panel(point,side,scale,compare):
                x,y=np.rint(point).astype(int)-side//2
                crop=img[y:y+side,x:x+side]
                assert crop.shape[:2]==(side,side)
                canvas=cv2.resize(crop,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
                def draw(curve,color,width):
                    xy=((curve-[x,y]+.5)*scale-.5)*16
                    cv2.polylines(canvas,[np.rint(xy).astype(np.int32)],False,color,width,cv2.LINE_AA,4)
                draw(outer,(255,245,40),2)
                if compare:
                    draw(hole,(20,145,255),2)
                draw(new,(255,35,240),2)
                return canvas
            image=panel(center,180,4,False)
            caption=f"{name}  /  {row['ma']}  ID {idx}    D = {after:.3f} mm"
            cv2.putText(image,caption,(15,31),0,.7,(18,18,18),4,cv2.LINE_AA)
            cv2.putText(image,caption,(15,31),0,.7,(255,255,255),2,cv2.LINE_AA)
            assert cv2.imwrite(str(dest/f"{name}_{idx}.png"),image)
            if row["dat_sau"]=="0":
                tile=np.full((406,740,3),28,np.uint8)
                tile[40:400,4:364]=panel(center,180,2,False)
                tile[40:400,374:734]=panel(hole[np.argmax(hole[:,0])],18,20,True)
                cv2.putText(tile,f"{name}   {row['ma']}  #{idx}     {before:.3f} -> {after:.3f} mm      20x",(12,27),0,.66,(245,245,245),1,cv2.LINE_AA)
                tiles.append(tile)
    assert len(tiles)==4 and len(rings)==22
    sheet=np.vstack([np.hstack(tiles[:2]),np.hstack(tiles[2:])])
    assert cv2.imwrite(str(dest/"MIX2_MIX5.png"),sheet)
    with zipfile.ZipFile(OUT/"bien_thu_lo_05px.zip","w") as archive:
        for file in sorted(dest.glob("*.png")):
            archive.write(file,file.name)
    print(len(rings))

if __name__=="__main__":
    main()
