import cv2
import numpy as np


def draw_workpieces(image, candidates):
    out=image.copy()
    for c in candidates:
        if c.outer_contour_px is not None:
            cv2.drawContours(out,[np.rint(c.outer_contour_px).astype(np.int32)],-1,(0,220,0),2)
        for contour in c.inner_contours_px:
            cv2.drawContours(out,[np.rint(contour).astype(np.int32)],-1,(255,80,0),2)
        x,y,w,h=c.bbox_px
        color=(0,0,255) if c.quality_flags else (0,180,0)
        cv2.rectangle(out,(x,y),(x+w,y+h),color,1)
        cx,cy=c.diagnostics["centroid_px"]
        cv2.circle(out,(round(cx),round(cy)),3,(255,0,255),-1)
        label=f"{c.object_id.rsplit(':',1)[-1]} {c.quality_status}"
        ty=max(18,y-7); (tw,th),_=cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,.5,1)
        cv2.rectangle(out,(x,ty-th-4),(x+tw+4,ty+3),(25,25,25),-1)
        cv2.putText(out,label,(x+2,ty),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1,cv2.LINE_AA)
    return out
