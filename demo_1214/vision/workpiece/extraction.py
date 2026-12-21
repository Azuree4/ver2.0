from __future__ import annotations

import cv2
import numpy as np

from ..segmentation.components import connected_components
from ..segmentation.topology import contour_topology
from ..geometry.descriptors import describe
from .models import WorkpieceCandidate
from .quality import assess


def _global(contour, offset):
    out=contour.astype(np.float64).copy(); out[:,:,0]+=offset[0]; out[:,:,1]+=offset[1]
    return out


def _to_mm(contours, H, optical_xy, height, thickness):
    if H is None: return None
    p=np.asarray(contours,np.float64).reshape(-1,1,2)
    bed=cv2.perspectiveTransform(p,H).reshape(-1,2)
    if thickness is not None and height and height > thickness:
        foot=np.asarray(optical_xy,np.float64)
        bed=foot+(bed-foot)*((height-thickness)/height)
    return bed

def _poly_area(points):
    p=np.asarray(points,np.float64).reshape(-1,2)
    return float(abs(np.dot(p[:,0],np.roll(p[:,1],-1))-np.dot(p[:,1],np.roll(p[:,0],-1)))*.5)

def _poly_perimeter(points):
    p=np.asarray(points,np.float64).reshape(-1,2)
    return float(np.linalg.norm(np.roll(p,-1,axis=0)-p,axis=1).sum())


def extract_workpieces(binary_mask: np.ndarray, roi: np.ndarray, config: dict,
                       frame_id: str = "frame", H: np.ndarray | None = None,
                       optical_xy: tuple[float,float] | None = None,
                       camera_height_mm: float | None = None) -> list[WorkpieceCandidate]:
    p=config.get("instances",{}); conn=int(p.get("foreground_connectivity",8))
    min_area=int(p.get("min_component_area_px",1)); possible_noise=int(p.get("possible_noise_below_px",16)); thickness=p.get("workpiece_thickness_mm",2.0)
    comps=connected_components(binary_mask,conn,min_area)
    candidates=[]
    for ordinal,comp in enumerate(comps,1):
        x,y,w,h=comp["bbox_xywh"]
        outside=cv2.dilate((roi==0).astype(np.uint8),np.ones((3,3),np.uint8))>0
        global_mask=np.zeros(binary_mask.shape,np.uint8); global_mask[y:y+h,x:x+w]=comp["mask_local"]
        roi_contact=bool(np.any((global_mask>0)&outside))
        topo=contour_topology(comp["mask_local"])
        desc=describe(comp["mask_local"],comp,topo)
        flags=[]
        # A component with many perimeter contacts relative to its size may represent a merged pair;
        # retain it and report the diagnostic rather than splitting without evidence.
        touch_suspect=bool(desc["circularity"] is not None and desc["circularity"] < 0.15 and comp["area_px"]>min_area)
        status,flags=assess(comp,topo,{"touching_suspect":touch_suspect},roi_contact,possible_noise)
        offset=comp["offset_xy"]
        outer=_global(topo["contours"][topo["outer_index"]],offset) if topo["outer_index"] is not None else None
        inner=[_global(topo["contours"][i],offset) for i in topo["hole_indices"]]
        all_geometry={"pixel":desc,"outer_contour_mm":None,"inner_contours_mm":None,
                      "outer_area_mm2":None,"hole_areas_mm2":None,"inner_perimeters_mm":None,
                      "material_area_mm2":None,"outer_perimeter_mm":None,"total_inner_perimeter_mm":None}
        if H is not None:
            if optical_xy is None: optical_xy=(0.,0.)
            outer_mm=_to_mm(outer,H,optical_xy,camera_height_mm,thickness) if outer is not None else None
            inner_mm=[_to_mm(c,H,optical_xy,camera_height_mm,thickness).tolist() for c in inner]
            if outer_mm is not None:
                all_geometry["outer_contour_mm"]=outer_mm.tolist()
                all_geometry["outer_perimeter_mm"]=_poly_perimeter(outer_mm)
                a=_poly_area(outer_mm)
                hole_areas=[_poly_area(c) for c in inner_mm]
                hole_perimeters=[_poly_perimeter(c) for c in inner_mm]
                all_geometry["outer_area_mm2"]=a
                all_geometry["hole_areas_mm2"]=hole_areas
                all_geometry["inner_perimeters_mm"]=hole_perimeters
                all_geometry["total_inner_perimeter_mm"]=float(sum(hole_perimeters))
                all_geometry["material_area_mm2"]=float(a-sum(hole_areas))
            all_geometry["inner_contours_mm"]=inner_mm
            if thickness is None: flags.append("THICKNESS_UNCOMPENSATED")
            if p.get("geometry_model","H0") != "H0": flags.append("UNREGISTERED_GEOMETRY_RESEARCH_FRAME")
        if topo["reconstruction_iou"] < .999: flags.append("MASK_CONTOUR_RECONSTRUCTION_DIFFERENCE")
        candidates.append(WorkpieceCandidate(
            object_id=f"{frame_id}:obj{ordinal:03d}",component_label=comp["label"],frame_id=frame_id,
            bbox_px=[x,y,w,h],mask_local=comp["mask_local"],mask_offset_px=[x,y],
            outer_contour_px=outer,inner_contours_px=inner,contour_hierarchy=topo["hierarchy"],
            hole_count=len(topo["hole_indices"]),geometry=all_geometry,
            geometry_model_id=(f"{p.get('geometry_model','H0')}_nominal" if H is not None else "pixel_only"),
            coordinate_frame=p.get("coordinate_frame","machine_H0_nominal" if H is not None else "undistorted_image_px"),
            workpiece_thickness_mm=thickness,touches_image_border=comp["touches_image_border"],
            touches_workspace_border=roi_contact,quality_status=status,quality_flags=list(dict.fromkeys(flags)),
            diagnostics={"material_area_px":comp["area_px"],"centroid_px":list(comp["centroid_px"]),
                         "contour_reconstruction_iou":topo["reconstruction_iou"],
                         "reconstruction_changed_pixels":topo["reconstruction_changed_pixels"],
                         "euler_characteristic":topo["euler_characteristic"],"connectivity":conn,
                         "component_count_in_frame":len(comps),"touching_suspect":touch_suspect,
                         "roi_contact":roi_contact}))
    return candidates
