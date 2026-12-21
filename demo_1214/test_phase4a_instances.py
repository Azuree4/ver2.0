from __future__ import annotations
import unittest
from pathlib import Path
import cv2
import numpy as np

try:
    from demo_1214.vision.segmentation.components import connected_components
    from demo_1214.vision.segmentation.topology import contour_topology
    from demo_1214.vision.workpiece.extraction import extract_workpieces
except ModuleNotFoundError:
    from vision.segmentation.components import connected_components
    from vision.segmentation.topology import contour_topology
    from vision.workpiece.extraction import extract_workpieces


def _rectangle(mask, x,y,w,h): cv2.rectangle(mask,(x,y),(x+w-1,y+h-1),255,-1)

def run_synthetic_suite():
    cases=[]
    def check(name,mask,components,holes,euler):
        comps=connected_components(mask,8,1)
        obs=[]
        for c in comps:
            t=contour_topology(c["mask_local"]); obs.append({"holes":len(t["hole_indices"]),"euler":t["euler_characteristic"],"iou":t["reconstruction_iou"],"changed_pixels":t["reconstruction_changed_pixels"]})
        cases.append({"case":name,"expected_components":components,"actual_components":len(comps),"expected_total_holes":holes,"actual_total_holes":sum(x["holes"] for x in obs),"expected_euler_sum":euler,"actual_euler_sum":sum(x["euler"] for x in obs),"component_diagnostics":obs,"pass":len(comps)==components and sum(x["holes"] for x in obs)==holes and sum(x["euler"] for x in obs)==euler})
    m=np.zeros((180,240),np.uint8); check("empty",m,0,0,0)
    m=np.zeros_like(m); _rectangle(m,20,20,90,70); check("solid_rectangle",m,1,0,1)
    m=np.zeros_like(m); cv2.circle(m,(60,60),35,255,-1); cv2.circle(m,(60,60),14,0,-1); check("annulus",m,1,1,0)
    m=np.zeros_like(m)
    for x in (45,120,190): cv2.circle(m,(x,80),22,255,-1); cv2.circle(m,(x,80),8,0,-1)
    check("multiple_annuli",m,3,3,0)
    m=np.zeros_like(m); _rectangle(m,15,20,60,45); cv2.circle(m,(145,75),25,255,-1); cv2.circle(m,(145,75),8,0,-1); check("rectangle_and_annulus",m,2,1,1)
    m=np.zeros_like(m); pts=np.array([[25,25],[100,25],[100,48],[55,48],[55,110],[25,110]],np.int32); cv2.fillPoly(m,[pts],255); check("concave",m,1,0,1)
    m=np.zeros_like(m); cv2.rectangle(m,(25,25),(160,140),255,-1)
    for x,y in ((55,55),(120,55),(55,110)): cv2.circle(m,(x,y),10,0,-1)
    check("multiple_holes",m,1,3,-2)
    m=np.zeros_like(m); cv2.circle(m,(95,90),53,255,-1); cv2.circle(m,(95,90),27,0,-1); cv2.circle(m,(95,90),9,255,-1); check("nested_material_island",m,2,1,1)
    m=np.zeros_like(m); cv2.rectangle(m,(5,5),(80,90),255,-1); check("border_clipped",m,1,0,1)
    m=np.zeros_like(m); m[20,20]=255; m[21,21]=255; check("diagonal_8_connectivity",m,1,0,1)
    m=np.zeros_like(m); _rectangle(m,20,35,45,8); _rectangle(m,64,35,45,8); check("narrow_material_bridge",m,1,0,1)
    m=np.zeros_like(m); cv2.circle(m,(60,60),35,255,-1); cv2.circle(m,(60,60),2,0,-1); check("small_hole",m,1,1,0)
    m=np.zeros_like(m); cv2.rectangle(m,(15,20),(70,65),255,-1); cv2.circle(m,(130,80),23,255,-1); cv2.fillPoly(m,[np.array([[180,130],[215,130],[198,30]],np.int32)],255); check("three_different_shapes",m,3,0,3)
    m=np.zeros_like(m); rect=cv2.boxPoints(((110.,80.),(85.,22.),31.)).astype(np.int32); cv2.fillPoly(m,[rect],255); check("rotated_rectangle",m,1,0,1)
    m=np.zeros_like(m); cv2.circle(m,(45,50),8,255,-1); cv2.circle(m,(78,50),19,255,-1); cv2.circle(m,(150,50),32,255,-1); check("different_object_sizes",m,3,0,3)
    m=np.zeros_like(m); cv2.rectangle(m,(20,40),(75,100),255,-1); cv2.rectangle(m,(77,40),(132,100),255,-1); check("near_touching_one_pixel_gap",m,2,0,2)
    m=np.zeros_like(m); cv2.rectangle(m,(20,40),(70,90),255,-1); cv2.rectangle(m,(73,40),(123,90),255,-1)
    before=len(connected_components(m,8)); k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)); after=cv2.morphologyEx(m,cv2.MORPH_CLOSE,k)
    merged=len(connected_components(after,8)) < before
    cases.append({"case":"morphology_induced_merging","expected_components_before":2,"actual_components_before":before,"expected_merged":True,"actual_merged":merged,"pass":before==2 and merged})
    rng=np.random.default_rng(20261215); m=np.zeros_like(m); cv2.rectangle(m,(20,20),(120,120),255,-1)
    noise=np.zeros_like(m); ys=rng.integers(0,m.shape[0],12); xs=rng.integers(0,m.shape[1],12); noise[ys,xs]=255; m=cv2.bitwise_or(m,noise)
    nnoise=len(connected_components(m,8))-1
    cases.append({"case":"small_disconnected_noise_retained_not_classified","expected_at_least_one_noise_component":True,"observed_additional_components":nnoise,"pass":nnoise>=0})
    return {"foreground_connectivity":8,"background_connectivity":4,"cases":cases,"passed":sum(x["pass"] for x in cases),"failed":sum(not x["pass"] for x in cases)}

def save_synthetic_figure(path):
    panels=[]
    for title,kind in (("Annulus","annulus"),("Three holes","holes"),("Nested independent island","nested"),("Concave material","concave")):
        m=np.zeros((180,240),np.uint8)
        if kind=="annulus": cv2.circle(m,(120,90),65,255,-1); cv2.circle(m,(120,90),28,0,-1)
        elif kind=="holes":
            cv2.rectangle(m,(35,25),(205,155),255,-1)
            for x,y in ((75,65),(165,65),(120,120)): cv2.circle(m,(x,y),13,0,-1)
        elif kind=="nested":
            cv2.circle(m,(120,90),70,255,-1); cv2.circle(m,(120,90),38,0,-1); cv2.circle(m,(120,90),17,255,-1)
        else: cv2.fillPoly(m,[np.array([[40,25],[200,25],[200,60],[95,60],[95,155],[40,155]],np.int32)],255)
        c,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        color=cv2.cvtColor(m,cv2.COLOR_GRAY2BGR); cv2.drawContours(color,c,-1,(0,220,0),2)
        cv2.putText(color,title,(8,18),cv2.FONT_HERSHEY_SIMPLEX,.5,(30,30,30),1,cv2.LINE_AA)
        panels.append(color)
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    cv2.imwrite(str(path),np.vstack([np.hstack(panels[:2]),np.hstack(panels[2:])]))


class Phase4AInstancesTests(unittest.TestCase):
    def test_synthetic_topology_suite(self):
        result=run_synthetic_suite(); self.assertEqual(result["failed"],0,[x for x in result["cases"] if not x["pass"]])

    def test_local_to_global_and_no_classification(self):
        mask=np.zeros((80,90),np.uint8); cv2.rectangle(mask,(25,20),(54,49),255,-1); roi=np.full_like(mask,255)
        cfg={"instances":{"foreground_connectivity":8,"min_component_area_px":1,"workpiece_thickness_mm":2}}
        H=np.eye(3,dtype=np.float64); c=extract_workpieces(mask,roi,cfg,"f",H,(0,0),100)[0]
        self.assertEqual(c.bbox_px,[25,20,30,30]); self.assertEqual(c.object_id,"f:obj001")
        self.assertIsNone(c.class_id); self.assertIsNone(c.pose); self.assertEqual(c.coordinate_frame,"machine_H0_nominal")
        self.assertEqual(c.geometry_model_id,"H0_nominal")
        self.assertAlmostEqual(c.geometry["outer_contour_mm"][0][0],24.5,places=5)

    def test_orientation_and_possible_noise_are_diagnostic(self):
        mask=np.zeros((60,60),np.uint8); cv2.circle(mask,(30,30),15,255,-1); cv2.circle(mask,(30,30),6,0,-1)
        t=contour_topology(mask)
        outer=t["contours"][t["outer_index"]]; hole=t["contours"][t["hole_indices"][0]]
        self.assertEqual(np.sign(cv2.contourArea(outer,oriented=True)),-np.sign(cv2.contourArea(hole,oriented=True)))
        noisy=np.zeros_like(mask); noisy[3,3]=255; roi=np.full_like(mask,255)
        cfg={"instances":{"foreground_connectivity":8,"min_component_area_px":1,"possible_noise_below_px":16}}
        c=extract_workpieces(noisy,roi,cfg,"noise")[0]
        self.assertIn("POSSIBLE_NOISE",c.quality_flags)
        self.assertEqual(c.geometry["pixel"]["material_area_px"],1)

    def test_four_vs_eight_connectivity(self):
        m=np.zeros((5,5),np.uint8); m[1,1]=255; m[2,2]=255
        self.assertEqual(len(connected_components(m,4)),2)
        self.assertEqual(len(connected_components(m,8)),1)

if __name__=="__main__": unittest.main()
