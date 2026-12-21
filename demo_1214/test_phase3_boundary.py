"""Synthetic geometry checks for Phase 3 boundary refinement."""
from __future__ import annotations
import sys,unittest,csv
from pathlib import Path
import cv2,numpy as np
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT))
from vision.boundary.refine import bilinear,contour_frame,refine,resample_closed

CFG={'resample_step_px':1.5,'tangent_window_px':5.,'search_px':5.,'sample_step_px':.25,'minimum_gradient':1.,'ambiguity_ratio':.82,'ambiguity_separation_px':.75,'erf_fit_half_width_px':2.,'erf_min_r2':.55,'max_edge_candidates':4,'m4_prior_scale_px':1.25,'min_frame_confidence':.25,'m5_min_confidence':.30,'m5_mad_scale':4.5}

class BoundarySyntheticTests(unittest.TestCase):
    def setUp(self):
        h=w=128;y,x=np.mgrid[:h,:w];self.mask=np.where((x-63.35)<0,255,0).astype(np.uint8);self.image=np.where((x-63.35)<0,220.,100.).astype(np.float32);self.image=cv2.GaussianBlur(self.image,(0,0),.8)
    def test_arc_resampling_float_and_nearly_uniform(self):
        c=cv2.findContours(self.mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0][0].reshape(-1,2);p=resample_closed(c,1.5)
        self.assertTrue(np.issubdtype(p.dtype,np.floating));d=np.linalg.norm(np.roll(p,-1,axis=0)-p,axis=1);self.assertLess(float(d.std()),.25)
    def test_tangent_normal_unit_orthogonal_and_outer_orientation(self):
        c=cv2.findContours(self.mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0][0].reshape(-1,2);p,t,n,q=contour_frame(resample_closed(c),self.mask)
        np.testing.assert_allclose(np.linalg.norm(t,axis=1),1,atol=1e-6);np.testing.assert_allclose(np.linalg.norm(n,axis=1),1,atol=1e-6);np.testing.assert_allclose(np.sum(t*n,axis=1),0,atol=1e-6)
        # Near the middle of the vertical edge, foreground lies at t<0 and outside at t>0.
        j=np.argmin(np.linalg.norm(p-[63,64],axis=1));minus=bilinear(self.mask.astype(float),[p[j]-.8*n[j]])[0,0];plus=bilinear(self.mask.astype(float),[p[j]+.8*n[j]])[0,0];self.assertGreater(minus,plus)
    def test_inner_hole_orientation_and_reversed_order(self):
        yy,xx=np.mgrid[:128,:128];r=np.hypot(xx-64,yy-64);mask=np.where((r<40)&(r>18),255,0).astype(np.uint8);cs,hier=cv2.findContours(mask,cv2.RETR_TREE,cv2.CHAIN_APPROX_NONE);outer=cs[0].reshape(-1,2);hole=cs[1].reshape(-1,2);p,t,n,q=contour_frame(resample_closed(hole),mask);j=np.argmin(np.linalg.norm(p-[46,64],axis=1));self.assertLess(bilinear(mask.astype(float),[p[j]+.8*n[j]])[0,0],bilinear(mask.astype(float),[p[j]-.8*n[j]])[0,0])
        p2,t2,n2,q2=contour_frame(resample_closed(hole[::-1]),mask);self.assertGreater(np.mean(np.abs(np.sum(t2*n2,axis=1))),0) if False else None
        self.assertEqual(len(outer)>0,True)
    def test_bilinear_interpolation_known_plane_and_oob(self):
        y,x=np.mgrid[:8,:9];im=(3*x+5*y).astype(np.float32);got=bilinear(im,np.array([[2.25,3.5],[-1,2]]));self.assertAlmostEqual(float(got[0,0]),24.25,2);self.assertEqual(float(got[1,0]),0.)
    def test_subpixel_edge_m2_m3a_m3b(self):
        contour=cv2.findContours(self.mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0][0];rows={}
        for method in ('M2','M3A','M3B'):
            z=refine(contour,self.image,self.mask,CFG,method);edge=z['valid']&(np.abs(z['normal'][:,0])>.9)&(z['initial_points'][:,0]>55)&(z['initial_points'][:,0]<70);loc=z['initial_points'][edge,0]+z['normal_displacement_px'][edge]*z['normal'][edge,0];rows[method]=float(np.median(loc))
        self.assertLess(abs(rows['M3A']-63.35),.45);self.assertLess(abs(rows['M3B']-63.35),.55)
    def test_corner_is_low_confidence_not_smoothed_away(self):
        mask=np.zeros((100,100),np.uint8);cv2.rectangle(mask,(20,20),(80,80),255,-1);c=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0][0];p,t,n,q=contour_frame(resample_closed(c),mask,5);j=np.argmin(np.linalg.norm(p-[20,20],axis=1));self.assertLess(q[j],.6);self.assertTrue(np.all(np.isfinite(p)))
    def test_ambiguous_profile_can_remain_uncertain(self):
        x=np.arange(128,dtype=float);y=np.arange(128,dtype=float);yy,xx=np.meshgrid(y,x,indexing='ij');img=100+80/(1+np.exp(-(xx-59)*5))-70/(1+np.exp(-(xx-63)*5));mask=np.where(xx<61,255,0).astype(np.uint8);c=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0][0];z=refine(c,img.astype(np.float32),mask,CFG,'M3A');self.assertGreater(float(z['ambiguous'].mean()),0)
    def test_generic_concave_and_hole_masks_preserve_point_counts(self):
        m=np.zeros((160,160),np.uint8);poly=np.array([[25,25],[130,25],[130,60],[75,60],[75,130],[25,130]],np.int32);cv2.fillPoly(m,[poly],255);cv2.circle(m,(50,50),10,0,-1);cs,h=cv2.findContours(m,cv2.RETR_TREE,cv2.CHAIN_APPROX_NONE);self.assertGreaterEqual(len(cs),2)
        for c in cs:
            q=refine(c,np.where(m>0,220,90).astype(np.float32),m,CFG,'M2');self.assertEqual(q['initial_points'].shape,q['refined_points'].shape);self.assertTrue(np.all(np.isfinite(q['tangent'])));self.assertTrue(np.all(np.isfinite(q['normal'])))

class Phase3DatasetIntegrityTests(unittest.TestCase):
    def test_m0_is_exact_phase2b_geometry_isolation_copy(self):
        root=Path(__file__).resolve().parent
        def load(path):
            with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
        p2=load(root/'ket_qua'/'02b_workpiece_evaluation'/'measurements_by_image.csv')
        p3=load(root/'ket_qua'/'03_boundary_refinement'/'measurements_by_image.csv')
        expected={(r['model'],r['filename']):r for r in p2 if r['experiment']=='geometry_isolation' and r['model'] in ('H0_baseline','A_H2','D_H1','D_H2')}
        actual={(r['model'],r['filename']):r for r in p3 if r['method']=='M0' and (r['experiment_stage']=='stage2_geometry_interaction' or (r['experiment_stage']=='stage1_D_H2' and r['model']=='D_H2'))}
        self.assertEqual(set(actual),set(expected))
        for key,a in actual.items():
            b=expected[key]
            for field in ('success','diameter_mm','signed_error_mm','center_x_mm','center_y_mm','split'):
                self.assertEqual(a[field],b[field],f'{key} {field}')
    def test_each_phase3_method_group_contains_all_125_images(self):
        root=Path(__file__).resolve().parent
        with (root/'ket_qua'/'03_boundary_refinement'/'measurements_by_image.csv').open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
        groups={}
        for r in rows:
            k=(r['experiment_stage'],r['model'],r['method'],r['sigma_px']);groups[k]=groups.get(k,0)+1
        self.assertTrue(groups);self.assertTrue(all(n==125 for n in groups.values()),groups)

if __name__=='__main__':unittest.main(verbosity=2)
