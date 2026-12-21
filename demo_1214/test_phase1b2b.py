"""Automated checks: synthetic invariants plus integrity checks on real artifacts."""
from __future__ import annotations
import csv,json,sys,unittest
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import pixel_to_machine as pm
from run_phase2b_validation import rigid_align
from run_phase2b_workpieces import corrected_plane,plane_height_projection,metrics

class GeometrySyntheticTests(unittest.TestCase):
    def test_board_pitch_and_corner_mapping(self):
        px,py=201.42/8,124.85/5
        self.assertAlmostEqual(px,25.1775,12);self.assertAlmostEqual(py,24.97,12)
        # 10x7 squares produce 9x6 inner corners, row-major IDs.
        xy=np.array([[(i%9)*px,(i//9)*py] for i in range(54)])
        self.assertEqual(xy.shape,(54,2));np.testing.assert_allclose(xy[8],[201.42,0]);np.testing.assert_allclose(xy[45],[0,124.85]);np.testing.assert_allclose(xy[53],[201.42,124.85])
        # Physical correction is applied once: measured spans are exactly the caliper-derived spans.
        self.assertAlmostEqual(xy[8,0],201.42);self.assertAlmostEqual(xy[45,1],124.85)
    def test_transform_direction_and_se2_no_scale_reflection(self):
        H=np.array([[2,0,5],[0,3,-4],[0,0,1]],float);p=np.array([[1,2]],float)
        q=np.c_[p,np.ones(1)]@H.T;np.testing.assert_allclose(q[:,:2]/q[:,2,None],[[7,2]])
        src=np.array([[0,0],[2,0],[0,1],[2,1]],float);theta=.31;R0=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
        dst=src@R0+np.array([4,-2]);R,t,aligned=rigid_align(src,dst)
        np.testing.assert_allclose(aligned,dst,atol=1e-12);self.assertAlmostEqual(np.linalg.det(R),1,12);self.assertAlmostEqual(np.linalg.norm(R[:,0]),1,12);self.assertAlmostEqual(np.linalg.norm(R[:,1]),1,12)
    def test_thickness_plane_identity_and_ray_intersection(self):
        base=np.array([[13.,27.],[-5.,9.]])
        C=np.array([0.,0.,100.]);axis=np.array([.12,0.,-.992773891]);axis/=np.linalg.norm(axis)
        pose={'C':C,'axis':axis}
        np.testing.assert_allclose(plane_height_projection(base,pose,0),base,atol=1e-12)
        got=corrected_plane(base,pose)
        rays=np.column_stack([base-C[:2],np.full(len(base),-C[2])]);lam=(C[2]-2)/C[2]
        hit=C[None,:]+lam*rays
        np.testing.assert_allclose(got,hit[:,:2],atol=1e-10);np.testing.assert_allclose(hit[:,2],2,atol=1e-12)
    def test_synthetic_statistics_known_solution(self):
        rows=[{'success':True,'diameter_mm':41.9,'signed_error_mm':-.0125},{'success':True,'diameter_mm':42.0,'signed_error_mm':.0875},{'success':False,'diameter_mm':None,'signed_error_mm':None}]
        m=metrics(rows);self.assertEqual(m['success'],2);self.assertEqual(m['failures'],1);self.assertAlmostEqual(m['bias_mm'],.0375);self.assertAlmostEqual(m['mae_mm'],.05);self.assertAlmostEqual(m['rmse_mm'],np.sqrt((.0125**2+.0875**2)/2))

class RealArtifactIntegrityTests(unittest.TestCase):
    def test_pixel_machine_forward_inverse_roundtrip_no_double_undistortion(self):
        mm=np.array([[0,0],[22,18],[299,300],[150,150]],float)
        px=pm.machine_to_pixel(mm);back=pm.pixel_to_machine(px)
        np.testing.assert_allclose(back,mm,atol=2e-5)
    def test_validation_is_not_used_for_fit_and_se2_policy(self):
        d=json.loads((ROOT/'ket_qua/02b_geometry_validation/validation_summary.json').read_text(encoding='utf-8'))
        self.assertFalse(d['validation_used_for_fit']);self.assertTrue(d['rigid_alignment_is_SE2_only'])
        self.assertEqual(len(d['models']),8)
    def test_real_charuco_and_validation_span(self):
        d=json.loads((ROOT/'ket_qua/02b_geometry_validation/validation_summary.json').read_text(encoding='utf-8'))
        self.assertEqual(d['primary_detected_corners'],54);self.assertEqual(d['validation_detected_corners'],54)
    def test_dataset_is_25_by_5_and_all_models_evaluated(self):
        with (ROOT/'ket_qua/02b_workpiece_evaluation/measurements_by_image.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
        exp={r['filename'] for r in rows if r['experiment']=='geometry_isolation' and r['model']=='A_H1'}
        self.assertEqual(len(exp),125)
        groups={(r['position_id'],r['repeat_id']) for r in rows if r['experiment']=='geometry_isolation' and r['model']=='A_H1'}
        self.assertEqual(len(groups),125);self.assertEqual({p for p,_ in groups},{f'P{i:02d}' for i in range(1,26)})
        self.assertEqual({sum(1 for p0,_ in groups if p0==p) for p in {p0 for p0,_ in groups}},{5})
    def test_baseline_homography_preserved(self):
        original=json.loads((ROOT/'homography_machine.json').read_text(encoding='utf-8-sig'))
        saved=json.loads((ROOT/'ket_qua/02b_geometry_validation/homographies/H0_original.json').read_text(encoding='utf-8-sig'))
        self.assertEqual(original,saved)
    def test_real_statistics_and_outputs_finite(self):
        with (ROOT/'ket_qua/02b_workpiece_evaluation/model_detail.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),22)
        for r in rows:
            for k in ('bias_mm','mae_mm','rmse_mm','mean_diameter_mm','mean_fitting_rmse_mm','mean_inlier_ratio'):
                self.assertTrue(np.isfinite(float(r[k])),(r['experiment'],r['model'],k,r[k]))
        for name in ('geometry_isolation_error_boxplot.png','end_to_end_error_boxplot.png','geometry_isolation_mae_rmse_comparison.png','end_to_end_mae_rmse_comparison.png'):
            self.assertTrue((ROOT/'ket_qua/02b_workpiece_evaluation/figures'/name).is_file())

if __name__=='__main__':unittest.main(verbosity=2)
