"""Build and verify the self-contained Phase 3B source/artifact bundle."""
import csv,json,os,shutil,subprocess,sys,tempfile,zipfile
from pathlib import Path
import cv2
import numpy as np
ROOT=Path(__file__).resolve().parent; OUT=ROOT/'ket_qua'/'03b_boundary_audit'; ZIP=OUT/'phase3b_boundary_audit_bundle.zip'

def main():
    # Include the four figures required by the unchanged Phase 2B artifact assertion.
    src=ROOT/'ket_qua'/'02b_workpiece_evaluation'/'figures';dst=OUT/'figures'
    names=['geometry_isolation_error_boxplot.png','end_to_end_error_boxplot.png','geometry_isolation_mae_rmse_comparison.png','end_to_end_mae_rmse_comparison.png']
    for n in names:shutil.copy2(src/n,dst/f'phase2b_{n}')
    cal0=json.loads((ROOT/'camera_calibration_KD_reference.json').read_text(encoding='utf-8-sig'))
    npz=np.load(ROOT/'ket_qua'/'01b_calibration_target_correction'/'calibration_measured.npz')
    h0d=json.loads((ROOT/'homography_machine.json').read_text(encoding='utf-8-sig'));H0=np.asarray(h0d['homography_undistorted_pixel_to_machine_mm'],float)
    from audit_homography import pose_from_h,axis_intersection
    h0pose=pose_from_h(H0,np.asarray(cal0['camera_matrix'],float))
    dpose=json.loads((ROOT/'ket_qua'/'02b_geometry_validation'/'camera_poses'/'D.json').read_text(encoding='utf-8'))['H2_pose']
    RD=cv2.Rodrigues(np.asarray(dpose['rvec'],float))[0];CD=-RD.T@np.asarray(dpose['tvec_mm'],float);AD=RD.T[:,2]
    poses={'H0_machine_frame':{'camera_center_C_mm':h0pose['C'].tolist(),'orthogonal_C_projection_to_Z0_xy_mm':h0pose['C'][:2].tolist(),'optical_axis_direction_camera_to_bed':h0pose['axis'].tolist(),'camera_height_abs_Cz_mm':h0pose['height'],'tilt_deg':h0pose['tilt_deg'],'optical_axis_intersection_Z0_xy_mm':axis_intersection(h0pose,0).tolist(),'optical_axis_intersection_Z2_xy_mm':axis_intersection(h0pose,2).tolist()},'D_H2_local_board_frame':{'camera_center_C_mm':CD.tolist(),'orthogonal_C_projection_to_Z0_xy_mm':CD[:2].tolist(),'optical_axis_direction_camera_to_bed':AD.tolist(),'camera_height_abs_Cz_mm':abs(float(CD[2])),'tilt_deg':float(np.degrees(np.arccos(np.clip(abs(AD[2]),-1,1)))),'optical_axis_intersection_Z0_xy_mm':(CD[:2]+((0-CD[2])/AD[2])*AD[:2]).tolist(),'optical_axis_intersection_Z2_xy_mm':(CD[:2]+((2-CD[2])/AD[2])*AD[:2]).tolist(),'machine_registration':'unknown'}}
    geom={'raw_image_resolution_px':[1920,1080],'crop_or_scale_in_phase3b':None,'K0':cal0['camera_matrix'],'D0':cal0['distortion_coefficients'],'new_K0':cal0.get('new_K',cal0['camera_matrix']),'K1':npz['camera_matrix'].tolist(),'D1':npz['distortion_coefficients'].reshape(-1).tolist(),'new_K_for_candidate':'candidate K (no crop/resize)','homographies':{'H0':H0.tolist(),'D_H2':json.loads((ROOT/'ket_qua'/'02b_geometry_validation'/'homographies'/'D_H2.json').read_text(encoding='utf-8'))['H_undistorted_pixel_to_local_board_mm']},'homography_frames':{'H0':'K0-undistorted pixel -> declared machine mm','D_H2':'K1-undistorted pixel -> local board mm'},'camera_poses':poses,'point_units':'pixels before H; millimetres after H','workspace_declared_mm':{'x':299,'y':300,'declared_rectangle_center_mm':[149.5,150.0],'center_is_measured':False},'workpiece_top_z_mm':2.0,'image_coordinate_convention':'u right, v down; pixel centers at integer coordinates','axis_direction':'machine +X right and +Y away/up per project record; image v increases down','mask_chain':'K0-undistort -> segmentation -> CHAIN_APPROX_NONE -> raw point reprojection -> candidate K/D undistort points -> round/fillPoly/findContours for mask query','measurement_float_branch':'candidate-frame float contour points preserved; mask remains fixed for foreground/background normal query','thickness_transform':'camera ray through each Z=0 image-derived point intersected with Z=2 plane; no constant pixel shift','housing_measurement_note':'435 mm from camera housing is not camera-center C height','note':'299 mm X retained; no absolute D/H2 machine registration implied'}
    (OUT/'configs'/'geometry_audit.json').write_text(json.dumps(geom,indent=2),encoding='utf-8')
    # Re-run the source project suite and persist complete stdout/stderr.
    cmd=[sys.executable,'-m','unittest','demo_1214.test_phase1b2b','demo_1214.test_phase3_boundary','demo_1214.test_phase3b','-v']
    proc=subprocess.run(cmd,cwd=ROOT.parent,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    (OUT/'tests'/'project_test_results.txt').write_text(proc.stdout,encoding='utf-8')
    if proc.returncode:raise RuntimeError('project test suite failed; see tests/project_test_results.txt')
    include=[]
    # Project source, persistent docs and configurations (no raw images, virtualenv or generated spreadsheets).
    for base,dirs,files in os.walk(ROOT):
        rel=Path(base).relative_to(ROOT)
        dirs[:]=[d for d in dirs if d not in {'.venv','.git','__pycache__','raw'}]
        for f in files:
            p=Path(base)/f; r=p.relative_to(ROOT)
            if f.endswith(('.py','.json','.md','.txt')) and 'ket_qua' not in r.parts:include.append(p)
    # Exact integration-test fixtures and the complete 02B comparison figures, including all four asserted figures.
    for folder in ('ket_qua/02b_geometry_validation','ket_qua/02b_workpiece_evaluation'):
        for p in (ROOT/folder).rglob('*'):
            if p.is_file() and p.suffix.lower() not in {'.xlsx','.zip'}:include.append(p)
    for rel in ('ket_qua/03_boundary_refinement/measurements_by_image.csv','ket_qua/03_boundary_refinement/method_comparison.csv','ket_qua/03_boundary_refinement/phase3_final_report.md','ket_qua/03_boundary_refinement/configs/phase3_boundary.json','ket_qua/01b_calibration_target_correction/calibration_measured.npz'):
        p=ROOT/rel
        if p.exists():include.append(p)
    for p in (OUT).rglob('*'):
        if p.is_file() and p != ZIP and p.suffix.lower() not in {'.xlsx','.jpg','.jpeg'}:include.append(p)
    for rel in ('camera_calibration_KD_reference.json','homography_machine.json','best_vision_config.json'):
        include.append(ROOT/rel)
    include=sorted(set(p.resolve() for p in include))
    with zipfile.ZipFile(ZIP,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in include:z.write(p,Path('demo_1214')/p.relative_to(ROOT))
    # Verify by extracting outside the source tree and rerunning tests with the bundle alone.
    with tempfile.TemporaryDirectory(prefix='phase3b_bundle_') as td:
        with zipfile.ZipFile(ZIP) as z:z.extractall(td)
        extracted=Path(td)
        test=subprocess.run([sys.executable,'-m','unittest','demo_1214.test_phase1b2b','demo_1214.test_phase3_boundary','demo_1214.test_phase3b','-v'],cwd=extracted,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        (OUT/'tests'/'bundle_test_results.txt').write_text(test.stdout,encoding='utf-8')
        if test.returncode:raise RuntimeError('extracted bundle tests failed; see tests/bundle_test_results.txt')
    (OUT/'tests'/'bundle_manifest.txt').write_text('\n'.join(str(p.relative_to(ROOT)) for p in include)+f'\n\nZIP bytes: {ZIP.stat().st_size}\nRaw images included: no\n',encoding='utf-8')
    print(json.dumps({'zip':str(ZIP),'bytes':ZIP.stat().st_size,'files':len(include),'project_tests':'passed','extracted_bundle_tests':'passed','four_phase2b_figures_included':names},indent=2))
if __name__=='__main__':main()
