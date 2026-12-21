from __future__ import annotations
import csv,json
from pathlib import Path
import cv2,numpy as np

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"ket_qua"/"02c_AH2_paper_corner_anchor"
ANCHOR_RAW=np.array([[589.0,920.0]],np.float64)
PAPER_CORNERS_RAW={"top_left":[589.,385.],"top_right":[1345.,382.],"bottom_right":[1347.,914.],"bottom_left":[589.,920.]}

def readj(p): return json.loads(p.read_text(encoding="utf-8-sig"))
def undistort_points(p,K,D): return cv2.undistortPoints(np.asarray(p,np.float64).reshape(-1,1,2),K,D,P=K).reshape(-1,2)
def map_h(points,H): return cv2.perspectiveTransform(np.asarray(points,np.float64).reshape(-1,1,2),H).reshape(-1,2)
def write_csv(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    cal=readj(ROOT/"camera_calibration_KD_reference.json"); K=np.asarray(cal["camera_matrix"],np.float64); D=np.asarray(cal["distortion_coefficients"],np.float64)
    ah2=readj(ROOT/"ket_qua"/"02b_geometry_validation"/"homographies"/"A_H2.json")
    HA=np.asarray(ah2["H_undistorted_pixel_to_local_board_mm"],np.float64)
    machine=readj(ROOT/"homography_machine.json"); H0=np.asarray(machine["homography_undistorted_pixel_to_machine_mm"],np.float64)
    anchor_u=undistort_points(ANCHOR_RAW,K,D)[0]; anchor_local=map_h(anchor_u[None,:],HA)[0]
    # Board +x is assumed parallel to machine +X. Board +y points down in the image,
    # so it maps to machine -Y. The chosen paper corner maps to machine O=(0,0).
    T=np.array([[1.,0.,-anchor_local[0]],[0.,-1.,anchor_local[1]],[0.,0.,1.]],np.float64)
    Hc=T@HA
    image_to_board={"raw_pixel":ANCHOR_RAW[0].tolist(),"undistorted_K_pixel":anchor_u.tolist(),"board_local_mm":anchor_local.tolist()}
    (OUT/"A_H2_machine_anchor_candidate.json").write_text(json.dumps({
        "candidate_id":"A_H2_anchor_paper_lower_left_to_machine_O",
        "parent_homography":"../02b_geometry_validation/homographies/A_H2.json",
        "input_pixel_frame":"undistorted_K_pixel",
        "output_frame":"machine_xy_mm_assumed_board_axes_parallel",
        "anchor_description":"lower-left corner of the white paper sheet in charuco_z0/charuco_z0.jpg; visually selected, approximate",
        "anchor_image_raw_px":ANCHOR_RAW[0].tolist(),"anchor_image_undistorted_K_px":anchor_u.tolist(),
        "anchor_A_H2_local_board_mm":anchor_local.tolist(),"anchor_machine_mm":[0.,0.],
        "board_to_machine_transform_local_mm_to_machine_mm":T.tolist(),
        "H_undistorted_pixel_to_machine_mm_candidate":Hc.tolist(),
        "assumptions":["board +x parallel to machine +X","board +y is image-down and maps to machine -Y","only translation and y reflection; no rotation/scale correction","the visible paper corner is exactly machine O"],
        "limits":["single-point anchor cannot verify board rotation or scale","anchor lies outside ChArUco inner-corner support, so A/H2 is extrapolated there","paper corner location is an approximate pixel annotation, not a survey","this is not a replacement for H0 or a verified machine registration"]},indent=2)+"\n",encoding="utf-8")

    rows=list(csv.DictReader((ROOT/"ket_qua"/"02b_workpiece_evaluation"/"measurements_by_image.csv").open(encoding="utf-8-sig",newline="")))
    subset={}
    for r in rows:
        if r["experiment"]!="geometry_isolation" or r["model"] not in ("A_H2","H0_baseline"): continue
        subset.setdefault(r["filename"],{})[r["model"]]=r
    # Candidate direct measurements are converted from already thickness-corrected A/H2
    # board coordinates. A translation/reflection preserves every fitted diameter.
    per_image=[]
    for filename,pair in sorted(subset.items()):
        a=pair.get("A_H2"); h=pair.get("H0_baseline")
        if not a or not h: continue
        ax,ay=float(a["center_x_mm"]),float(a["center_y_mm"])
        cx,cy=ax-anchor_local[0],anchor_local[1]-ay
        hx,hy=float(h["center_x_mm"]),float(h["center_y_mm"])
        per_image.append({"filename":filename,"split":a["split"],"A_H2_local_x_mm":ax,"A_H2_local_y_mm":ay,
            "anchor_candidate_machine_x_mm":cx,"anchor_candidate_machine_y_mm":cy,
            "H0_baseline_machine_x_mm":hx,"H0_baseline_machine_y_mm":hy,
            "candidate_minus_H0_x_mm":cx-hx,"candidate_minus_H0_y_mm":cy-hy,
            "center_displacement_from_H0_mm":float(np.hypot(cx-hx,cy-hy)),
            "A_H2_diameter_mm":float(a["diameter_mm"]),"diameter_unchanged_by_rigid_frame_map":True})
    write_csv(OUT/"centers_125_anchor_vs_H0.csv",per_image)

    lm=machine["image_points_raw_px"]; targets=machine["machine_points_mm"]
    landmark_rows=[]
    for key,raw in lm.items():
        u=undistort_points([raw],K,D)[0]
        pred=map_h([u],Hc)[0]; target=np.asarray(targets[key],float)
        landmark_rows.append({"landmark":key,"raw_px":json.dumps(raw),"target_machine_x_mm":target[0],"target_machine_y_mm":target[1],
            "candidate_x_mm":pred[0],"candidate_y_mm":pred[1],"candidate_minus_target_distance_mm":float(np.linalg.norm(pred-target))})
    write_csv(OUT/"manual_H0_landmark_check.csv",landmark_rows)
    corners_u=undistort_points(list(PAPER_CORNERS_RAW.values()),K,D)
    paper_rows=[]
    for (name,raw),u in zip(PAPER_CORNERS_RAW.items(),corners_u):
        pred=map_h([u],Hc)[0]; old=map_h([u],H0)[0]
        paper_rows.append({"paper_corner":name,"raw_px":json.dumps(raw),"candidate_x_mm":pred[0],"candidate_y_mm":pred[1],"H0_x_mm":old[0],"H0_y_mm":old[1],"candidate_minus_H0_mm":float(np.linalg.norm(pred-old))})
    write_csv(OUT/"paper_corners_candidate_vs_H0.csv",paper_rows)
    d=np.asarray([r["center_displacement_from_H0_mm"] for r in per_image])
    lerr=np.asarray([r["candidate_minus_target_distance_mm"] for r in landmark_rows])
    summary={"images":len(per_image),"anchor_local_board_mm":anchor_local.tolist(),"anchor_H0_machine_prediction_mm":map_h([anchor_u],H0)[0].tolist(),
        "center_shift_candidate_vs_H0_mean_mm":float(d.mean()),"center_shift_candidate_vs_H0_median_mm":float(np.median(d)),
        "center_shift_candidate_vs_H0_p95_mm":float(np.percentile(d,95)),"center_shift_candidate_vs_H0_max_mm":float(d.max()),
        "manual_H0_landmark_mean_residual_mm":float(lerr.mean()),"manual_H0_landmark_max_residual_mm":float(lerr.max()),
        "diameter_metric_invariant":"A/H2 geometry-isolation MAE remains 0.0655406 mm because translation/reflection preserve fitted diameter",
        "warning":"H0 manual landmarks are a consistency comparator, not independent ground truth; no machine survey validates this single-anchor extrapolation."}
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    im=cv2.imread(str(ROOT/"charuco_z0"/"charuco_z0.jpg")); px=tuple(np.rint(ANCHOR_RAW[0]).astype(int))
    cv2.circle(im,px,12,(0,0,255),3,cv2.LINE_AA); cv2.putText(im,"assumed paper O",(px[0]+15,px[1]-12),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,0,255),2,cv2.LINE_AA)
    cv2.imwrite(str(OUT/"anchor_location.jpg"),im)
    print(json.dumps(summary,indent=2))

if __name__=="__main__": main()
