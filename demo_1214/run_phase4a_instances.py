from __future__ import annotations
import argparse, csv, json, time, hashlib
from pathlib import Path
import cv2, numpy as np

import optimize_threshold as opt
from optimize_threshold import board_roi, camera_pose_from_h
from vision.segmentation.foreground import segment_foreground
from vision.workpiece.extraction import extract_workpieces
from vision.visualization.workpiece_overlay import draw_workpieces

ROOT=Path(__file__).resolve().parent
IMAGE_EXTS={".jpg",".jpeg",".png",".bmp",".tif",".tiff"}

def readj(path): return json.loads(path.read_text(encoding="utf-8-sig"))
def write_csv(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore"); w.writeheader(); w.writerows(rows)

def write_dataset_inventory(out):
    rows=[]
    for root,role in ((ROOT/"phoi_tron"/"raw","baseline_single_piece_capture_or_reference"),(ROOT/"anh_phoi","additional_capture_unlabeled")):
        for path in sorted(root.iterdir()):
            if path.suffix.lower() not in IMAGE_EXTS: continue
            blob=path.read_bytes(); arr=cv2.imdecode(np.frombuffer(blob,np.uint8),cv2.IMREAD_COLOR)
            rows.append({"relative_path":str(path.relative_to(ROOT)),"source_group":role,"filename":path.name,
                         "readable":arr is not None,"width_px":arr.shape[1] if arr is not None else None,
                         "height_px":arr.shape[0] if arr is not None else None,"sha256":hashlib.sha256(blob).hexdigest(),
                         "ground_truth_label":"","annotation_status":"unlabeled","notes":"Filename/folder recorded as provenance only; no class or object-count truth inferred."})
    write_csv(out/"dataset_inventory.csv",rows)
    fields=["relative_path","object_index","class_label","instance_mask_path","outer_contour_annotation","hole_count","border_clipped","annotator","notes"]
    with (out/"dataset_inventory"/"annotation_manifest_template.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
    return rows

def read_image(path):
    try: return cv2.imdecode(np.frombuffer(path.read_bytes(),np.uint8),cv2.IMREAD_COLOR)
    except OSError: return None

def main():
    ap=argparse.ArgumentParser(description="Phase 4A foreground instances, contour topology and descriptors")
    ap.add_argument("--image",type=Path); ap.add_argument("--input-dir",type=Path)
    ap.add_argument("--background",type=Path,default=ROOT/"phoi_tron"/"raw"/"nen.jpg")
    ap.add_argument("--config",type=Path,default=ROOT/"configs"/"phase4a_instances.json")
    ap.add_argument("--geometry-model",choices=["H0","none"],default="H0")
    ap.add_argument("--output-dir",type=Path,default=ROOT/"ket_qua"/"04a_instance_extraction")
    ap.add_argument("--regression-125",action="store_true")
    ap.add_argument("--no-visualization",action="store_true")
    ap.add_argument("--synthetic-only",action="store_true")
    a=ap.parse_args(); out=a.output_dir.resolve(); out.mkdir(parents=True,exist_ok=True)
    for d in ("configs","dataset_inventory","baseline_regression","synthetic_validation","representative_images","failure_cases","figures","tests"):(out/d).mkdir(exist_ok=True)
    cfg=readj(a.config); (out/"configs"/a.config.name).write_text(json.dumps(cfg,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    inventory=write_dataset_inventory(out)
    from test_phase4a_instances import run_synthetic_suite, save_synthetic_figure
    syn=run_synthetic_suite(); (out/"synthetic_validation"/"synthetic_results.json").write_text(json.dumps(syn,indent=2)+"\n",encoding="utf-8")
    save_synthetic_figure(out/"figures"/"phase4a_synthetic_topology.png")
    if a.synthetic_only:
        print(json.dumps(syn,indent=2)); return
    config=cfg.copy(); config["instances"]=dict(cfg["instances"]); config["instances"]["geometry_model"]=a.geometry_model
    cal=readj(ROOT/"camera_calibration_KD_reference.json"); K=np.asarray(cal["camera_matrix"],np.float64); D=np.asarray(cal["distortion_coefficients"],np.float64)
    H=np.asarray(readj(ROOT/"homography_machine.json")["homography_undistorted_pixel_to_machine_mm"],np.float64) if a.geometry_model=="H0" else None
    height,foot,_=camera_pose_from_h(H,K) if H is not None else (None,None,None)
    bg0=cv2.imread(str(a.background)); bg=cv2.undistort(bg0,K,D,None,K) if bg0 is not None else None
    if bg is None: raise FileNotFoundError(a.background)
    roi=board_roi(bg)
    if a.regression_125: paths=sorted((ROOT/"phoi_tron"/"raw").glob("CIR_P*_R*.jpg"))
    elif a.image: paths=[a.image.resolve()]
    elif a.input_dir: paths=sorted(p for p in a.input_dir.resolve().iterdir() if p.suffix.lower() in IMAGE_EXTS)
    else: ap.error("provide --image, --input-dir, or --regression-125")
    if a.regression_125 and len(paths)!=125: raise RuntimeError(f"Expected 125 baseline captures, found {len(paths)}")
    # Refresh only this run's generated overlay names so stale quality labels from an older run cannot linger.
    for path in paths:
        for folder in (out/"representative_images",out/"failure_cases"):
            old=folder/(path.stem+"_overlay.jpg")
            if old.exists(): old.unlink()
    summary=[]; object_rows=[]; hole_rows=[]; geometry_rows=[]; quality_rows=[]; runtimes=[]; morphology_rows=[]; regression_rows=[]
    jsonl_path=out/"instances.jsonl"
    jsonl_path.write_text("",encoding="utf-8")
    for i,path in enumerate(paths):
        t=time.perf_counter(); raw=read_image(path)
        if raw is None: summary.append({"image":path.name,"error":"unreadable"}); continue
        image=cv2.undistort(raw,K,D,None,K)
        mask,segdiag=segment_foreground(image,bg,roi,config)
        locked=readj(ROOT/"best_vision_config.json")["parameters"]
        sample={"image":image,"lab":cv2.cvtColor(image,cv2.COLOR_BGR2LAB),"hsv":cv2.cvtColor(image,cv2.COLOR_BGR2HSV),
                "bg_lab":cv2.cvtColor(bg,cv2.COLOR_BGR2LAB),"bg_hsv":cv2.cvtColor(bg,cv2.COLOR_BGR2HSV),"roi":roi,"px_per_mm":1.0}
        baseline_mask=opt.candidate_mask(locked,sample)
        xor=int(cv2.countNonZero(cv2.bitwise_xor(mask,baseline_mask)))
        iou=float(np.count_nonzero((mask>0)&(baseline_mask>0))/max(1,np.count_nonzero((mask>0)|(baseline_mask>0))))
        regression_rows.append({"image":path.name,"m0_mask_changed_pixels":xor,"m0_mask_iou":iou,"extracted_components":None})
        candidates=extract_workpieces(mask,roi,config,path.stem,H,foot,height)
        if a.regression_125:
            legacy=opt.detect(mask,sample,H,height,foot,0,path)
            major=max(candidates,key=lambda c:c.diagnostics["material_area_px"]) if candidates else None
            new_diameter=None; center_shift=None
            if major is not None and major.outer_contour_px is not None:
                q=major.outer_contour_px.reshape(-1,1,2).astype(np.float32)
                bed=cv2.perspectiveTransform(q,H).reshape(-1,2).astype(np.float64)
                bed=np.asarray(foot)+ (bed-np.asarray(foot))*((height-float(config["instances"].get("workpiece_thickness_mm",2.0)))/height)
                fit=opt.ransac_circle(bed,.75)
                if fit is not None:
                    new_diameter=2*fit[1]
                    if legacy.center_mm is not None: center_shift=float(np.linalg.norm(np.asarray(fit[0])-np.asarray(legacy.center_mm)))
            regression_rows[-1].update({"legacy_baseline_success":legacy.success,"legacy_diameter_mm":legacy.diameter_mm,
                "extracted_major_component_diameter_mm":new_diameter,
                "diameter_difference_mm":new_diameter-legacy.diameter_mm if new_diameter is not None and legacy.diameter_mm is not None else None,
                "center_displacement_mm":center_shift})
        regression_rows[-1]["extracted_components"]=len(candidates)
        no_morph_cfg=dict(config); no_morph_cfg["segmentation"]=dict(config["segmentation"]); no_morph_cfg["segmentation"]["morphology"]=0
        mask_raw,_=segment_foreground(image,bg,roi,no_morph_cfg)
        raw_candidates=extract_workpieces(mask_raw,roi,config,path.stem+"_no_morph",None)
        morphology_rows.append({"image":path.name,"components_with_M0_morphology":len(candidates),"components_without_morphology":len(raw_candidates),"holes_with_M0_morphology":sum(c.hole_count for c in candidates),"holes_without_morphology":sum(c.hole_count for c in raw_candidates),"foreground_pixels_with_morphology":int(cv2.countNonZero(mask)),"foreground_pixels_without_morphology":int(cv2.countNonZero(mask_raw))})
        elapsed=(time.perf_counter()-t)*1000
        summary.append({"image":path.name,"component_count":len(candidates),"foreground_pixels":segdiag["foreground_pixels"],"morphology_kernel_px":segdiag["morphology_kernel_px"],"runtime_ms":elapsed,"quality_flagged_count":sum(bool(c.quality_flags) for c in candidates)})
        runtimes.append(elapsed)
        for c in candidates:
            object_rows.append({"image":path.name,"object_id":c.object_id,"quality_status":c.quality_status,"quality_flags":"|".join(c.quality_flags),"bbox_px":json.dumps(c.bbox_px),"material_area_px":c.geometry["pixel"]["material_area_px"],"hole_count":c.hole_count,"euler_characteristic":c.diagnostics["euler_characteristic"],"coordinate_frame":c.coordinate_frame})
            quality_rows.append({"image":path.name,"object_id":c.object_id,"quality_status":c.quality_status,"quality_flags":"|".join(c.quality_flags),"touches_image_border":c.touches_image_border,"touches_workspace_border":c.touches_workspace_border,"topology_iou":c.diagnostics["contour_reconstruction_iou"]})
            for k,hole in enumerate(c.geometry["pixel"]["hole_areas_px2"]): hole_rows.append({"image":path.name,"object_id":c.object_id,"hole_index":k,"area_px2":hole})
            geometry_rows.append({"image":path.name,"object_id":c.object_id,**c.geometry["pixel"],
                                  "outer_area_mm2":c.geometry["outer_area_mm2"],"hole_areas_mm2":json.dumps(c.geometry["hole_areas_mm2"]),
                                  "material_area_mm2":c.geometry["material_area_mm2"],"outer_perimeter_mm":c.geometry["outer_perimeter_mm"],
                                  "total_inner_perimeter_mm":c.geometry["total_inner_perimeter_mm"]})
        if not a.no_visualization:
            target=out/("failure_cases" if any(c.quality_flags for c in candidates) else "representative_images")/(path.stem+"_overlay.jpg")
            cv2.imwrite(str(target),draw_workpieces(image,candidates))
        (out/"masks").mkdir(exist_ok=True)
        cv2.imwrite(str(out/"masks"/(path.stem+"_foreground.png")),mask)
        with jsonl_path.open("a",encoding="utf-8") as f:
            f.write(json.dumps({"image":path.name,"segmentation":segdiag,"instances":[c.to_jsonable() for c in candidates]},ensure_ascii=False)+"\n")
    write_csv(out/"instances_by_image.csv",summary); write_csv(out/"objects.csv",object_rows); write_csv(out/"holes.csv",hole_rows); write_csv(out/"geometry_descriptors.csv",geometry_rows); write_csv(out/"quality_summary.csv",quality_rows)
    write_csv(out/"morphology_effect.csv",morphology_rows)
    write_csv(out/"baseline_regression"/"m0_mask_equivalence.csv",regression_rows)
    (out/"baseline_regression"/"summary.json").write_text(json.dumps({"images_processed":len(summary),"exact_mask_match_images":sum(r["m0_mask_changed_pixels"]==0 for r in regression_rows),"total_changed_mask_pixels":sum(r["m0_mask_changed_pixels"] for r in regression_rows),"candidate_count_total":len(object_rows),"component_count_distribution":{str(k):sum(int(r.get("component_count",-1) or -1)==k for r in summary) for k in sorted({int(r.get("component_count",0) or 0) for r in summary})},"dataset_inventory_images":len(inventory),"additional_capture_images":sum(r["source_group"]=="additional_capture_unlabeled" for r in inventory),"additional_unreadable_images":sum(r["source_group"]=="additional_capture_unlabeled" and not r["readable"] for r in inventory)},indent=2)+"\n",encoding="utf-8")
    write_csv(out/"runtime_summary.csv",[{"image_count":len(runtimes),"mean_runtime_ms":float(np.mean(runtimes)) if runtimes else None,"median_runtime_ms":float(np.median(runtimes)) if runtimes else None,"p95_runtime_ms":float(np.percentile(runtimes,95)) if runtimes else None}])
    print(json.dumps({"output":str(out),"images":len(summary),"candidate_count":len(object_rows),"synthetic":syn,"mean_runtime_ms":float(np.mean(runtimes)) if runtimes else None},indent=2))

if __name__=="__main__": main()
