from __future__ import annotations
import argparse, shutil, subprocess, sys, tempfile, zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"ket_qua"/"04a_instance_extraction"

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--verify",action="store_true"); ap.add_argument("--output",type=Path,default=OUT/"phase4a_instance_extraction_bundle.zip"); a=ap.parse_args()
    files=["__init__.py","AGENTS.md","README_PHASE4A.md","build_phase4a_bundle.py","run_phase4a_instances.py","test_phase4a_instances.py","optimize_threshold.py","best_vision_config.json","camera_calibration_KD_reference.json","homography_machine.json","configs/phase4a_instances.json","phoi_tron/raw/nen.jpg","vision/__init__.py","vision/segmentation/__init__.py","vision/segmentation/foreground.py","vision/segmentation/components.py","vision/segmentation/topology.py","vision/geometry/__init__.py","vision/geometry/descriptors.py","vision/workpiece/__init__.py","vision/workpiece/models.py","vision/workpiece/quality.py","vision/workpiece/extraction.py","vision/visualization/__init__.py","vision/visualization/workpiece_overlay.py","docs/PROJECT_STATE.md","docs/RESEARCH_LOG.md","docs/DECISION_LOG.md","docs/EXPERIMENT_REGISTRY.md","docs/KNOWN_ISSUES.md","docs/PARAMETERS.md","docs/ROADMAP.md","docs/NEXT_SESSION_HANDOFF.md","docs/COORDINATE_SYSTEMS.md","docs/REPRODUCIBILITY.md","ket_qua/04a_instance_extraction/phase4a_final_report.md","ket_qua/04a_instance_extraction/dataset_inventory.csv","ket_qua/04a_instance_extraction/dataset_inventory/annotation_manifest_template.csv","ket_qua/04a_instance_extraction/configs/phase4a_instances.json","ket_qua/04a_instance_extraction/instances_by_image.csv","ket_qua/04a_instance_extraction/objects.csv","ket_qua/04a_instance_extraction/holes.csv","ket_qua/04a_instance_extraction/geometry_descriptors.csv","ket_qua/04a_instance_extraction/quality_summary.csv","ket_qua/04a_instance_extraction/runtime_summary.csv","ket_qua/04a_instance_extraction/morphology_effect.csv","ket_qua/04a_instance_extraction/instances.jsonl","ket_qua/04a_instance_extraction/baseline_regression/m0_mask_equivalence.csv","ket_qua/04a_instance_extraction/baseline_regression/summary.json","ket_qua/04a_instance_extraction/synthetic_validation/synthetic_results.json","ket_qua/04a_instance_extraction/figures/phase4a_synthetic_topology.png","ket_qua/04a_instance_extraction/tests/project_test_results.txt","ket_qua/04a_instance_extraction/dataset_inventory/additional_images/instances_by_image.csv","ket_qua/04a_instance_extraction/dataset_inventory/additional_images/objects.csv","ket_qua/04a_instance_extraction/dataset_inventory/additional_images/holes.csv","ket_qua/04a_instance_extraction/dataset_inventory/additional_images/geometry_descriptors.csv","ket_qua/04a_instance_extraction/dataset_inventory/additional_images/quality_summary.csv","ket_qua/04a_instance_extraction/dataset_inventory/additional_images/runtime_summary.csv","ket_qua/04a_instance_extraction/dataset_inventory/additional_images/instances.jsonl"]
    for folder in (OUT/"failure_cases",OUT/"representative_images"):
        paths=sorted(folder.glob("*.jpg"))
        if folder.name=="failure_cases": files.extend(str(p.relative_to(ROOT)).replace("\\","/") for p in paths)
        else: files.extend(str(p.relative_to(ROOT)).replace("\\","/") for p in paths[:6])
    target=a.output.resolve(); target.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(target,"w",zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for rel in files:
            relpath=Path(rel).relative_to("demo_1214") if rel.startswith("demo_1214/") else Path(rel)
            path=ROOT/relpath
            if not path.exists(): raise FileNotFoundError(path)
            z.write(path,Path("demo_1214")/relpath)
    result={"zip":str(target),"file_count":len(files)+1,"bytes":target.stat().st_size}
    if a.verify:
        with tempfile.TemporaryDirectory(prefix="phase4a_bundle_") as tmp:
            with zipfile.ZipFile(target) as z: z.extractall(tmp)
            proc=subprocess.run([sys.executable,"-m","unittest","demo_1214.test_phase4a_instances","-v"],cwd=tmp,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
            testlog=proc.stdout
            if proc.returncode: raise SystemExit(testlog)
            result["verification_tests"]="passed"
            # Store the exact extracted-bundle result in a sibling text file and rebuild the bundle.
            (OUT/"tests").mkdir(exist_ok=True)
            (OUT/"tests"/"bundle_test_results.txt").write_text(testlog,encoding="utf-8")
        with zipfile.ZipFile(target,"a",zipfile.ZIP_DEFLATED) as z:
            z.write(OUT/"tests"/"bundle_test_results.txt","demo_1214/ket_qua/04a_instance_extraction/tests/bundle_test_results.txt")
        result["bytes"]=target.stat().st_size
    print(result)

if __name__=="__main__": main()
