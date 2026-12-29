from pathlib import Path
import json, shutil, csv, ast, re
base=Path(__file__).resolve().parent
root=base.parent
s=root/'khu_shade/v4'
p=base/'H9'
v=p/'khu_shade/v4'
out=v/'output_28'
original=s/'output_28'
def copy(src,dst):
    dst.parent.mkdir(exist_ok=True,parents=True)
    shutil.copyfile(src,dst)
def put(file,body):
    file.parent.mkdir(parents=True,exist_ok=True)
    file.write_text(body,encoding='utf-8')
def get(file):
    return file.read_text(encoding='utf-8-sig')
def clip(body,start,end,replacement=''):
    i=body.index(start)
    return body[:i]+replacement+body[body.index(end,i):]
def clean(body):
    body=body.replace('H3_control_max_px ','').replace('H3_control_max_px,','')
    return '\n'.join(line for line in body.splitlines() if 'H3_control' not in line and 'H3_control_max_px' not in line and 'đối chứng H3' not in line)+'\n'
for name in ['charuco9x9.jpg','charuco9x9_debug.png','calib.json','homography_machine.json','fit_homography_v4.py','geometry_v4.py','workpieces.json','test_v4.py','do_lech_goc_ban_H9_MB_MULTI_1.png','ket_qua_anh_phoi_H9_doi_chieu.csv','ket_qua_raw_H9_doi_chieu.csv','thong_ke_anh_phoi_H9.csv']:
    copy(s/name,v/name)
for name in ['anh_phoi','raw']:
    for img in (s.parent/name).glob('*.jpg'):
        copy(img,v.parent/name/img.name)
for f in (root/'Goc_H9_bao_cao').glob('*'):
    if f.suffix in ['.png','.pdf']:copy(f,p/'Goc_H9_bao_cao'/f.name)
for f in (s/'doi_chieu_H9_canh_ban').glob('*'):
    if f.is_file():copy(f,v/'doi_chieu_H9_canh_ban'/f.name)
copy(root/'demo_1214/phoi_tron/notes/do_duong_kinh.csv',p/'demo_1214/phoi_tron/notes/do_duong_kinh.csv')
kd=next(s.parent.glob('camera_calibration_KD_*.json'))
copy(kd,v.parent/kd.name)
cam=json.loads(get(kd))
cam2=json.loads(get(root/'calib_output/camera_calibration.json'))
assert all(cam[k]==cam2[k] for k in ['camera_matrix','distortion_coefficients'])
legacy=get(s.parent/'v3/do_bien_dang_v3.py')
utilities='"""Shared image masking and robust geometry primitives."""\nimport cv2\nimport numpy as np\n\n'
for node in ast.parse(legacy).body:
    if isinstance(node,ast.Assign) and node.targets[0].id in ['HOLE_MIN','MIN_AREA','LINE_TOL_PX'] or isinstance(node,ast.FunctionDef) and node.name in ['board_mask','channel','fit_circle','fit_line_ransac','_line_from_points']:
        utilities+=ast.get_source_segment(legacy,node)+'\n\n'
put(v/'bien_hinh_hoc.py',utilities)
fit=get(s/'fit_parts_v4.py')
fit=clip(fit,'import sys','import cv2')
fit=clip(fit,'sys.path.insert','from do_bien_dang_v3').replace('do_bien_dang_v3','bien_hinh_hoc')
put(v/'fit_parts_v4.py',fit)
a=get(s/'do_bien_dang_v4.py').replace('from do_bien_dang_v3 import HOLE_MIN','from bien_hinh_hoc import HOLE_MIN')
a=clip(a,'    from do_bien_dang_v3','    cal = read_json')
a=clip(a,'    if matched_control:', '    dest = Path')
a=clip(a,'    parser.add_argument("--matched-control"','    args = parser.parse_args()')
a=clip(a,'    if args.matched_control','    files = sorted')
put(v/'do_bien_dang_v4.py',clean(a.replace(', matched_control=False','').replace(', args.matched_control','')))
report=get(s/'summarize_v4.py')
report=report.replace('H3_control là đối chứng với hiệu chuẩn V3 của ảnh lịch sử.','')
put(v/'summarize_v4.py',clean(report))
runner=get(original/'chay_lai.py')
runner=runner.replace(' and the matched H3 control','').replace('from do_bien_dang_v3 import load_calibration as historical','')
runner=clip(runner,'    old_k,','    references =','    setups = {"H9": (K, D, H, C)}\n')
put(out/'chay_lai.py',clean(runner))
for name in ['phan_tich.py','bu_duong_kinh.py','bu_anh_phoi.py','ve_lai_anh_phoi.py']:
    a=get(original/name).replace('("H9", "H3_control")','("H9",)').replace(' if setup == "H9" else historical()','')
    if name=='phan_tich.py':
        a=clip(a,'    heatmap([d[','    fig, axes = plt.subplots(1,2,figsize=(12,5)', '')
        a=a.replace('plt.subplots(1,2,figsize=(12,5)','plt.subplots(1,1,squeeze=False,figsize=(8,5)').replace('zip(axes,grids,SETUPS)','zip(axes.ravel(),grids,SETUPS)').replace('axes[0].set_ylabel','axes[0,0].set_ylabel').replace('axes[1].legend','axes[0,0].legend')
    put(out/name,clean(a.replace('from do_bien_dang_v3 import load_calibration as historical','')))
for f in original.rglob('*'):
    rel=f.relative_to(original)
    if not f.is_file() or rel.parts[0] not in ['H9','H9_anh_phoi_chi_bu_thi_sai'] and len(rel.parts)>1:continue
    if f.suffix=='.csv':
        with f.open(encoding='utf-8-sig',newline='') as stream:
            reader=csv.DictReader(stream)
            fields=[k for k in reader.fieldnames if 'H3_control' not in k]
            records=[r for r in reader if r.get('H','H9')=='H9' and r.get('hieu_chuan','H9')=='H9']
        dest=out/rel
        dest.parent.mkdir(exist_ok=True,parents=True)
        if len(fields)==len(reader.fieldnames) and len(records)==len(list(csv.DictReader(f.open(encoding='utf-8-sig')))):
            copy(f,dest)
        else:
            with dest.open('w',encoding='utf-8-sig',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore')
                writer.writeheader()
                writer.writerows(records)
    elif f.suffix=='.md' and len(rel.parts)>1:
        put(out/rel,clean(get(f).replace('H3_control là đối chứng với hiệu chuẩn V3 của ảnh lịch sử.','')))
    elif f.suffix in ('.png','.json') and (len(rel.parts)>1 or f.name in ['heatmap_raw.png','thi_sai_va_duong_kinh.png','kiem_tra_goc.png','truc_check.png']):
        copy(f,out/rel)
put(p/'requirements.txt','opencv-python==5.0.0.93\nnumpy==2.5.4\nscikit-image==0.26.0\nmatplotlib==3.11.2\n')
print('files',len(list(p.rglob('*'))))

