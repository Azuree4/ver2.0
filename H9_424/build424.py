from pathlib import Path
import csv,json,re,shutil,sys,hashlib,zipfile
from collections import Counter
base=Path(__file__).resolve().parent
root=base.parent
src=next(root.glob('H9_export_*/H9'))
v=next(src.glob('*/v4'))
source=root/v.relative_to(src)
d=source/'output_28/H9_anh_phoi_nguong_424'
work=base/'test_424'
work.mkdir(exist_ok=True)
folder=base/'Tai_len_Gemini'
folder.mkdir(exist_ok=True)
def read(f):
    return f.read_text(encoding='utf-8-sig')
def write(path,txt):
    path.write_text(txt,encoding='utf-8')
def rows(f):
    with f.open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))
def data(f):
    return json.loads(read(f))
def module(name):
    return read(v/name)
run=read(d/'chay_thu.py')
a=module('do_bien_dang_v4.py')
a=a[:a.index('def segment(')]+run[run.index('ALPHA ='):run.index('def main(')]+a[a.index('def fit_component('):]
a=a[:a.index('def main(')].replace('import argparse','')
assert 'ALPHA = 0.424' in a
ex=module('xuat_bien_H9.py')
ex=ex.replace('ROOT / "output_28/H9_anh_phoi_chi_bu_thi_sai"','ROOT / "ket_qua_424"')
ex=ex.replace('record["z_mm"]','record["z_mm"]')
modules={f:module(f) for f in ['geometry_v4.py','bien_hinh_hoc.py','fit_homography_v4.py','fit_parts_v4.py','kiem_tra_H9.py']}
modules['do_bien_dang_v4.py']=a
modules['xuat_bien_H9.py']=ex
for name,source_txt in modules.items():
    write(work/name,source_txt)
camera=next(v.parent.glob('camera_calibration_KD_*.json'))
cfg={f.name:data(f) for f in [camera,v/'calib.json',v/'workpieces.json',v/'homography_machine.json']}
cfg['workpieces.json'].pop('tron_dac',None)
for name,content in cfg.items():
    path=(base if name==camera.name else work)/name
    write(path,json.dumps(content,ensure_ascii=False,indent=2))
for f in (v.parent/'anh_phoi').glob('*.jpg'):
    target=base/'anh_phoi'/f.name
    target.parent.mkdir(exist_ok=True)
    assert f.read_bytes()==(source.parent/'anh_phoi'/f.name).read_bytes()
    shutil.copyfile(f,target)
shutil.copyfile(v/'charuco9x9.jpg',work/'charuco9x9.jpg')
shutil.copyfile(v/'charuco9x9.jpg',folder/'08_ChArUco_9x9.jpg')
target=work/'ket_qua_424'
target.mkdir(exist_ok=True)
shutil.copyfile(d/'ket_qua.csv',target/'ket_qua.csv')
shutil.copyfile(d/'ket_qua.csv',folder/'05_Tam_goc_kich_thuoc.csv')
assert len(rows(target/'ket_qua.csv'))==74
full=data(v/'homography_machine.json')
print('calib',full['inliers'],full['pose']['camera_center_C_xyz_mm'],flush=True)
sys.path.insert(0,str(work))
import kiem_tra_H9,xuat_bien_H9
kiem_tra_H9.main()
xuat_bien_H9.main()

