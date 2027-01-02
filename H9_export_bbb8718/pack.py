from pathlib import Path
import zipfile,hashlib,json,csv,ast,re
p=Path(__file__).resolve().parent/'H9'
v=p/'khu_shade/v4'
kd=v.parent/'camera_calibration_KD_reference.json'
raw=json.loads(kd.read_text(encoding='utf-8-sig'))
camera={k:raw[k] for k in ('camera_matrix','distortion_coefficients','image_width','image_height','rms_reprojection_error_px','opencv_version') if k in raw}
camera['source']='Reused intrinsics from camera_calibration_KD_reference.json. RMS belongs to the intrinsic calibration. The only plane registration target is charuco9x9.jpg.'
kd.write_text(json.dumps(camera,indent=2),encoding='utf-8')
for f in p.rglob('*.py'):
    ast.parse(f.read_text(encoding='utf-8-sig'))
for f in p.rglob('*.json'):
    json.loads(f.read_text(encoding='utf-8-sig'))
for f in p.rglob('*.md'):
    for link in re.findall(r'\]\(([^)]+)\)',f.read_text(encoding='utf-8-sig')):
        if not link.startswith('http') and not (f.parent/link).exists():print('link missing',link)
dest=v/'output_28/H9_anh_phoi_chi_bu_thi_sai'
assert len(list((dest/'bien').glob('*.json')))==74 and len(list(dest.glob('*.png')))==45
with (dest/'so_sanh.csv').open(encoding='utf-8-sig') as stream:
 rows=list(csv.DictReader(stream))
 print('before/after',sum(r['dat_truoc']=='1' for r in rows),sum(r['dat_sau']=='1' for r in rows))
for f in p.rglob('*.csv'):
 with f.open(encoding='utf-8-sig') as stream:
  assert 'H3_control' not in stream.read(),f
files=sorted(f for f in p.rglob('*') if f.is_file() and '__pycache__' not in f.parts and f.name!='SHA256SUMS.txt')
manifest=p/'SHA256SUMS.txt'
manifest.write_text(''.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+f.relative_to(p).as_posix()+'\n' for f in files),encoding='utf-8')
target=p.parents[1]/'H9_ChArUco_9x9_day_du.zip'
with zipfile.ZipFile(target,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
 for f in [manifest,*files]:
  z.write(f,f.relative_to(p.parent).as_posix(),compress_type=zipfile.ZIP_STORED if f.suffix in ['.png','.jpg','.pdf'] else zipfile.ZIP_DEFLATED)
print(target,target.stat().st_size,len(files)+1,flush=True)
with zipfile.ZipFile(target) as z:
 assert z.testzip() is None
 for row in z.read('H9/SHA256SUMS.txt').decode().splitlines():
  val,name=row.split('  ',1)
  assert hashlib.sha256(z.read('H9/'+name)).hexdigest()==val,name
print('ZIP CRC and SHA256 OK')

