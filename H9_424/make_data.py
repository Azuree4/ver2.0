from pathlib import Path
import sys,csv,json,hashlib,zipfile,math
from collections import Counter
import numpy as np
base=Path(__file__).resolve().parent
work=base/'test_424'
folder=base/'Tai_len_Gemini'
v=next(base.parent.glob('*/v4/output_28/H9_anh_phoi_nguong_424'))
def read(f):
    return f.read_text(encoding='utf-8-sig')
def put(f,txt):
    (folder/f).write_text(txt,encoding='utf-8-sig')
def rows(f):
    with f.open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))
def write(name,lines):
    with (folder/name).open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(lines[0]))
        writer.writeheader()
        writer.writerows(lines)
configs=[next(base.glob('camera_calibration_KD_*.json')),work/'homography_machine.json',work/'calib.json',work/'workpieces.json']
settings={'alpha':.424,'files':{f.relative_to(base).as_posix().replace('test_424/','v4/'):json.loads(read(f)) for f in configs},
          'goc_hieu_chuan':rows(work/'goc_charuco_64.csv'),'anh_goc':json.loads(read(base/'jpeg_meta.json'))}
put('02_H9.json',json.dumps(settings,indent=2,ensure_ascii=False))
src=read(base/'run_source.txt')
for f in sorted(work.glob('*.py')):
    code=read(f)
    assert 'H3_control' not in code and 'do_bien_dang_v3' not in code
    src+='\n# >>> MODULE '+f.name+'\n'+code+'\n'
compile(src,'03_H9_424.txt','exec')
put('03_H9_424.txt',src)
table=rows(v/'so_sanh.csv')
measured=rows(folder/'05_Tam_goc_kich_thuoc.csv')
refs={(r['anh'],r['component_id']):r for r in measured}
assert len(refs)==len(table)==74
for item in table:
    assert float(item['alpha'])==.424
    r=refs[item['anh'],item['id']]
    assert r['loai']==item['loai']
    for j,dim in enumerate(('chieu_dai_mm','chieu_rong_mm') if item['loai']=='chu_nhat' else ('d_ngoai_mm','d_trong_mm'),1):
        assert float(item[f'moi_{j}_mm'])==float(r[dim])
        if item[f'chuan_{j}_mm']:
            assert abs(float(item[f'e_moi_{j}_mm'])-float(r[dim])+float(item[f'chuan_{j}_mm']))<1e-8
    if item['dat_moi']:
        assert int(item['dat_moi'])==int(max(abs(float(item[f'e_moi_{i}_mm'])) for i in (1,2))<=.5)==1
print('orientations',Counter(r['loai'] for r in measured if r['goc_may_do']))
write('06_Doi_chieu_thuoc_kep.csv',table)
report=[]
for kind in ['mo_bia','vanh_khuyen','chu_nhat','tong']:
    group=[r for r in table if kind in [r['loai'],'tong']]
    valid=[r for r in group if r['chuan_1_mm'] and r['chuan_2_mm']]
    for phase in ['goc','moi']:
        e=np.array([[float(r[f'e_{phase}_{i}_mm']) for i in [1,2]] for r in valid])
        for dimension in [0,1,2]:
            errors=e.ravel() if not dimension else e[:,dimension-1]
            report.append(dict(loai=kind,alpha=.424 if phase=='moi' else .5,
                kich_thuoc='ca_hai' if not dimension else 'KT_'+str(dimension) if kind=='tong' else valid[0][f'kt_{dimension}'],
                so_luot=len(group),co_chuan=len(valid),dat_ca_hai=int((np.abs(e).max(1)<=.5).sum()),
                so_do=len(errors),bias_mm=errors.mean(),MAE_mm=np.abs(errors).mean(),
                RMSE_mm=np.sqrt(np.mean(errors**2)),max_abs_mm=abs(errors).max()))
print([r for r in report if r['kich_thuoc']=='ca_hai'])
write('04_Thong_ke_424.csv',report)
samples=[]
for f in sorted((work/'ket_qua_424/bien').glob('*.json')):
    obj=json.loads(read(f))
    for edge in obj['bien']:
        n=len(edge['uv_px'])
        assert n==len(edge['xy_mm'])
        ids=sorted(set(np.linspace(0,n-1,min(16,n),dtype=int).tolist()))
        edge['n_goc']=n
        edge['index']=ids
        for k in ['uv_px','xy_mm']:
            edge[k]=np.round(np.array(edge[k])[ids],5).tolist()
    samples.append(obj)
assert len(samples)==74
put('07_Bien_mau_424.json',json.dumps(samples,ensure_ascii=False))

