from pathlib import Path
import csv,json,hashlib,zipfile,shutil,re
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
from PIL import Image
import io

base=Path(__file__).resolve().parent
src=base/'H9'
v=src/'khu_shade/v4'
out=v/'output_28'
dest=out/'H9_anh_phoi_chi_bu_thi_sai'
folder=base.parent/'H9_Gemini'
folder.mkdir(exist_ok=True)
def read(f):
    return f.read_text(encoding='utf-8-sig')
def write(name,content):
    (folder/name).write_text(content,encoding='utf-8-sig')
def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def join(files):
    return '\n\n'.join('===== '+f.relative_to(src).as_posix()+' =====\n'+read(f) for f in files)
info=read(src/'README.md')
guide="""H9 | Tài liệu đọc trực tiếp trên Gemini
Các tệp số 01–09 là bản đọc. Tên thư mục và lệnh trong hướng dẫn bên dưới chỉ cấu trúc của bản ZIP chạy độc lập. Tệp 02 chứa K, D, H, pose, chiều cao quy ước và 64 góc chuẩn. Tệp 03–04 ghép nguyên văn từng mô-đun Python với đường dẫn ở đầu mỗi phần.
Tệp 05 và 06 nối theo anh và component_id (id ở bảng so sánh). Tệp 07 minh họa một phần các điểm biên mỗi đường, có chỉ số gốc. Bản ZIP giữ toàn bộ điểm. Tệp 08 là ảnh hiệu chuẩn gốc. Tệp 09 có ảnh kiểm tra hiệu chuẩn, 45 ảnh đo đã vẽ lại, mỗi trang có tên ảnh. Hãy dùng ảnh gốc trong ZIP khi cần đo pixel.
Câu hỏi gợi ý: Hãy lần theo một lượt phôi từ biên ảnh tới tọa độ máy, đối chiếu với thước kẹp và giải thích quy ước gốc H9 cùng dấu cộng vàng. Phân biệt số đo trực tiếp, bù chiều cao và các mô hình bù thực nghiệm.
"""
write('01_Huong_dan_H9.txt',guide+'\n'+info)
write('02_Thong_so_va_64_goc.txt',join([v.parent/'camera_calibration_KD_reference.json',v/'homography_machine.json',v/'calib.json',v/'workpieces.json',v/'goc_charuco_64.csv',dest/'goc_hien_thi.csv']))
write('03_Ma_hieu_chuan_va_do_phoi.txt',join([v/name for name in ['fit_homography_v4.py','geometry_v4.py','bien_hinh_hoc.py','do_bien_dang_v4.py','fit_parts_v4.py']]))
write('04_Ma_tinh_toan_va_kiem_tra.txt',join([v/name for name in ['do_anh_phoi_H9.py','xuat_bien_H9.py','kiem_tra_H9.py','test_v4.py','output_28/ve_lai_anh_phoi.py','output_28/chay_lai.py','summarize_v4.py','output_28/phan_tich.py','output_28/bu_anh_phoi.py','output_28/bu_duong_kinh.py']]))
for f,name in [('ket_qua.csv','05_Tam_goc_kich_thuoc.csv'),('so_sanh.csv','06_So_sanh_thuoc_kep.csv')]:
    shutil.copyfile(dest/f,folder/name)
parts=[]
for file in sorted((dest/'bien').glob('*.json')):
    data=json.loads(read(file))
    for line in data['bien']:
        n=len(line['uv_px'])
        assert n==len(line['xy_mm'])
        ids=sorted({round(i*(n-1)/min(19,n-1)) for i in range(min(20,n))}) if n>1 else list(range(n))
        line['so_diem_goc']=n
        line['index']=ids
        for key in ['uv_px','xy_mm']:
            line[key]=[[round(t,4) for t in line[key][i]] for i in ids]
    parts.append(data)
write('07_Bien_mau_74_phoi.json',json.dumps(parts,ensure_ascii=False,allow_nan=False))
shutil.copyfile(v/'charuco9x9.jpg',folder/'08_ChArUco_9x9.jpg')
pdf=canvas.Canvas(str(folder/'09_Anh_danh_dau_H9.pdf'),pagesize=(1000,610))
pdf.setTitle('H9 - ChArUco 9x9 | 45 images')
images=[v/'charuco9x9_debug.png',v/'do_lech_goc_ban_H9_MB_MULTI_1.png',*sorted(dest.glob('*.png'))]
assert len(images)==47
for i,file in enumerate(images,1):
    with Image.open(file) as img:
        img=img.convert('RGB')
        img.thumbnail((1600,900))
        buf=io.BytesIO()
        img.save(buf,'JPEG',quality=88,subsampling=0)
        buf.seek(0)
        pdf.setFont('Helvetica-Bold',14)
        pdf.drawString(24,580,file.stem)
        pdf.drawRightString(975,580,f'{i} / {len(images)}')
        pdf.drawImage(ImageReader(buf),20,14,width=960,height=554,preserveAspectRatio=True)
        pdf.showPage()
pdf.save()
assert len(rows(folder/'05_Tam_goc_kich_thuoc.csv'))==len(rows(folder/'06_So_sanh_thuoc_kep.csv'))==len(parts)==74
assert len(list(folder.iterdir()))==9
print('Direct:',sum(f.stat().st_size for f in folder.iterdir()),flush=True)
def pack(name,entries):
    with zipfile.ZipFile(base.parent/name,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as arc:
        for path,content in entries.items():
            arc.writestr(path,content,compress_type=zipfile.ZIP_STORED if path.endswith(('.jpg','.png','.pdf')) else zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(base.parent/name) as arc:
        assert arc.testzip() is None
        assert set(arc.namelist())==set(entries)
        assert all(arc.read(k)==v for k,v in entries.items())
    print(name,len(entries),(base.parent/name).stat().st_size,flush=True)
pack('H9_Gemini_9_tep.zip',{f.name:f.read_bytes() for f in folder.iterdir()})
files={}
for f in src.rglob('*'):
    if not f.is_file() or '__pycache__' in f.parts or f.name=='SHA256SUMS.txt':continue
    if f.suffix.lower()=='.png' and f.name.endswith('_ketqua.png'):continue
    files[f.relative_to(src).as_posix()]=f.read_bytes()
brief="""# Bản gọn để chạy lại H9

Gói giữ toàn bộ ảnh đầu vào, mã, thông số, CSV, JSON biên và các tài liệu phân tích. Để giảm dung lượng, 215 ảnh PNG đánh dấu được tạo lại từ ảnh gốc. Từ thư mục v4, chạy output_28/ve_lai_anh_phoi.py cho 45 ảnh chỉ bù thị sai. Chạy output_28/chay_lai.py cho hai bộ ảnh theo gốc tam giác. Hướng dẫn cài đặt bên dưới.

"""
files['README.md']=(brief+info.replace('Trong thư mục trên có 45 ảnh đánh dấu,','Sau khi chạy ve_lai_anh_phoi.py, thư mục trên có 45 ảnh đánh dấu,')).encode()
files['SHA256SUMS.txt']=''.join(hashlib.sha256(b).hexdigest()+'  '+k+'\n' for k,b in sorted(files.items())).encode()
assert len([k for k in files if '/bien/' in k and k.endswith('.json')])==74
assert len([k for k in files if '/anh_phoi/' in k and k.endswith('.jpg')])==45
pack('H9_Gon_Chay_Doc_Lap.zip',{'H9/'+k:b for k,b in files.items()})

