from pathlib import Path
import json,hashlib,csv,zipfile,os,re
from collections import Counter
base=Path(__file__).resolve().parent
folder=base/'Tai_len_Gemini'
def table(f):
    with f.open(encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))
results=table(folder/'05_Tam_goc_kich_thuoc.csv')
full=table(folder/'06_Doi_chieu_thuoc_kep.csv')
stats=table(folder/'04_Thong_ke_424.csv')
cfg=json.loads((folder/'02_H9.json').read_text(encoding='utf-8-sig'))
cal=cfg['files']['v4/homography_machine.json']
def metrics(kind,alpha):
    row=next(r for r in stats if r['loai']==kind and r['kich_thuoc']=='ca_hai' and float(r['alpha'])==alpha)
    return f"{row['dat_ca_hai']}/{row['co_chuan']}    | "+' | '.join(f'{float(row[key]):.6f}' for key in ('MAE_mm','RMSE_mm','max_abs_mm'))
assert len(set(r['anh'] for r in results))==45
assert len(cfg['goc_hieu_chuan'])==64
assert sum(r['dat_moi']=='1' for r in full)==72
assert all(float(r['alpha'])==.424 for r in full)
assert len(list((base/'Kiem_tra_Gemini/Tai_lap_H9_424/v4/ket_qua_424/bien').glob('*.json')))==74
doc="""H9    |    ĐO KÍCH THƯỚC, TÂM VÀ HƯỚNG PHÔI TỪ ẢNH
Bộ anh_phoi   •   ChArUco 9×9   •   α = 0,424   •   Cz = 445 mm

ĐỀ BÀI GỢI Ý CHO GEMINI
Hãy đọc gói này để viết phần cơ sở lý thuyết, quy trình xử lý ảnh, hiệu chuẩn, kết quả thực nghiệm và giới hạn của đồ án. Giải thích mỗi công thức, tên biến, đơn vị, cách dùng trong hàm Python tương ứng và chỉ ra tệp dữ liệu kiểm chứng. Dùng 0,424 làm cấu hình hiện tại. Đối chiếu bảng 04 với từng dòng 06, phân tích trường hợp sát dung sai và nguyên nhân có thể làm sai số thay đổi. Phân biệt thông số danh định, ước lượng hình học và số đo thước kẹp. Chỉ viện dẫn tài liệu có thể kiểm chứng, ghi rõ phần cần bổ sung nguồn. Tránh suy diễn độ chính xác của tâm hoặc góc từ kết quả đo kích thước.

1. Đọc dữ liệu
01 là hướng dẫn. 02 chứa K, D, ma trận H9, tư thế, độ dày phôi, tọa độ 64 góc và thông tin kiểm tra ảnh gốc. 03 là mã Python dạng văn bản. Tìm từng mô-đun theo dòng # >>> MODULE.
04 là thống kê. Chọn alpha=0.424 và kich_thuoc=ca_hai để xem cả hai kích thước theo loại phôi. Các dòng chỉ một kích thước và các dòng tổng cùng tổng hợp một bộ dữ liệu, nên không cộng dồn chúng. Cột dat_ca_hai luôn tính theo lượt, trên cả hai kích thước. Bias, MAE, RMSE và max_abs tính theo số đo.
05 chứa 74 lượt đo ở 42,4% với tâm, góc, SE(2), các trục và kích thước. 06 chứa chuẩn và sai số. Ghép hai tệp bằng (anh, component_id) ở 05 và (anh, id) ở 06. ID chỉ có ý nghĩa trong từng ảnh. Giá trị alpha=0,424 dùng chung cho mọi phôi, T là ngưỡng mức xám cục bộ. Trong 06, goc và moi lần lượt là mốc so sánh 50% và kết quả 42,4%. Cả hai đều có bù chiều cao. Mốc so sánh chỉ dùng đánh giá tác động của thay đổi ngưỡng.
07 chứa biên lấy mẫu cho 74 phôi, tối đa 16 điểm mỗi contour. Chỉ số index tham chiếu thứ tự gốc. Cùng chỉ số trong uv_px và xy_mm là cùng một điểm ảnh và tọa độ mm tương ứng. Dùng mã 03 để xuất lại toàn bộ điểm. 08 là ảnh hiệu chuẩn. 09 gồm bảng đánh dấu góc và 45 ảnh kết quả 42,4% kèm tên. 10 là 45 ảnh đầu vào JPEG nhúng nguyên gốc. Để đo lại, dùng ảnh được tách theo mã 03 thay vì chụp màn hình PDF.

2. Hệ đo và hiệu chuẩn
Ảnh 1920×1080. Giữ K và D từ hiệu chuẩn nội tại có sẵn. K là ma trận tiêu cự, điểm chính theo pixel. D theo thứ tự k1, k2, p1, p2, k3. Chỉ dùng bảng ChArUco 9×9 mới để tính H9. Cạnh ô 30 mm, marker 22 mm, DICT_5X5_50, 40 marker và 64 giao điểm. Sau khử méo bằng OpenCV với P=K, dùng findHomography và RANSAC (0,75 mm) từ góc ảnh tới hệ bảng. Đăng ký theo cạnh bàn, nhân H9 = B Hb để chuyển sang hệ máy. Có 64/64 inlier. RMS trên điểm dùng để khớp 0,1030 mm, lớn nhất 0,2042 mm. RMS chiếu lại pose 1,6657 px. Đây là các chỉ số khác nhau.
Với pixel gốc (u,v), tìm (u',v') đã khử méo. Tính (a,b,w)ᵀ = H9 (u',v',1)ᵀ và q0=(a/w,b/w). Đơn vị q0 là mm. Hệ máy có X sang phải, Y lên trên, Z=0 tại mặt bàn. Trên ảnh bảng, tờ in che mốc dưới trái. Gốc hiệu chuẩn là giao mép trái với đường song song mép trên qua đầu mút phải dưới.
Pose dùng solvePnP, P_cam=R P_may+t, C_pose=−Rᵀt. V4 giữ Cxy từ pose, dùng Cz quy ước 445 mm. Mặt phôi song song bàn ở cao độ h. Tính qh=Cxy+(1−h/445)(q0−Cxy) cho từng điểm, rồi mới khớp hình. Mở bia, vành khuyên dùng h=2 mm, chữ nhật dùng 2,7 mm danh định. Hệ số tương ứng 0,995506 và 0,993933.
Gốc cộng vàng trên ảnh đo được tìm ở góc vuông tam giác trắng để hiển thị. Tâm và biên mm của lần đo này giữ gốc H9 cố định. Muốn đổi sang gốc dấu cộng thì chiếu pixel gốc đó tới Z=0 và trừ tọa độ thu được khỏi tâm phôi và Cxy một cách nhất quán. Cần xác minh mốc máy bằng chuẩn độc lập. Ảnh có độ dịch mốc bàn 4,335–6,142 px so với ảnh H9, vượt ngưỡng kiểm tra 3 px. Phép thử chủ động dùng H9 trên toàn bộ ảnh theo yêu cầu. Rung khi đặt bàn là một giả thuyết.

3. Ngưỡng và hình học
Mã segment tạo mặt nạ bàn, lấy kênh đỏ và dùng Otsu để tìm thành phần liên thông sơ bộ. Lõi lấy bằng co mặt nạ 5×5. Vùng nền là phần giãn 11×11 trừ phần giãn 7×7. Gọi bg và fg là trung vị mức đỏ ở nền và lõi. Mỗi phôi dùng T=bg+0,424(fg−bg). Hàm find_contours nội suy mức T dưới pixel và chuyển hàng/cột sang u,v. Ngưỡng được tính riêng từ độ sáng từng phôi, cùng tỷ lệ cho biên ngoài, lỗ, dấu và mọi loại. Không dịch biên cố định theo pixel, không cộng hệ số riêng cho từng loại.
Giảm T làm vùng sáng có xu hướng mở rộng và lỗ tối thu lại. Mức dịch xấp xỉ ΔT chia cho độ dốc cường độ dọc pháp tuyến. Với biến đổi mức xám R'=aR+b, a>0, T'=aT+b khi mặt nạ và vùng lấy mẫu ổn định, chưa có bão hòa hay làm tròn. Bóng đổ, tương phản và đáp ứng phi tuyến có thể làm lệch biên. Chưa có ngưỡng lux thực nghiệm cho đèn phòng.
RANSAC chọn tập điểm phù hợp, sau đó khớp lại đường tròn hoặc đường thẳng. Dung sai khớp 0,24 mm cho đường tròn và 0,60 mm cho đường thẳng. Vành khuyên lấy trung bình tâm hai đường tròn, mở bia lấy tâm lỗ chính. Dùng dấu nhỏ để định hướng, trục X phôi hướng theo dấu với vành khuyên và ngược hướng dấu với mở bia. Chữ nhật dùng giao bốn đường thẳng, trung bình bốn đỉnh cho tâm, trung bình các cạnh đối cho kích thước, trục X theo cạnh dài với tính nhập nhằng 180°.
Cho vector trục đơn vị u=(ux,uy), v=(−uy,ux). Góc máy là atan2(uy,ux) đổi sang độ. Điểm máy = tâm + x_phôi u + y_phôi v. se2 lưu ma trận thuần nhất có ba cột u,v,tâm và hàng cuối [0,0,1]. Góc ảnh cục bộ được tính từ các trục chiếu trở lại ảnh với chiều dọc đổi dấu.

4. Kiểm tra trên 45 ảnh
74 lượt gồm 31 mở bia, 22 vành khuyên, 21 chữ nhật. Thiếu chuẩn của RNG_MULTI_2 ID 6 và RNG_MULTI_3 ID 3. Còn 72 lượt, 144 số đo đối chiếu. Kích thước 1 và 2 là D ngoài và D trong, hoặc chiều dài và chiều rộng. Sai số e = đo − chuẩn. Một lượt đạt nếu cả hai |e| ≤ 0,5 mm, xét trước khi làm tròn. MAE = trung bình |e|, RMSE = căn của trung bình e².

Nhóm và ngưỡng       | Đạt      | MAE mm   | RMSE mm  | max |e| mm
"""
for kind,label in [('mo_bia','Mở bia'),('vanh_khuyen','Vành khuyên'),('chu_nhat','Chữ nhật'),('tong','Toàn bộ')]:
    for alpha in (.5,.424):
        r=next(r for r in stats if r['loai']==kind and r['kich_thuoc']=='ca_hai' and float(r['alpha'])==alpha)
        doc+=f"{label:12} {alpha*100:4.1f}% | {r['dat_ca_hai']}/{r['co_chuan']}      | "+' | '.join(f'{float(r[k]):.6f}' for k in ['MAE_mm','RMSE_mm','max_abs_mm'])+'\n'
doc+="""
Hai phép đo sát ngưỡng nhất
"""
worst=sorted([(abs(float(r[f'e_moi_{i}_mm'])),r['anh'],r['ma'],r[f'kt_{i}'],float(r[f'e_moi_{i}_mm'])) for r in full if r['chuan_1_mm'] for i in [1,2]],reverse=True)
for _,name,code,field,e in worst[:2]:
    doc+=f"{name} · {code} · {field} · {e:+.6f} mm\n"
doc+="""
Ngưỡng 42,4% được lựa chọn sau khi khảo sát chính bộ ảnh này. 72/72 là tỷ lệ đạt trên các lượt có chuẩn trong bộ phát triển. Mã chuẩn được ghép theo kích thước nên có thể nhầm giữa các mẫu gần nhau. Nhiều ảnh là chụp lặp. Chưa có dữ liệu độc lập xác nhận độ chính xác tuyệt đối của tâm và góc hay khả năng tổng quát sang lô mới. Khi viết báo cáo, phân biệt độ lặp lại, sai số kích thước, độ khớp của H và độ chính xác tọa độ máy.

5. Chạy lại
Giải nén vào thư mục có đường dẫn ngắn. Trong thư mục chứa 10 tệp, với Python 3.13, dùng:
python -m pip install opencv-python==5.0.0.93 numpy==2.5.4 scikit-image==0.26.0
python 03_H9_424.txt

Chạy tệp TXT như mã Python. Tệp 03 chứa chương trình chính, sau đó là mã từng mô-đun. Chương trình khôi phục cấu trúc Tai_lap_H9_424, kiểm tra SHA-256 của từng JPEG trong PDF gốc, tính lại H9, đo ảnh, đối chiếu tệp 05 và xuất toàn bộ biên dưới pixel, tâm, góc, kích thước vào v4/ket_qua_424. Giữ nguyên tên 10 tệp và nội dung PDF gốc. Cần bản Python có cv2.aruco.CharucoDetector. Nếu chỉ tổng hợp lý thuyết, có thể đọc trực tiếp cả 10 tệp.

Gợi ý yêu cầu Gemini
Dựa vào tệp 01–10, viết bằng tiếng Việt phần cơ sở lý thuyết, thiết kế thuật toán và đánh giá thực nghiệm của hệ thống đo phôi. Liên kết từng phương trình với hàm Python tương ứng và đơn vị. Lấy alpha 0,424, H9 ChArUco 9×9, Cz=445 mm và bù thị sai làm cấu hình chính. Kiểm tra thống kê từ tệp 06, chỉ dùng alpha 0,50 làm đối chứng. Trình bày các giới hạn về nhãn chuẩn, ánh sáng và kiểm chứng trên dữ liệu độc lập. Phân biệt kết luận thực nghiệm với giả thuyết và ghi rõ chỗ cần trích dẫn tài liệu khoa học.
"""
(folder/'01_Doc_truoc_H9_424.txt').write_text(doc,encoding='utf-8-sig')
files=sorted(folder.iterdir())
assert len(files)==10 and all(f.is_file() and not f.is_symlink() for f in files)
assert sum(f.stat().st_size for f in files)<100000000
for f in files:
    if f.suffix in ('.txt','.json','.csv'):
        assert not re.search(r'(?i)(?:[/\\]raw[/\\]|\bCIR_P|H3_control|ket_qua_raw|demo_1214|phoi_tron)',f.read_text(encoding='utf-8-sig')),f
target=base.parent/'H9_anh_phoi_42_4_Gemini.zip'
with zipfile.ZipFile(target,'x',compression=zipfile.ZIP_DEFLATED) as z:
    for f in files:
        z.write(f,f.name,compress_type=zipfile.ZIP_STORED if f.suffix in ('.pdf','.jpg') else zipfile.ZIP_DEFLATED)
with zipfile.ZipFile(target) as z:
    assert len(z.namelist())==10 and z.testzip() is None
    for f in files:
        assert z.read(f.name)==f.read_bytes()
print('Verified',target,target.stat().st_size,len(files),worst[:2])

