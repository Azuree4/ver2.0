"""Tạo báo cáo HTML và biểu đồ từ mã demo_phoi cùng bảng kết quả CSV."""
import csv
import html
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
CSV_PATH = HERE / "ket_qua" / "bang_ket_qua.csv"
SAMPLE = "WIN_20261210_15_58_10_Pro"
OUT_HTML = HERE / "bao_cao_demo_phoi.html"
OUT_CHART = HERE / "ket_qua" / "bieu_do_D_tam.png"


def read_data():
    with CSV_PATH.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def create_chart(rows):
    classes = ["mo bia", "vanh khuyen", "dia tron dac"]
    labels = ["Mở bia", "Vành khuyên", "Đĩa tròn đặc"]
    values = [[float(r["D_tam_mm"]) for r in rows if r["lop"] == cls]
              for cls in classes]
    fig, ax = plt.subplots(figsize=(9.2, 5.0), constrained_layout=True)
    ax.axhspan(41.85, 42.15, color="#dcefe5", alpha=0.8,
               label="Dải thiết kế 42 ± 0,15 mm")
    ax.axhline(42.0, color="#26845b", linewidth=1.5, linestyle="--",
               label="Đường kính danh nghĩa 42 mm")
    ax.boxplot(values, positions=np.arange(1, 4), widths=0.38,
               showfliers=False, patch_artist=True,
               boxprops={"facecolor": "#dce9f4", "edgecolor": "#356b91"},
               medianprops={"color": "#173f5f", "linewidth": 1.5},
               whiskerprops={"color": "#356b91"},
               capprops={"color": "#356b91"})
    for i, vals in enumerate(values, start=1):
        jitter = np.linspace(-0.09, 0.09, len(vals)) if len(vals) > 1 else [0]
        ax.scatter(i + jitter, vals, s=28, color="#245b85", zorder=3)
        ax.scatter(i, statistics.mean(vals), marker="D", s=42,
                   color="#c45137", zorder=4)
    ax.set_xticks([1, 2, 3], labels)
    ax.set_ylabel("D_tam (mm)")
    ax.set_title("Đường kính D_tam theo lớp phôi trong CSV")
    ax.set_ylim(min(float(r["D_tam_mm"]) for r in rows) - 0.18, 42.28)
    ax.grid(axis="y", color="#d7dde3", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    fig.savefig(OUT_CHART, dpi=180, facecolor="white")
    plt.close(fig)


def summarize(rows):
    classes = ["mo bia", "vanh khuyen", "dia tron dac"]
    labels = {"mo bia": "Mở bia", "vanh khuyen": "Vành khuyên",
              "dia tron dac": "Đĩa tròn đặc"}
    stats = {}
    for cls in classes:
        group = [r for r in rows if r["lop"] == cls]
        diam = [float(r["D_tam_mm"]) for r in group]
        ang = [float(r["goc_deg"]) for r in group if r["goc_deg"].strip()]
        stats[cls] = {
            "label": labels[cls], "n": len(group),
            "mean": statistics.mean(diam), "sd": statistics.stdev(diam) if len(diam) > 1 else 0,
            "min": min(diam), "max": max(diam),
            "bias": statistics.mean(diam) - 42.0,
            "within": sum(41.85 <= x <= 42.15 for x in diam),
            "angles": len(ang), "angle_min": min(ang) if ang else None,
            "angle_max": max(ang) if ang else None,
        }
    thresholds = sorted({float(r["nguong_a"]) for r in rows})
    return stats, thresholds


def fmt(v, digits=2):
    return f"{v:.{digits}f}".replace(".", ",")


def make_table(stats):
    lines = []
    for cls in ["mo bia", "vanh khuyen", "dia tron dac"]:
        s = stats[cls]
        angle = (f"{fmt(s['angle_min'])}–{fmt(s['angle_max'])}°"
                 if s["angle_min"] is not None else "—")
        lines.append(
            f"<tr><th>{s['label']}</th><td>{s['n']}</td>"
            f"<td>{fmt(s['mean'], 4)}</td><td>{fmt(s['sd'], 3)}</td>"
            f"<td>{fmt(s['min'])}–{fmt(s['max'])}</td>"
            f"<td>{fmt(s['bias'], 4)}</td><td>{s['within']}/{s['n']}</td>"
            f"<td>{angle} ({s['angles']} mẫu)</td></tr>"
        )
    return "\n".join(lines)


def flow_svg():
    boxes = [
        (70, 45, 700, 66, "Ảnh đầu vào", "Đọc ảnh chụp trong thư mục anh/"),
        (70, 155, 700, 86, "1 · Xác định tấm nền", "HSV → ngưỡng màu xanh → contour nền → ROI và co ROI"),
        (70, 285, 700, 86, "2 · Tách vùng phôi", "LAB → làm mượt a* → Otsu trong ROI → mặt nạ nhị phân"),
        (70, 415, 700, 86, "3 · Tìm contour và cấu trúc lỗ", "Contour ngoài / contour con → lọc ứng viên → phân lớp theo số lỗ"),
        (70, 545, 700, 102, "4 · Tìm tâm và hướng", "Ellipse cho tâm; L* và thành phần liên thông tìm chấm tối;"),
        (70, 647, 700, 38, "", "mở bia dùng lỗ quai; vành khuyên dùng chấm định hướng"),
        (70, 735, 700, 102, "5 · Đổi sang hệ tọa độ máy", "Khử méo điểm ảnh → homography → tọa độ mm → trừ gốc O"),
        (70, 865, 700, 86, "6 · Tính thông số", "X, Y tâm · góc · D_tam · D_bao"),
        (70, 995, 700, 100, "7 · Lưu kết quả", "Ảnh trung gian và ảnh chồng trục / contour;"),
        (70, 1095, 700, 40, "", "CSV tổng hợp"),
    ]
    svg = ['<svg class="flow" viewBox="0 0 840 1180" role="img" aria-label="Lưu đồ quy trình demo phôi">',
           '<title>Lưu đồ quy trình demo phôi</title>',
           '<desc>Từ ảnh đầu vào đến tách nền, contour, tâm, góc, tọa độ máy và CSV.</desc>',
           '<defs><marker id="arrow" markerWidth="10" markerHeight="10" refX="7" refY="3" orient="auto"><path d="M0,0 L0,6 L8,3 z" fill="#48627a"/></marker></defs>']
    for y1, y2 in [(111, 155), (241, 285), (371, 415), (501, 545),
                   (685, 735), (837, 865), (951, 995)]:
        svg.append(f'<line x1="420" y1="{y1}" x2="420" y2="{y2-6}" stroke="#48627a" stroke-width="2" marker-end="url(#arrow)"/>')
    for x, y, w, h, title, detail in boxes:
        if title:
            svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="#f3f7fa" stroke="#7390a8" stroke-width="1.5"/>')
            svg.append(f'<text x="{x+22}" y="{y+28}" class="flow-title">{html.escape(title)}</text>')
            if detail:
                svg.append(f'<text x="{x+22}" y="{y+56}" class="flow-detail">{html.escape(detail)}</text>')
        else:
            svg.append(f'<text x="{x+22}" y="{y+25}" class="flow-detail">{html.escape(detail)}</text>')
    svg.append('</svg>')
    return "\n".join(svg)


def main():
    rows = read_data()
    if not rows:
        raise SystemExit(f"CSV rỗng: {CSV_PATH}")
    create_chart(rows)
    stats, thresholds = summarize(rows)
    sample_path = f"ket_qua/{SAMPLE}"
    image_count = len({r['anh'] for r in rows})
    threshold_text = ", ".join(fmt(x, 0) for x in thresholds)
    total = len(rows)
    outside = sum(not (41.85 <= float(r["D_tam_mm"]) <= 42.15) for r in rows)
    table = make_table(stats)
    doc = f'''<!doctype html>
<html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Báo cáo demo xử lý phôi</title>
<style>
@page {{ size: A4; margin: 18mm 17mm 18mm; }}
* {{ box-sizing: border-box; }} body {{ font-family: Arial, "Noto Sans", sans-serif; color:#202a33; line-height:1.55; max-width: 980px; margin: 24px auto; padding: 0 24px; }}
h1,h2,h3 {{ color:#173c57; line-height:1.25; }} h1 {{ font-size:2rem; margin-top:0; }} h2 {{ border-bottom:1px solid #bac8d2; padding-bottom:.25em; margin-top:2em; }} h3 {{ margin-top:1.5em; }}
.cover {{ padding: 54px 10px 32px; border-bottom:4px solid #2d6c8e; }} .subtitle {{ color:#526574; font-size:1.08rem; }}
.note {{ background:#f3f7fa; border-left:4px solid #4380a2; padding:12px 16px; margin:18px 0; }}
figure {{ margin:20px 0 28px; break-inside:avoid; }} figure img {{ display:block; max-width:100%; height:auto; margin:0 auto; }} .wide {{ width:100%; }} .half {{ width:min(100%,680px); }} figcaption {{ color:#526574; font-size:.92rem; text-align:center; margin-top:8px; }}
.pair {{ display:grid; grid-template-columns:1fr 1fr; gap:16px; }} .pair figure {{ margin:12px 0; }} .pair img {{ width:100%; }}
.flow {{ display:block; width:min(100%,760px); margin:auto; }} .flow-title {{ font:600 17px Arial,sans-serif; fill:#173c57; }} .flow-detail {{ font:14px Arial,sans-serif; fill:#354957; }}
table {{ width:100%; border-collapse:collapse; font-size:.9rem; margin:16px 0; }} th,td {{ border-bottom:1px solid #cbd5dc; padding:8px 7px; text-align:right; vertical-align:top; }} th:first-child,td:first-child {{ text-align:left; }} thead th {{ background:#f1f5f7; }}
code {{ background:#f1f4f6; padding:1px 4px; }} .formula {{ font-family:Cambria,serif; background:#f7f9fa; padding:8px 12px; }} .small {{ font-size:.9rem; color:#435461; }} .page {{ break-before:page; }} .source {{ border-top:1px solid #bac8d2; margin-top:32px; padding-top:12px; }}
@media print {{ body {{ max-width:none; margin:0; padding:0; }} a {{ color:inherit; text-decoration:none; }} }}
@media (max-width:700px) {{ .pair {{ grid-template-columns:1fr; }} }}
</style></head><body>
<header class="cover"><p class="small">BÁO CÁO KỸ THUẬT · BẢN NHÁP TỪ DEMO OFFLINE</p><h1>Quy trình nhận dạng và đo phôi trên nền xanh</h1><p class="subtitle">Tách nền, phân lớp, xác định tâm và hướng, đổi tọa độ ảnh sang tọa độ bàn máy</p><p><b>Phạm vi:</b> ảnh chụp sẵn trong <code>demo_phoi/anh</code>, mã xử lý trong <code>demo_phoi/demo.py</code> và bảng <code>ket_qua/bang_ket_qua.csv</code>.</p></header>

<section><h2>Tóm tắt</h2><p>Báo cáo trình bày pipeline xử lý ảnh cho ba lớp phôi: mở bia, vành khuyên và đĩa tròn đặc. Chương trình tạo vùng quan tâm từ nền xanh, phân đoạn phôi bằng ngưỡng Otsu trên kênh a*, dùng cấu trúc contour để phân lớp, ước lượng tâm và hướng, sau đó đổi điểm ảnh sang hệ tọa độ máy theo homography và hiệu chỉnh camera hiện có.</p><p>Bảng CSV hiện có <b>{total} kết quả từ {image_count} ảnh</b>: mở bia {stats['mo bia']['n']}, vành khuyên {stats['vanh khuyen']['n']}, đĩa tròn đặc {stats['dia tron dac']['n']}. Đây là kết quả sơ bộ trên ảnh chụp sẵn; chưa có bộ đo chuẩn độc lập để kết luận sai số thực của hệ thống.</p></section>

<section><h2>1. Mục tiêu và phạm vi</h2><p>Mục tiêu của demo là kiểm chứng chuỗi xử lý từ ảnh màu đến thông số hình học của phôi trên mặt bàn. Mỗi đối tượng được xuất với tâm <code>X_mm, Y_mm</code>, hướng <code>goc_deg</code> nếu lớp có dấu định hướng, đường kính khớp tâm <code>D_tam_mm</code>, đường kính bao <code>D_bao_mm</code> và ngưỡng Otsu <code>nguong_a</code>.</p><p>Pipeline hiện nhận dạng ba hình dạng có contour lỗ rõ trong bộ ảnh. Hệ trục bàn máy được vẽ tại gốc O; với mở bia và vành khuyên, hệ trục cục bộ được đặt tại tâm lỗ trong. Hình chữ nhật chưa có trong kết quả phân lớp hiện tại; cần ảnh mẫu để bổ sung quy tắc cạnh dài.</p></section>

<section><h2>2. Lưu đồ tổng thể</h2><figure>{flow_svg()}<figcaption>Hình 1. Lưu đồ xử lý theo thứ tự thực thi của demo.</figcaption></figure></section>

<section><h2>3. Dữ liệu và quy ước tọa độ</h2><p>Đầu vào là các ảnh màu trong thư mục <code>anh/</code>. Các tệp trong <code>ket_qua/&lt;tên_ảnh&gt;/</code> lưu ảnh gốc, ảnh khử méo để tham khảo, kênh a*, mặt nạ Otsu, contour, ảnh kết quả chồng trục và ảnh kiểm tra chấm. Phân đoạn màu chạy trên ảnh gốc; khử méo được dùng trong phép chuyển đổi tọa độ điểm. Bảng CSV ở thư mục <code>ket_qua/</code> gom một dòng cho mỗi đối tượng nhận dạng được.</p><ul><li>Đơn vị tọa độ đầu ra là mm; gốc bàn O là góc vuông tam giác trắng ở góc dưới trái.</li><li>Trục bàn +X hướng sang phải, +Y hướng lên; góc tăng ngược chiều kim đồng hồ tính từ +X.</li><li>Hệ cục bộ mở bia: gốc tại tâm lỗ trong, +X hướng từ tâm vòng đến lỗ quai.</li><li>Hệ cục bộ vành khuyên: gốc tại tâm lỗ trong, +X hướng tới tâm chấm tối định hướng.</li><li>Trục +Y cục bộ được dựng vuông góc +X theo cùng quy tắc tay phải.</li></ul><div class="pair"><figure><img src="{sample_path}/1_anh_goc.png" alt="Ảnh đầu vào gốc"><figcaption>Hình 2a. Ảnh đầu vào.</figcaption></figure><figure><img src="{sample_path}/6_ket_qua.png" alt="Kết quả có contour và hệ trục"><figcaption>Hình 2b. Kết quả có contour, tâm và các hệ trục.</figcaption></figure></div></section>

<section class="page"><h2>4. Phương pháp xử lý</h2>
<h3>4.1. Tạo vùng quan tâm nền xanh</h3><p>Ảnh BGR được chuyển sang HSV. Mã dùng dải màu xanh cấu hình sẵn để tạo mặt nạ nền, tìm contour ngoài lớn nhất, lấy convex hull và tô thành ROI. ROI được co bằng kernel để tránh vùng sát rìa tấm nền lẫn vào phân đoạn phôi. Đây là ngưỡng màu cố định, không tự thích nghi theo ảnh.</p>
<h3>4.2. Phân đoạn phôi bằng kênh a*</h3><p>Ảnh cũng được chuyển sang LAB. Kênh a* được làm mượt Gaussian trước khi áp Otsu. Otsu chỉ tính trên pixel thuộc ROI; giá trị ngưỡng ghi trong CSV là {threshold_text}. Kết quả là mặt nạ nhị phân của các vùng có màu khác nền xanh.</p><figure><img class="half" src="{sample_path}/3_kenh_a.png" alt="Kênh a*"><figcaption>Hình 3. Kênh a* sau làm mượt nhẹ.</figcaption></figure><figure><img class="half" src="{sample_path}/4_mat_na_otsu.png" alt="Mặt nạ Otsu"><figcaption>Hình 4. Mặt nạ nhị phân sau ngưỡng Otsu trong ROI.</figcaption></figure>
<h3>4.3. Contour và phân lớp</h3><p>Mã lấy contour theo quan hệ cha–con. Contour ngoài đủ diện tích và số điểm được xem là ứng viên phôi; contour con đủ diện tích được xem là lỗ. Không có lỗ thì phân lớp đĩa tròn đặc; một lỗ thì phân lớp vành khuyên; từ hai lỗ trở lên thì phân lớp mở bia. Vì vậy việc lỗ nhỏ bị lấp hoặc dính với biên có thể làm thay đổi số lỗ và kéo theo nhầm lớp.</p><figure><img class="half" src="{sample_path}/5_bien.png" alt="Contour của mặt nạ"><figcaption>Hình 5. Contour truy xuất từ mặt nạ phân đoạn; các bậc pixel ở biên vẫn có thể nhìn thấy.</figcaption></figure>
<h3>4.4. Vùng thịt và chấm tối</h3><p>Vùng thịt được dựng bằng cách tô contour ngoài rồi trừ các contour lỗ đã nhận diện; sau đó co nhẹ để giảm ảnh hưởng của mép. Chương trình tính trung vị độ sáng L* trong vùng thịt, chọn pixel tối hơn ngưỡng tương đối làm ứng viên, rồi gom thành phần liên thông. Ứng viên phải nằm trong khoảng diện tích cấu hình của mã và cách biên vùng gỗ tối thiểu một khoảng nhỏ; ứng viên lớn nhất được chọn. Ảnh kiểm tra đánh dấu ứng viên đạt (vòng xanh lá), bị loại (vòng cam), và tâm ứng viên được chọn (dấu chữ thập xanh dương).</p><figure><img class="wide" src="{sample_path}/7_kiem_tra_dau.png" alt="Ảnh chẩn đoán phát hiện chấm tối"><figcaption>Hình 6. Ảnh chẩn đoán chấm. Các ứng viên màu xanh lá được giữ; màu cam bị loại do sát biên; dấu xanh dương là tâm ứng viên đã chọn. Cần kiểm tra trực quan ở các ảnh có bóng đổ hoặc cạnh phôi tối.</figcaption></figure>
<h3>4.5. Tâm, đường kính và góc</h3><p>Tâm của hình chính được lấy từ ellipse khớp contour trong tọa độ mm. <code>D_tam_mm</code> là trung bình hai trục ellipse. <code>D_bao_mm</code> là đường kính gấp đôi bán kính đường tròn nhỏ nhất bao contour ngoài. Góc mở bia lấy hướng từ tâm lỗ trong tới tâm lỗ quai; góc vành khuyên lấy hướng từ tâm lỗ trong tới tâm thành phần tối được chọn. Đĩa đặc không có hướng nên ô góc để trống.</p><p class="formula">θ = atan2(ΔY, ΔX), quy đổi về [0°, 360°)</p>
<h3>4.6. Đổi tọa độ pixel sang bàn máy</h3><p>Các điểm đo được khử méo bằng thông số camera hiện có, biến đổi qua homography về mặt phẳng bảng, đổi tỉ lệ sang mm, đảo chiều trục Y theo quy ước máy và áp hiệu chỉnh chiều cao của mặt phôi. Gốc O được ước lượng từ giao của hai cạnh tấm nền sau biến đổi; tọa độ đối tượng được trừ O. Mã vẽ các trục bằng phép chiếu ngược của tọa độ máy lên ảnh. Các JSON calibration/homography được dùng nguyên trạng trong demo.</p></section>

<section class="page"><h2>5. Kết quả sơ bộ</h2><p>Bảng dưới được tổng hợp trực tiếp từ CSV. Độ lệch trung bình được tính bằng trung bình <code>D_tam_mm − 42 mm</code>; giá trị âm nghĩa là kết quả nhỏ hơn kích thước danh nghĩa do bạn cung cấp. Dải so sánh 42 ± 0,15 mm dùng thông số thiết kế/gia công bạn cung cấp, không phải tiêu chuẩn đo độc lập.</p><table><thead><tr><th>Lớp phôi</th><th>n</th><th>Trung bình D_tam (mm)</th><th>Độ lệch chuẩn (mm)</th><th>Min–max (mm)</th><th>Lệch TB so 42 (mm)</th><th>Trong dải 41,85–42,15</th><th>Góc có trong CSV</th></tr></thead><tbody>{table}</tbody></table><p><b>Quan sát:</b> {outside}/{total} giá trị D_tam trong CSV nằm ngoài dải so sánh thiết kế đã nêu; các giá trị đều thấp hơn cận dưới. Đây là độ lệch của pipeline hiện tại, không thể quy riêng cho gia công, thị sai, méo ống kính hay contour nếu chưa có chuẩn đo kiểm độc lập.</p><figure><img class="half" src="ket_qua/bieu_do_D_tam.png" alt="Phân bố đường kính D_tam theo lớp"><figcaption>Hình 7. Phân bố D_tam trong CSV. Hình thoi biểu thị trung bình lớp; vùng xanh là dải dung sai theo thông số thiết kế cung cấp.</figcaption></figure><p>Trong toàn bộ CSV, tọa độ tâm nằm trong X = {fmt(min(float(r['X_mm']) for r in rows))}–{fmt(max(float(r['X_mm']) for r in rows))} mm và Y = {fmt(min(float(r['Y_mm']) for r in rows))}–{fmt(max(float(r['Y_mm']) for r in rows))} mm. Ngưỡng a* xuất hiện là {threshold_text}. Các khoảng góc phải được đọc theo vòng tròn 0–360°; không nên lấy trung bình số học trực tiếp khi dữ liệu nằm hai phía của điểm 0°.</p></section>

<section><h2>6. Thảo luận và giới hạn</h2><ul><li><b>Chưa có ground truth:</b> CSV không có kích thước đo bằng thiết bị chuẩn ở từng vị trí, nên chưa xác định được sai số thực hay tách riêng ảnh hưởng thị sai và vị trí xa tâm quang học.</li><li><b>Đường kính nhạy với biên:</b> contour răng cưa và điểm lồi có thể ảnh hưởng fit ellipse; đường kính bao nhỏ nhất nhạy với điểm cực trị hơn. Cần giữ mặt nạ gốc để bảo toàn topology rồi đánh giá riêng phép khớp hình học/biên dùng cho đo.</li><li><b>Chấm tối và bóng:</b> lọc gần biên giúp loại một phần ứng viên cạnh/bóng, nhưng bóng nằm sâu trong vùng thịt vẫn có thể thỏa điều kiện. Nên duyệt ảnh chẩn đoán trước khi dùng góc cho điều khiển máy.</li><li><b>Ngưỡng hỗn hợp:</b> Otsu trên a* là thích nghi; ngưỡng HSV, lọc diện tích contour và tiêu chí thành phần tối là tham số cố định trong mã.</li><li><b>Hiệu chuẩn cần xác nhận:</b> hướng dẫn dự án ghi nhận gốc O và độ nghiêng nền còn cần kiểm tra lại trên máy. Vì vậy không diễn giải tọa độ CSV như số đo chuẩn cuối cùng.</li><li><b>Hình chữ nhật:</b> chưa được kiểm chứng bằng ảnh mẫu và chưa có hàng kết quả tương ứng trong CSV. Cần ảnh bổ sung để xác lập cách lấy giao đường chéo và trục cạnh dài.</li></ul></section>

<section><h2>7. Kết luận và hướng hoàn thiện</h2><p>Demo đã thực hiện được chuỗi phân đoạn nền, tìm contour, phân lớp ba hình dạng phôi, ước lượng tâm/góc và xuất tọa độ cùng đường kính ra CSV. Các ảnh trung gian cho phép truy vết lỗi từ mặt nạ đến contour và kết quả chồng hệ trục. Kết quả hiện phù hợp để minh họa quy trình và xác định các điểm cần hiệu chỉnh; chưa đủ cơ sở để khẳng định độ chính xác đo.</p><ol><li>Chụp/đo một chuẩn kích thước độc lập ở nhiều vị trí và độ cao để đánh giá scale, thị sai và sai lệch theo trường ảnh.</li><li>Đối chiếu trực quan toàn bộ ảnh chẩn đoán chấm; ghi nhận trường hợp chấm bị bỏ hoặc bóng bị nhận nhầm.</li><li>Đánh giá phương pháp khớp biên/ellipse riêng, không làm biến dạng contour dùng để xác định lỗ.</li><li>Bổ sung ảnh hình chữ nhật rồi kiểm tra phân lớp và quy ước hệ trục cục bộ.</li></ol></section>

<section class="source"><h2>Nguồn và cách tái tạo</h2><p>Nguồn phương pháp: <code>demo.py</code>, <code>pixel_to_machine.py</code>, <code>AGENTS.md</code>. Nguồn kết quả định lượng: <code>ket_qua/bang_ket_qua.csv</code>. Thông số thiết kế 42 mm và dung sai ±0,15 mm được cung cấp trong yêu cầu dự án.</p><p>Chạy trong thư mục <code>demo_phoi</code> bằng Python của môi trường ảo để tạo lại CSV và ảnh đầu ra; sau đó chạy <code>python tao_bao_cao.py</code> để cập nhật biểu đồ và báo cáo HTML. Mở HTML bằng trình duyệt; dùng lệnh in của trình duyệt để lưu PDF hoặc in ra giấy.</p></section>
</body></html>'''
    OUT_HTML.write_text(doc, encoding="utf-8")
    print(f"Report: {OUT_HTML}")
    print(f"Chart: {OUT_CHART}")
    print(f"Rows: {len(rows)}; images: {image_count}; outside design band: {outside}")
    for cls, s in stats.items():
        print(f"{cls}: n={s['n']}, mean={s['mean']:.4f}, sd={s['sd']:.4f}, range={s['min']:.2f}-{s['max']:.2f}, angles={s['angles']}")


if __name__ == "__main__":
    main()
