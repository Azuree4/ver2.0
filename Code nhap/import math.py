import math
from reportlab.lib.pagesizes import A3, A4
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas


def generate_ground_truth_grid(
    filename="ground_truth_grid_A3.pdf", page_size=A3, landscape=True
):
    """Tạo file PDF lưới tọa độ mm và vạch góc chuẩn tỷ lệ 1:1.

    - page_size: A3 (297x420mm) hoặc A4 (210x297mm)
    - landscape: True để xoay ngang tối ưu cho vùng làm việc 300x300mm
    """
    if landscape:
        width, height = page_size[1], page_size[0]
    else:
        width, height = page_size

    c = canvas.Canvas(filename, pagesize=(width, height))

    # Lề trang (15mm mỗi bên để tránh vùng chết của máy in)
    margin = 15 * mm
    grid_w = int((width - 2 * margin) / (10 * mm)) * 10 * mm
    grid_h = int((height - 2 * margin) / (10 * mm)) * 10 * mm

    origin_x = margin
    origin_y = margin

    # 1. VẼ LƯỚI TỌA ĐỘ MILIMET (Bước 10mm và 50mm)
    num_cols = int(round(grid_w / (10 * mm)))
    num_rows = int(round(grid_h / (10 * mm)))

    for i in range(num_cols + 1):
        x = origin_x + i * 10 * mm
        val_mm = i * 10
        if val_mm % 50 == 0:
            c.setStrokeColorRGB(0.2, 0.2, 0.2)
            c.setLineWidth(0.8)
            # Ghi nhãn tọa độ X (mm)
            c.setFont("Helvetica-Bold", 8)
            c.drawCentredString(x, origin_y - 10, f"{val_mm}")
        else:
            c.setStrokeColorRGB(0.75, 0.75, 0.75)
            c.setLineWidth(0.3)
        c.line(x, origin_y, x, origin_y + grid_h)

    for j in range(num_rows + 1):
        y = origin_y + j * 10 * mm
        val_mm = j * 10
        if val_mm % 50 == 0:
            c.setStrokeColorRGB(0.2, 0.2, 0.2)
            c.setLineWidth(0.8)
            # Ghi nhãn tọa độ Y (mm)
            c.setFont("Helvetica-Bold", 8)
            c.drawRightString(origin_x - 4, y - 3, f"{val_mm}")
        else:
            c.setStrokeColorRGB(0.75, 0.75, 0.75)
            c.setLineWidth(0.3)
        c.line(origin_x, y, origin_x + grid_w, y)

    # Đánh dấu gốc tọa độ (0,0) bằng hình tròn đỏ
    c.setStrokeColorRGB(0.85, 0.1, 0.1)
    c.setFillColorRGB(0.85, 0.1, 0.1)
    c.circle(origin_x, origin_y, 2.5, fill=1)
    c.setFont("Helvetica-Bold", 9)
    c.drawString(origin_x + 4, origin_y + 4, "ORIGIN (0, 0)")

    # 2. VẼ CÁC CỤM VẠCH GÓC CHUẨN (0, 15, 30, 45, 60, 90 độ)
    # Đặt tại 3 vị trí đo: Trung tâm, Trung gian, và Góc rìa
    test_centers_mm = [
        (100, 100),  # Vùng 1: Gần trung tâm
        (200, 150),  # Vùng 2: Trung gian
        (300, 200),  # Vùng 3: Góc rìa (nếu in A3)
    ]

    angles_deg = [0, 15, 30, 45, 60, 90]
    ray_length = 45 * mm  # Độ dài tia góc 45mm

    for cx_mm, cy_mm in test_centers_mm:
        cx = origin_x + cx_mm * mm
        cy = origin_y + cy_mm * mm

        # Chỉ vẽ nếu tâm nằm gọn trong khung lưới của khổ giấy hiện tại
        if (cx + ray_length <= origin_x + grid_w) and (
            cy + ray_length <= origin_y + grid_h
        ):
            # Vẽ tâm chữ thập màu xanh dương
            c.setStrokeColorRGB(0.0, 0.4, 0.85)
            c.setLineWidth(1.2)
            c.circle(cx, cy, 2 * mm, fill=0)  # Vòng tròn 4mm (mô phỏng lỗ)

            # Vẽ các tia góc
            c.setDash(3, 2)  # Nét đứt để dễ căn cạnh phôi gỗ
            c.setLineWidth(0.7)
            for deg in angles_deg:
                rad = math.radians(deg)
                ex = cx + ray_length * math.cos(rad)
                ey = cy + ray_length * math.sin(rad)
                c.line(cx, cy, ex, ey)

                # Ghi số độ ở đầu tia
                c.setFont("Helvetica-Bold", 7)
                c.setFillColorRGB(0.0, 0.35, 0.75)
                c.drawString(ex + 2, ey + 2, f"{deg}°")
            c.setDash()  # Reset nét liền

    # 3. VẼ THƯỚC KIỂM CHỨNG TỶ LỆ IN 100.0 MM Ở GÓC TRÊN
    cal_x = origin_x + grid_w - 110 * mm
    cal_y = origin_y + grid_h + 5 * mm
    c.setStrokeColorRGB(0, 0, 0)
    c.setFillColorRGB(0, 0, 0)
    c.setLineWidth(1.0)
    c.line(cal_x, cal_y, cal_x + 100 * mm, cal_y)
    # Vạch chặn 2 đầu
    c.line(cal_x, cal_y - 2 * mm, cal_x, cal_y + 2 * mm)
    c.line(cal_x + 100 * mm, cal_y - 2 * mm, cal_x + 100 * mm, cal_y + 2 * mm)
    c.setFont("Helvetica-Bold", 8)
    c.drawCentredString(
        cal_x + 50 * mm,
        cal_y + 3,
        "KIEM TRA TY LE IN: DOAN NAY PHAI DUNG BANG 100.0 mm",
    )

    c.save()
    print(f"Đã tạo thành công file: {filename}")


if __name__ == "__main__":
    # Tạo cả 2 bản A3 (khuyên dùng cho bàn 300x300mm) và A4 (dễ in tại nhà)
    generate_ground_truth_grid("ground_truth_grid_A3.pdf", page_size=A3)
    generate_ground_truth_grid("ground_truth_grid_A4.pdf", page_size=A4)