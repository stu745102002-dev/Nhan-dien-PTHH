"""
Tạo file PDF phiếu mẫu ký tự viết tay để in:   python tao_phieu_mau.py
(Cần thư viện reportlab: Thonny -> Tools -> Manage packages -> reportlab. File PDF đã có sẵn trong dự án,
chỉ chạy lại khi muốn đổi bố cục.)
"""
import os as _os, sys as _sys  # thư mục dự án (cha của cong_cu/) để import xu_ly_anh, doi_chieu_mau, cham_diem
DU_AN = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.dirname(_os.path.abspath(__file__)), DU_AN]
import os

from reportlab.lib.colors import Color, black
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

import bo_cuc_phieu as P


def _dang_ky_font():
    import matplotlib
    d = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
    pdfmetrics.registerFont(TTFont("DV", os.path.join(d, "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont("DVB", os.path.join(d, "DejaVuSans-Bold.ttf")))


def _y(y_mm):
    """reportlab đặt gốc ở góc DƯỚI trái; bố cục dùng gốc góc TRÊN trái."""
    return (P.TRANG_CAO - y_mm) * mm


VIEN_O = Color(0.70, 0.70, 0.70)    # viền ô: xám vừa (bị cắt bỏ khi lấy mẫu)
DUONG_KE = Color(0.80, 0.86, 0.95)  # đường chân chữ / đỉnh chữ: xanh rất nhạt


def ve_trang(c, trang):
    # dấu căn 4 góc
    for x, y in P.TAM_DAU:
        c.setFillColor(black)
        c.rect((x - P.CANH_DAU / 2) * mm, _y(y + P.CANH_DAU / 2), P.CANH_DAU * mm, P.CANH_DAU * mm, stroke=0, fill=1)
    # mã trang (nhị phân, bit cao nhất bên trái)
    for k, x in enumerate(P.X_MA):
        bit = (trang >> (len(P.X_MA) - 1 - k)) & 1
        c.setStrokeColor(black)
        c.setLineWidth(0.4)
        c.rect((x - P.CANH_MA / 2) * mm, _y(P.Y_MA + P.CANH_MA / 2), P.CANH_MA * mm, P.CANH_MA * mm, stroke=1, fill=bit)
    # tiêu đề
    c.setFillColor(black)
    c.setFont("DVB", 11)
    c.drawString(20 * mm, _y(24), f"PHIẾU MẪU CHỮ VIẾT TAY – trang {trang}/{P.SO_TRANG}")
    c.setFont("DV", 7.5)
    c.drawString(20 * mm, _y(28.5), "Mỗi ô viết 1 ký tự, bút bi đen/xanh đậm, nét như khi chép bài. Không viết đè lên viền ô.")
    c.drawString(20 * mm, _y(32), "Chữ hoa, số: đứng trên đường xanh dưới, cao tới đường xanh trên. Chữ thường: cao khoảng nửa.")
    c.drawString(20 * mm, _y(35.5), "Chỉ số nhỏ: CHỈ viết chữ số, nhỏ cỡ nửa chữ hoa, đáy hơi thấp hơn đường dưới (không viết kèm chữ H).")
    # các hàng
    for i, h in enumerate(P.hang_cua_trang(trang)):
        ky_tu, kieu, chu_thich = P.HANG[h]
        y0 = P.Y_DAU + i * P.CAO_O
        # cột nhãn: ký tự in mẫu + chú thích
        c.setFillColor(black)
        if kieu == "chi_so":  # chỉ in chữ số nhỏ (không in 'H' để người viết không chép kèm)
            c.setFont("DV", 9)
            c.drawString((P.X_NHAN + 3) * mm, _y(y0 + P.CHAN_CHU + 1.8), ky_tu)
        else:
            c.setFont("DVB", 15)
            c.drawString((P.X_NHAN + 2) * mm, _y(y0 + P.CHAN_CHU), ky_tu)
        c.setFont("DV", 5.5)
        c.drawString((P.X_NHAN + 0.5) * mm, _y(y0 + P.CAO_O - 1.5), chu_thich)
        for cot in range(P.SO_O):
            x0, yy0, x1, yy1 = P.khung_o(i, cot)
            c.setStrokeColor(DUONG_KE)
            c.setLineWidth(0.5)
            c.setDash(1.5, 1.5)
            c.line((x0 + 1) * mm, _y(yy0 + P.DINH_CHU), (x1 - 1) * mm, _y(yy0 + P.DINH_CHU))
            c.setDash()
            c.line((x0 + 1) * mm, _y(yy0 + P.CHAN_CHU), (x1 - 1) * mm, _y(yy0 + P.CHAN_CHU))
            c.setStrokeColor(VIEN_O)
            c.setLineWidth(0.4)
            c.rect(x0 * mm, _y(yy1), P.RONG_O * mm, P.CAO_O * mm, stroke=1, fill=0)


def tao_phieu(ra="phieu_mau_viet_tay.pdf"):
    _dang_ky_font()
    c = canvas.Canvas(ra, pagesize=(P.TRANG_RONG * mm, P.TRANG_CAO * mm))
    c.setTitle("Phiếu mẫu chữ viết tay – nhận diện PTHH")
    for t in range(1, P.SO_TRANG + 1):
        ve_trang(c, t)
        c.showPage()
    c.save()
    print("Đã tạo", ra, f"({P.SO_TRANG} trang)")


# ---------------------------------------------------------------------------
# Phiếu PTHH để CHÉP TAY (dùng để chấm điểm; đáp án đã có sẵn trong du_lieu/anh_chep_tay/dap_an.csv)
# ---------------------------------------------------------------------------
PTHH_CHEP = [
    "2H2 + O2 -> 2H2O", "Fe + 2HCl -> FeCl2 + H2", "CaCO3 -> CaO + CO2", "2NaOH + H2SO4 -> Na2SO4 + 2H2O",
    "4Al + 3O2 -> 2Al2O3", "Ca(OH)2 + 2HCl -> CaCl2 + 2H2O", "2KMnO4 -> K2MnO4 + MnO2 + O2",
    "BaCl2 + Na2SO4 -> BaSO4 + 2NaCl",
    "CuO + H2 -> Cu + H2O", "2Al(OH)3 -> Al2O3 + 3H2O", "Zn + 2HCl -> ZnCl2 + H2", "AgNO3 + NaCl -> AgCl + NaNO3",
    "N2 + 3H2 -> 2NH3", "2KClO3 -> 2KCl + 3O2", "Mg + 2HCl -> MgCl2 + H2", "Fe2O3 + 3CO -> 2Fe + 3CO2",
]
ANH_CHEP = {"tay_01.jpg": PTHH_CHEP[:8], "tay_02.jpg": PTHH_CHEP[8:]}


def _dep(pt):
    """'2H2 + O2 -> 2H2O' -> chuỗi có chỉ số dưới Unicode và mũi tên để in."""
    import re
    s = re.sub(r"(?<=[A-Za-z)])(\d+)", lambda m: m.group(1).translate(str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")), pt)
    return s.replace("->", "→")


def tao_phieu_pthh(ra="phieu_pthh_de_chep.pdf", nhan=_os.path.join(DU_AN, "du_lieu", "anh_chep_tay", "dap_an.csv")):
    _dang_ky_font()
    c = canvas.Canvas(ra, pagesize=(P.TRANG_RONG * mm, P.TRANG_CAO * mm))
    c.setTitle("PTHH để chép tay – chấm điểm nhận diện")
    c.setFont("DVB", 13)
    c.drawString(20 * mm, _y(22), "PTHH ĐỂ CHÉP TAY (dùng để chấm điểm)")
    c.setFont("DV", 9)
    huong_dan = [
        "1. Lấy giấy trắng hoặc vở, chép TAY 8 PTHH nhóm 1 lên MỘT trang, mỗi PTHH một dòng.",
        "2. Chụp thẳng trang đó, đặt tên file: tay_01.jpg. Làm tương tự nhóm 2 -> tay_02.jpg.",
        "3. Chép đúng hệ số và chỉ số như dưới đây (đáp án đã có sẵn trong file du_lieu/anh_chep_tay/dap_an.csv).",
        "4. Viết như bình thường; chữ cách nhau một chút, dấu + và mũi tên cách xa chất hai bên.",
    ]
    for k, d in enumerate(huong_dan):
        c.drawString(20 * mm, _y(32 + 6 * k), d)
    y = 62
    for ten, ds in ANH_CHEP.items():
        c.setFont("DVB", 11)
        c.drawString(20 * mm, _y(y), f"Nhóm {1 if ten.endswith('01.jpg') else 2}  ->  ảnh {ten}")
        y += 9
        c.setFont("DV", 15)
        for k, pt in enumerate(ds, 1):
            c.drawString(26 * mm, _y(y), f"{k}.   {_dep(pt)}")
            y += 10
        y += 8
    c.showPage()
    c.save()
    with open(nhan, "w", encoding="utf-8", newline="") as f:
        f.write("ten_anh,pthh\n")
        for ten, ds in ANH_CHEP.items():
            f.write(ten + "," + "||".join(ds) + "\n")
    print("Đã tạo", ra, "và", nhan)


if __name__ == "__main__":
    tao_phieu()
    tao_phieu_pthh()
