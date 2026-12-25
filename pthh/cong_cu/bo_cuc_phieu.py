"""
Bố cục PHIẾU MẪU KÝ TỰ VIẾT TAY (dùng chung cho tao_phieu_mau.py và cat_mau_viet_tay.py).

Tờ A4 (210 x 297 mm):
  * 4 ô vuông đen ở 4 góc  -> dấu căn: tìm 4 dấu này trên ảnh chụp rồi nắn phối cảnh (giáo trình Ch.8).
  * 4 ô nhỏ ở giữa mép trên -> mã số trang (nhị phân): ô tô đen = bit 1.
  * Mỗi hàng: cột nhãn (ký tự in sẵn) + 10 ô để viết. Trong ô có đường chân chữ (baseline) và
    đường đỉnh chữ hoa in rất nhạt để người viết giữ cỡ chữ đều.
Mọi toạ độ tính bằng mm, gốc ở góc trên bên trái.
"""

import os as _os, sys as _sys  # thư mục dự án (cha của cong_cu/) để import xu_ly_anh, doi_chieu_mau, cham_diem
DU_AN = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.dirname(_os.path.abspath(__file__)), DU_AN]
TRANG_RONG, TRANG_CAO = 210.0, 297.0

# dấu căn ở 4 góc: (tâm x, tâm y), cạnh
CANH_DAU = 8.0
TAM_DAU = [(12.0, 12.0), (198.0, 12.0), (198.0, 285.0), (12.0, 285.0)]  # trên-trái, trên-phải, dưới-phải, dưới-trái

# mã trang: 4 ô vuông, tâm tại các x này, y = 12
CANH_MA = 5.0
X_MA = [88.5, 96.5, 104.5, 112.5]
Y_MA = 12.0

# lưới ô viết
X_NHAN = 20.0          # cột nhãn: 20 -> 34
X_O = 34.0             # ô đầu tiên
RONG_O = 15.6          # 10 ô -> 34 + 156 = 190
SO_O = 10
Y_DAU = 39.0           # hàng đầu tiên
CAO_O = 20.0
HANG_MOI_TRANG = 12    # 39 + 12*20 = 279
DINH_CHU = 5.0         # đường đỉnh chữ hoa, tính từ mép trên của ô
CHAN_CHU = 14.0        # đường chân chữ (baseline), tính từ mép trên của ô

# Danh sách hàng: (ký tự, kiểu, chú thích in trên phiếu)
#   kiểu 'hoa' / 'thuong' / 'so' (chữ số cỡ thường, dùng cho hệ số) / 'chi_so' (số nhỏ, chỉ số dưới) / 'dau'
HANG = (
    [(c, "hoa", "chữ hoa") for c in "ABCFHIKLMNOPSZ"]
    + [(c, "thuong", "chữ thường") for c in "abegilnru"]
    + [(c, "so", "số (hệ số)") for c in "0123456789"]
    + [(c, "chi_so", "chỉ số nhỏ") for c in "0123456789"]
    + [("(", "dau", "ngoặc mở"), (")", "dau", "ngoặc đóng"), ("+", "dau", "dấu cộng")]
)
SO_TRANG = -(-len(HANG) // HANG_MOI_TRANG)

TEN_THU_MUC = {"(": "ngoac_mo", ")": "ngoac_dong", "+": "cong"}


def ten_thu_muc(ky_tu, kieu):
    """Tên thư mục an toàn cho mọi hệ điều hành (Windows không phân biệt 'A' và 'a')."""
    if ky_tu in TEN_THU_MUC:
        return TEN_THU_MUC[ky_tu]
    return f"{kieu}_{ky_tu}"


def hang_cua_trang(trang):
    """Các hàng (chỉ số trong HANG) nằm trên trang `trang` (1, 2, ...)."""
    a = (trang - 1) * HANG_MOI_TRANG
    return list(range(a, min(a + HANG_MOI_TRANG, len(HANG))))


def khung_o(trang_hang, cot):
    """(x0, y0, x1, y1) mm của ô thứ `cot` ở hàng thứ `trang_hang` (0..11) trên trang."""
    x0 = X_O + cot * RONG_O
    y0 = Y_DAU + trang_hang * CAO_O
    return x0, y0, x0 + RONG_O, y0 + CAO_O
