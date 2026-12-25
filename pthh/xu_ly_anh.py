"""
Xử lý ảnh phương trình hoá học: phần của A + B gộp một file
===========================================================
Luồng:  ảnh người dùng tải lên
        -> (A) nắn thẳng tờ giấy chụp nghiêng      [nan_thang_anh, Chương 8 - phép biến hình phối cảnh]
        -> (A) xoay thẳng hàng chữ nghiêng          [sua_goc_nghieng, Chương 7 - Hough]
        -> (B) khử nhiễu -> làm đậm nét -> trắng đen xóa bóng [Lọc không gian, Chương 6]
        -> (B) xóa dòng kẻ vở -> tách dòng (phép chiếu ngang)
        -> (B) xóa dòng kẻ vở bằng Hough đoạn thẳng + phép chiếu (dòng kẻ đứt, nghiêng, cong)
        -> (C) MỚI: phân tích cấu trúc từng dòng bằng thành phần liên thông:
                 tìm MŨI TÊN (nét ngang dài), DẤU '+' (hình chữ thập), ĐIỀU KIỆN (chữ nằm trên/dưới mũi tên)
                 -> cắt từng CHẤT -> OCR riêng từng chất -> sửa lỗi theo từ điển chất
        -> (C') CHỮ VIẾT TAY: RapidOCR đọc cả dòng -> cắt ma trận xác suất CTC theo vị trí từng chất
                 -> giải mã theo TỪ ĐIỂN chất (có tập ký tự hay nhầm khi viết tay: 2~α, Cl~Cℓ…)
                 -> chọn tổ hợp chất theo cả phương trình, ưu tiên bảo toàn nguyên tố & cân bằng được
        -> (D) MỚI: xác thực PTHH (công thức hợp lệ + bảo toàn nguyên tố), kiểm tra cân bằng,
                 tìm hệ số tối giản, xuất chữ thuần / Unicode / HTML / LaTeX (mhchem)
        -> dòng không phải PTHH: đọc lại bằng EasyOCR tiếng Việt, gắn nhãn văn bản / công thức đơn / khác

Hàm cho Web (app.py):
    anh_thang, goc, buoc_a = xu_ly_A(anh_bgr)
    boxes, buoc_b          = phat_hien_vung(anh_thang)        # [[x0,y0,x1,y1], ...]
    kq                     = doc_vung(anh_thang, box)          # dict kết quả một dòng
Hoặc chạy trọn: ket_qua, cac_buoc = xu_ly_toan_bo(anh_bgr)
"""
import base64
import re
from collections import OrderedDict
from functools import lru_cache

PHIEN_BAN = "2026-12-20g"
# Bật/tắt bước phát hiện & khử nhoè (khu_nhoe.py). Mặc định TẮT để tránh vân giả trên ảnh nét.
# Đặt biến môi trường PTHH_KHU_NHOE=1 hoặc bật trên giao diện web khi ảnh bị mờ rõ rệt.
KHU_NHOE = __import__("os").environ.get("PTHH_KHU_NHOE", "0") != "0"
# Thời gian đọc tối đa cho MỘT ảnh (giây); hết giờ thì các dòng còn lại bị bỏ qua (ghi lý do)
GIOI_HAN_GIAY = float(__import__("os").environ.get("PTHH_GIOI_HAN_GIAY", "150"))

import os as _os
import threading as _threading

_LUONG_LOCAL = _threading.local()
_KHOA_RAPID = _threading.Lock()
_KHOA_LATEX = _threading.Lock()
_KHOA_TROCR = _threading.Lock()
_KHOA_GLM = _threading.Lock()
_KHOA_CACHE = _threading.Lock()

# Cách đọc ký tự:
#   'ket_hop'   : tự động kết hợp RapidOCR + Rapid-LaTeX-OCR (chuyên công thức) + VLM/TrOCR (chuyên viết tay)
#   'vlm'       : chuyên chữ viết tay bằng VLM local qua Ollama (mặc định qwen2.5vl:3b, chạy GPU offline)
#   'cong_thuc' : chuyên công thức hoá học bằng Rapid-LaTeX-OCR (ONNX, offline)
#   'viet_tay'  : chuyên chữ viết tay (ưu tiên VLM Ollama nếu đang chạy, dự phòng TrOCR offline)
#   'ocr'       : RapidOCR nhanh (PP-OCRv4, offline)
#   'doi_chieu' : chế độ nội bộ đối chiếu mẫu (dùng cho cham_diem.py / báo cáo XLA)
CAC_CHE_DO = ("ket_hop", "vlm", "cong_thuc", "viet_tay", "ocr", "doi_chieu")
CHE_DO_DOC = _os.environ.get("PTHH_CHE_DO", "ket_hop")


def dat_che_do(che_do):
    global CHE_DO_DOC
    if che_do not in CAC_CHE_DO:
        raise ValueError(f"Chế độ phải là một trong {CAC_CHE_DO}")
    CHE_DO_DOC = che_do


def che_do_hien_tai():
    return getattr(_LUONG_LOCAL, "che_do", None) or CHE_DO_DOC


def dat_che_do_luong(che_do):
    if che_do in CAC_CHE_DO:
        _LUONG_LOCAL.che_do = che_do


def xoa_che_do_luong():
    if hasattr(_LUONG_LOCAL, "che_do"):
        delattr(_LUONG_LOCAL, "che_do")

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# 0. PHẦN CỦA A (giữ nguyên code gốc của A)
# ---------------------------------------------------------------------------
# --- 0.1 Nắn thẳng tờ giấy chụp nghiêng (phép biến hình phối cảnh, Chương 8) ---
def sap_xep_goc(diem):
    diem = np.array(diem, dtype="float32")
    tong = diem.sum(axis=1)
    hieu = np.diff(diem, axis=1)

    tren_trai = diem[np.argmin(tong)]
    duoi_phai = diem[np.argmax(tong)]
    tren_phai = diem[np.argmin(hieu)]
    duoi_trai = diem[np.argmax(hieu)]

    return np.array([
        tren_trai,
        tren_phai,
        duoi_phai,
        duoi_trai
    ], dtype="float32")


def nan_thang_anh(anh):
    xam = cv2.cvtColor(anh, cv2.COLOR_BGR2GRAY)
    mo = cv2.GaussianBlur(xam, (5, 5), 0)
    canh = cv2.Canny(mo, 50, 150)

    contours, _ = cv2.findContours(
        canh,
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_SIMPLE
    )

    contours = sorted(
        contours,
        key=cv2.contourArea,
        reverse=True
    )

    goc = None

    for contour in contours:
        chu_vi = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(
            contour,
            0.02 * chu_vi,
            True
        )

        if len(approx) == 4 and cv2.contourArea(approx) > anh.shape[0] * anh.shape[1] * 0.12:
            goc = approx.reshape(4, 2)
            break

    if goc is None:
        return anh.copy()

    goc_anh = sap_xep_goc(goc)

    tl, tr, br, bl = goc_anh

    rong = int(max(
        np.linalg.norm(tr - tl),
        np.linalg.norm(br - bl)
    ))

    cao = int(max(
        np.linalg.norm(bl - tl),
        np.linalg.norm(br - tr)
    ))

    dich = np.float32([
        [0, 0],
        [rong - 1, 0],
        [rong - 1, cao - 1],
        [0, cao - 1]
    ])

    H = cv2.getPerspectiveTransform(
        goc_anh,
        dich
    )

    nan = cv2.warpPerspective(
        anh,
        H,
        (rong, cao)
    )

    return nan


# --- 0.2 Đo và sửa góc nghiêng của hàng chữ (biến đổi Hough, Chương 7) ---
def sua_goc_nghieng(anh):
    # Chuyển ảnh sang mức xám
    if len(anh.shape) == 3:
        xam = cv2.cvtColor(anh, cv2.COLOR_BGR2GRAY)
    else:
        xam = anh.copy()

    h, w = xam.shape

    # Bước 1: Tách các điểm chữ
    nen = cv2.GaussianBlur(xam, (0, 0), 15)
    chu = (nen.astype(int) - xam.astype(int)) > 25

    # [Sửa của B] Bỏ viền ảnh: sau khi nắn phối cảnh mép ảnh có vệt ngang/dọc thẳng tuyệt đối,
    # nó thắng phiếu Hough ở đúng 90° và làm góc nghiêng luôn ra 0.
    le = max(4, int(0.02 * min(h, w)))
    chu[:le, :] = False
    chu[-le:, :] = False
    chu[:, :le] = False
    chu[:, -le:] = False

    y, x = np.nonzero(chu)

    if len(x) < 100:
        return anh.copy(), 0.0, chu

    # Bước 2: Bỏ phiếu Hough
    cac_goc = np.arange(70, 110.01, 0.25)
    diem_phieu = []

    for t in np.deg2rad(cac_goc):
        rho = np.round(
            x * np.cos(t) + y * np.sin(t)
        ).astype(int)

        phieu = np.bincount(rho - rho.min())

        diem_phieu.append(
            np.sum(phieu.astype(float) ** 2)
        )

    theta = cac_goc[np.argmax(diem_phieu)]

    goc_nghieng = 90 - theta

    # Bước 3: Xoay ngược lại
    M = cv2.getRotationMatrix2D(
        (w / 2, h / 2),
        -goc_nghieng,
        1
    )

    sua = cv2.warpAffine(
        anh,
        M,
        (w, h),
        borderMode=cv2.BORDER_REPLICATE
    )

    return sua, goc_nghieng, chu


# ---------------------------------------------------------------------------
# 1. KHỬ NHIỄU  (Bilateral)
# ---------------------------------------------------------------------------


def khu_nhieu(anh, d=9, sigma_mau=60, sigma_khong_gian=9):
    """Bilateral: làm mịn nhiễu nhưng giữ biên nét chữ (Gaussian sẽ làm nhòe chữ).

    Tham số lấy theo Chương trình 3.6 của giáo trình.
    Nhận ảnh xám hoặc ảnh màu BGR.
    """
    return cv2.bilateralFilter(anh, d, sigma_mau, sigma_khong_gian)


# ---------------------------------------------------------------------------
# 2. LÀM ĐẬM NÉT  (Unsharp masking / Laplacian)
# ---------------------------------------------------------------------------


def lam_sac_unsharp(xam, sigma=1.5, k=1.0):
    """Unsharp masking: g = f + k * (f - f_mờ).   k = 1 chuẩn, k > 1 là high-boost."""
    f = xam.astype(np.float64)
    mo = cv2.GaussianBlur(f, (0, 0), sigma)
    g = f + k * (f - mo)
    return np.clip(g, 0, 255).astype(np.uint8)  # clip RỒI mới ép kiểu


def lam_sac_laplacian(xam, c=1.0):
    """Laplacian: g = f - c * ∇²f  (kernel 4 lân cận tâm âm nên phải TRỪ).

    Dùng CV_64F để giữ giá trị âm (mục 3.6 của giáo trình).
    """
    f = xam.astype(np.float64)
    lap = cv2.Laplacian(f, cv2.CV_64F, ksize=1)
    return np.clip(f - c * lap, 0, 255).astype(np.uint8)


def lam_sac(xam, cach="unsharp", **kw):
    return lam_sac_laplacian(xam, **kw) if cach == "laplacian" else lam_sac_unsharp(xam, **kw)


# ---------------------------------------------------------------------------
# 3. TRẮNG ĐEN + XÓA BÓNG MỜ  (Black-hat + Otsu, Chương 6)
# ---------------------------------------------------------------------------


def _le(n):
    return int(n) | 1  # ép về số lẻ


def tach_chu_xoa_bong(xam, kich_thuoc=None, dien_tich_nho_nhat=None):
    """Ảnh xám -> ảnh trắng đen (chữ ĐEN trên nền TRẮNG, đúng dạng OCR cần).

    Các bước:
      1) Đóng (closing) bằng phần tử cấu trúc elip lớn hơn bề dày nét chữ:
         chữ bị lấp hết, chỉ còn 'nền' sáng thay đổi chậm (bóng mờ nằm trong đây).
      2) Black-hat = nền - ảnh: chữ nổi lên, bóng bị triệt tiêu.
      3) Otsu toàn cục trên ảnh black-hat (một ngưỡng là đủ).
      4) Bỏ các chấm nhiễu nhỏ (thành phần liên thông có diện tích bé).
    Trả về: (nhi_phan, nen, black_hat) để hiện từng bước.
    """
    h, w = xam.shape[:2]
    if kich_thuoc is None:
        # Quy tắc mục 6.4.3: lớn hơn bề dày nét chữ nhưng đủ nhỏ để bám theo nền.
        kich_thuoc = int(np.clip(0.04 * min(h, w), 15, 61))
    K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_le(kich_thuoc),) * 2)
    nen = cv2.morphologyEx(xam, cv2.MORPH_CLOSE, K)
    black_hat, nguong_luoi = xoa_luoi(cv2.subtract(nen, xam))
    t_otsu, chu_trang = cv2.threshold(black_hat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if nguong_luoi > t_otsu:  # có dòng kẻ / ô li: ngưỡng phải cao hơn độ đậm của đường kẻ (cả chấm li mờ)
        _, chu_trang = cv2.threshold(black_hat, nguong_luoi, 255, cv2.THRESH_BINARY)

    # xóa chấm nhiễu: giữ thành phần liên thông đủ lớn
    if dien_tich_nho_nhat is None:
        dien_tich_nho_nhat = max(8, int(2e-5 * h * w))
    n, nhan, thongke, _ = cv2.connectedComponentsWithStats(chu_trang, connectivity=8)
    giu = np.zeros_like(chu_trang)
    for i in range(1, n):
        if thongke[i, cv2.CC_STAT_AREA] >= dien_tich_nho_nhat:
            giu[nhan == i] = 255
    nhi_phan = cv2.bitwise_not(giu)  # chữ đen, nền trắng
    return nhi_phan, nen, black_hat



def _mo_theo_goc(anh, k_rong, k_cao, goc):
    """Phép mở (opening) bằng đoạn thẳng nghiêng `goc` độ: xoay ảnh, mở bằng hình chữ nhật, xoay lại."""
    h, w = anh.shape
    if abs(goc) < 1e-6:
        return cv2.morphologyEx(anh, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k_rong, k_cao)))
    M = cv2.getRotationMatrix2D((w / 2, h / 2), goc, 1.0)
    xoay = cv2.warpAffine(anh, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
    mo = cv2.morphologyEx(xoay, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k_rong, k_cao)))
    return cv2.warpAffine(mo, cv2.invertAffineTransform(M), (w, h), flags=cv2.INTER_NEAREST, borderValue=0)


def _duong_dai(phan_hoi, nguong, ngang, dai_toi_thieu):
    """Giữ các đường (thành phần liên thông của phan_hoi > nguong) dài >= dai_toi_thieu theo phương ngang / dọc."""
    nb = (phan_hoi > nguong).astype(np.uint8)
    n, nhan, tk, _ = cv2.connectedComponentsWithStats(nb, connectivity=8)
    giu = np.zeros(n, bool)
    for i in range(1, n):
        dai, day = (tk[i, cv2.CC_STAT_WIDTH], tk[i, cv2.CC_STAT_HEIGHT]) if ngang else (tk[i, cv2.CC_STAT_HEIGHT], tk[i, cv2.CC_STAT_WIDTH])
        giu[i] = dai >= dai_toi_thieu and day <= 0.25 * dai
    return giu[nhan], tk, giu


def xoa_luoi(black_hat, cac_goc=(-6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6)):
    """Xoá dòng kẻ vở và ô li trên ảnh black-hat (nét tối của ảnh gốc = sáng ở đây), TRƯỚC khi lấy ngưỡng.

    * Kẻ ngang: đoạn thẳng gần ngang (lệch tới ±6°, ghép lại được cả dòng kẻ cong) dài >= 45% bề rộng ảnh. Mũi tên, gạch chân ngắn hơn nên giữ.
    * Giấy ô li (có cả kẻ dọc): xoá lưới VÀ nâng ngưỡng. Giấy chỉ kẻ ngang: chỉ xoá đường kẻ (cả dòng kẻ cong).
    * Kẻ dọc (giấy ô li): chỉ xoá khi đã thấy >= 3 dòng kẻ ngang đều nhau; đường dọc phải dài hơn 1.6 lần
      khoảng cách hai dòng kẻ (nét chữ không bao giờ dài cỡ đó) -> ảnh một dòng PTHH không bị xoá nhầm nét chữ.
    Trả về (ảnh black-hat đã xoá đường kẻ, ngưỡng tối thiểu nên dùng). Ngưỡng = 1.6 x độ đậm điển hình của đường
    kẻ: Otsu chỉ chia 2 lớp nên với 3 lớp (nền, đường kẻ, chữ) nó chọn ngưỡng quá thấp, giữ cả lưới và chấm li.
    Nét chữ cắt qua đường kẻ: chỉ xoá chỗ không đậm hơn hẳn đường kẻ, nên nét chữ đậm vẫn còn.
    """
    h, w = black_hat.shape
    if min(h, w) < 60:
        return black_hat, 0.0
    t_otsu, _ = cv2.threshold(black_hat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    nguong = max(2.0, 0.5 * t_otsu)
    # 1) kẻ ngang
    L = max(30, int(0.12 * w))
    ngang = np.max([_mo_theo_goc(black_hat, L, 1, g) for g in cac_goc], axis=0)
    mn, tk, giu = _duong_dai(ngang, nguong, True, 0.45 * w)
    if not mn.any():
        return black_hat, 0.0
    mat_na, co_doc = mn, False
    # 2) kẻ dọc: khoảng cách giữa các dòng kẻ ngang
    tam = sorted(tk[i, cv2.CC_STAT_TOP] + tk[i, cv2.CC_STAT_HEIGHT] / 2 for i in np.where(giu)[0])
    gop = []
    for y in tam:  # gộp các mẩu cùng một dòng kẻ
        if gop and y - gop[-1] < 6:
            continue
        gop.append(y)
    if len(gop) >= 3:
        buoc = float(np.median(np.diff(gop)))
        if buoc >= 8:
            Lv = max(20, int(1.6 * buoc))
            doc = np.max([_mo_theo_goc(black_hat, 1, Lv, g) for g in cac_goc], axis=0)
            md, _, _ = _duong_dai(doc, nguong, False, max(Lv, 0.3 * h))
            mat_na = mat_na | md
            co_doc = md.any()
    mat_na = cv2.dilate(mat_na.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    muc = float(np.percentile(black_hat[mat_na], 60))  # độ đậm điển hình của đường kẻ
    sach = black_hat.copy()
    sach[mat_na & (black_hat < 2.2 * muc)] = 0
    # giấy chỉ kẻ ngang (kể cả dòng kẻ cong): chỉ xoá đường kẻ, KHÔNG nâng ngưỡng (làm mất nét chữ mảnh)
    return sach, (1.6 * muc if co_doc else 0.0)


def xoa_duong_ke(nhi_phan, ti_le=0.2):
    """Xóa dòng kẻ vở trên ảnh trắng đen (chữ đen nền trắng), kể cả dòng kẻ đứt quãng, hơi nghiêng/cong.

    1) Mở (opening) bằng kernel ngang ngắn: chỉ giữ các nét nằm ngang (dòng kẻ, thân mũi tên, gạch chân).
    2) Dòng kẻ = các nét ngang đó nối thành đường dài:
       a) HoughLinesP gom nét ngang thẳng hàng thành đoạn dài (Chương 7) -> bắt dòng hơi nghiêng/cong;
       b) phép chiếu ngang: hàng nào tổng độ dài nét ngang > ti_le * bề rộng -> dòng kẻ đứt quãng.
    3) Chỉ xóa các nét ngang nằm trên những đường đó: thân mũi tên ngắn, đứng riêng nên được giữ.
    ti_le: 0.2 cho cả trang; ~0.5 khi chỉ có một vùng cắt hẹp (mũi tên có thể chiếm 1/4 vùng).
    """
    h, w = nhi_phan.shape[:2]
    inv = cv2.bitwise_not(nhi_phan)
    L = max(15, int(0.02 * w)) if ti_le < 0.4 else max(15, int(0.15 * w))
    ngang = cv2.morphologyEx(inv, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (L, 1)))
    if not ngang.any():
        return nhi_phan
    mat_na = np.zeros_like(inv)
    lines = cv2.HoughLinesP(ngang, 1, np.pi / 360, threshold=max(30, int(0.3 * ti_le * w)),
                            minLineLength=int(0.75 * ti_le * w), maxLineGap=int(0.06 * w))
    if lines is not None:
        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            if abs(int(y2) - int(y1)) <= 0.06 * abs(int(x2) - int(x1)) + 2:
                cv2.line(mat_na, (int(x1), int(y1)), (int(x2), int(y2)), 255, 7)
    phu = cv2.dilate(ngang, np.ones((5, 1), np.uint8))
    hang = (phu > 0).sum(axis=1) > ti_le * w
    hang = cv2.dilate(hang.astype(np.uint8)[:, None], np.ones((5, 1), np.uint8))[:, 0] > 0
    mat_na[hang, :] = 255
    bo = cv2.bitwise_and(ngang, mat_na)
    return cv2.bitwise_not(cv2.subtract(inv, bo))


# ---------------------------------------------------------------------------
# 4. TIỀN XỬ LÝ GỘP: ảnh BGR -> ảnh trắng đen
# ---------------------------------------------------------------------------


def _mot_dong_chu(nhi_phan):
    """Ảnh chỉ có một dòng chữ: chiều cao ảnh < 2.6 lần chiều cao chữ."""
    tp, _ = _thanh_phan(nhi_phan)
    tp = [c for c in tp if c["h"] >= 4]
    if len(tp) < 3:
        return False
    hc = _chieu_cao_chu(tp)
    return hc >= 6 and nhi_phan.shape[0] < 2.6 * hc


def tien_xu_ly(anh_bgr, cach_sac="unsharp", ti_le_ke=None):
    """Trả về (nhi_phan, cac_buoc). cac_buoc là dict tên -> ảnh để hiện lên Web."""
    cac_buoc = {}
    xam = cv2.cvtColor(anh_bgr, cv2.COLOR_BGR2GRAY) if anh_bgr.ndim == 3 else anh_bgr.copy()
    cac_buoc["1. Ảnh xám"] = xam
    s = khu_nhieu(xam)
    cac_buoc["2. Khử nhiễu (Bilateral)"] = s
    s = lam_sac(s, cach_sac)
    cac_buoc["3. Làm đậm nét"] = s
    nhi_phan, nen, bh = tach_chu_xoa_bong(s)
    cac_buoc["4. Nền ước lượng (đóng)"] = nen
    cac_buoc["5. Black-hat (nền - ảnh)"] = bh
    cac_buoc["6. Trắng đen, đã xóa bóng"] = nhi_phan
    if ti_le_ke is None:  # cả trang: dòng kẻ dài; vùng cắt hẹp: mũi tên có thể chiếm 1/4 bề rộng
        ti_le_ke = 0.2 if nhi_phan.shape[1] >= 800 else 0.5
    truoc = nhi_phan
    if not _mot_dong_chu(nhi_phan):  # ảnh chỉ MỘT dòng chữ (ảnh render, ảnh cắt sát): không có dòng kẻ vở để xoá;
        nhi_phan = xoa_duong_ke(nhi_phan, ti_le_ke)  # xoá nhầm thì mất thanh ngang của '+', thân mũi tên, chữ H
    cac_buoc["7. Đã xóa dòng kẻ vở"] = nhi_phan
    # ảnh xám sạch cho bộ đọc chữ: black-hat đảo lại (không bóng), xóa luôn dòng kẻ; giữ độ mịn nét chữ
    chu = bh[nhi_phan < 128]
    k = float(np.percentile(chu, 60)) if chu.size else 50.0
    xam_sach = (255 - np.clip(bh.astype(np.float32) / max(k, 1.0) * 200, 0, 255)).astype(np.uint8)
    xam_sach[(truoc < 128) & (nhi_phan >= 128)] = 255
    cac_buoc["8. Ảnh xám sạch (cho OCR)"] = xam_sach
    return nhi_phan, cac_buoc


# ---------------------------------------------------------------------------
# 5. OCR (EasyOCR)
# ---------------------------------------------------------------------------
KY_TU_CHO_PHEP = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+-=()<>~."
KY_TU_CONG_THUC = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789()"

# EasyOCR chỉ được nạp khi THẬT SỰ cần (chế độ 'doi_chieu' không nạp mạng nơ-ron nào)
_READER = None
_READER_VI = None


def _reader_en():
    """Bộ đọc tiếng Anh cho ký hiệu hoá học (CPU, offline sau lần tải mô hình đầu tiên)."""
    global _READER
    if _READER is None:
        import easyocr
        _READER = easyocr.Reader(["en"], gpu=False, verbose=False)
    return _READER


def _reader_vi():
    """Bộ đọc tiếng Việt: chỉ tạo khi cần (dòng chữ thường, điều kiện phản ứng)."""
    global _READER_VI
    if _READER_VI is None:
        try:
            import easyocr
            _READER_VI = easyocr.Reader(["vi"], gpu=False, verbose=False)
        except Exception as e:  # không tải được mô hình tiếng Việt -> dùng bộ tiếng Anh
            print("Không tạo được EasyOCR tiếng Việt:", e)
            _READER_VI = _reader_en()
    return _READER_VI


def _chuan_bi_cho_ocr(nhi_phan, chieu_cao_chu=48):
    """Cắt sát chữ, chuẩn hóa chiều cao, làm dày nét, thêm viền trắng."""
    inv = cv2.bitwise_not(nhi_phan)
    ys, xs = np.where(inv > 0)
    if len(ys) == 0:
        return nhi_phan
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    cat = nhi_phan[y0 : y1 + 1, x0 : x1 + 1]
    ti_le = chieu_cao_chu / max(1, cat.shape[0])
    ti_le = float(np.clip(ti_le, 0.5, 4.0))
    cat = cv2.resize(cat, None, fx=ti_le, fy=ti_le, interpolation=cv2.INTER_CUBIC)
    _, cat = cv2.threshold(cat, 127, 255, cv2.THRESH_BINARY)
    cat = cv2.erode(cat, np.ones((2, 2), np.uint8), iterations=1)
    return cv2.copyMakeBorder(cat, 30, 30, 30, 30, cv2.BORDER_CONSTANT, value=255)


def doc_chu(nhi_phan, ngon_ngu="eng"):
    """Đọc cả dòng (có phát hiện vùng chữ), sắp xếp trái -> phải. Trả về (văn bản, độ tin cậy %)."""
    anh = _chuan_bi_cho_ocr(nhi_phan)
    reader = _reader_vi() if ngon_ngu == "vie" else _reader_en()
    kw = {} if ngon_ngu == "vie" else {"allowlist": KY_TU_CHO_PHEP}
    kq = reader.readtext(anh, detail=1, **kw)
    if not kq:
        return "", 0.0
    kq.sort(key=lambda item: item[0][0][0])
    van_ban = " ".join(item[1] for item in kq)
    tin_cay = sum(item[2] for item in kq) / len(kq) * 100
    return van_ban, tin_cay


def doc_mot_chat(nhi_phan, allowlist=KY_TU_CONG_THUC, reader=None):
    """Đọc MỘT cụm (một chất / một điều kiện) — bỏ bước phát hiện vùng của EasyOCR, coi cả ảnh là 1 dòng."""
    anh = _chuan_bi_cho_ocr(nhi_phan)
    if (anh < 128).sum() == 0:
        return "", 0.0
    reader = reader or _reader_en()
    kw = {"allowlist": allowlist} if allowlist else {}
    kq = reader.recognize(anh, detail=1, **kw)
    if not kq:
        return "", 0.0
    return "".join(t for _, t, _ in kq).strip(), float(np.mean([c for _, _, c in kq])) * 100


# ---------------------------------------------------------------------------
# 6. SỬA LỖI ĐỌC NHẦM CƠ BẢN
# ---------------------------------------------------------------------------
NGUYEN_TO = set(
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn "
    "Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce "
    "Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn "
    "Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl "
    "Mc Lv Ts Og".split()
)

# Các chất thường gặp trong chương trình phổ thông (dùng làm "từ điển" để chọn phương án đúng)
CHAT_PHO_BIEN = set(
    """H2 O2 N2 Cl2 F2 Br2 I2 O3 H2O H2O2 CO CO2 SO2 SO3 NO NO2 N2O N2O5 NH3 CH4 C2H4 C2H2 C2H6
C3H8 C4H10 C6H6 C2H5OH CH3OH CH3COOH HCOOH C6H12O6 C12H22O11 HCl HBr HI HF H2S H2SO4 HNO3 H3PO4
H2CO3 NaOH KOH Ca(OH)2 Mg(OH)2 Ba(OH)2 Al(OH)3 Fe(OH)2 Fe(OH)3 Cu(OH)2 Zn(OH)2 NaCl KCl CaCl2 MgCl2 AlCl3
FeCl2 FeCl3 CuCl2 ZnCl2 BaCl2 AgCl Na2SO4 K2SO4 CaSO4 BaSO4 MgSO4 FeSO4 CuSO4 ZnSO4 Al2(SO4)3
Fe2(SO4)3 NaNO3 KNO3 AgNO3 Cu(NO3)2 Fe(NO3)3 Ca(NO3)2 Na2CO3 NaHCO3 CaCO3 K2CO3 BaCO3 MgCO3
Na2O K2O CaO MgO BaO ZnO CuO FeO Fe2O3 Fe3O4 Al2O3 SiO2 P2O5 MnO2 Cr2O3 KMnO4 K2MnO4 K2Cr2O7
KClO3 KClO4 NH4Cl NH4NO3 (NH4)2SO4 Na3PO4 Ca3(PO4)2 CaC2 Al4C3 Na Mg Al Fe Cu Zn Ca K Ag Ba
C S P Si H2SO3 NaHSO4 Na2S FeS CuS ZnS PbS NaBr KBr KI NaI NaF Ca(HCO3)2 NaAlO2 CH3COONa
C2H5Cl CH3Cl CH3CHO HCHO Na2SiO3 NaClO KClO Cl2O7 Mn N2O3
KHSO4 KHCO3 NaHSO3 KHSO3 BaSO3 CaSO3 Na2SO3 K2SO3 KAlO2 (NH2)2CO (NH4)2CO3 NH4HCO3 NH4NO2 KNO2 NaNO2
Ca(H2PO4)2 CaHPO4 CaSiO3 Ba(HCO3)2 Mg(HCO3)2 Fe(NO3)2 Ba(NO3)2 Mg(NO3)2 Zn(NO3)2 Al(NO3)3 Pb(NO3)2
Cr(OH)3 CrCl3 K2CrO4 Na2Cr2O7 MnCl2 MnSO4 Ag2O Cu2O PbO HgO Hg Pb Sn Cr Ni Ag Au Li LiOH NaHS K2S Al2S3
BaS N2O4 HNO2 PH3 Na2HPO4 NaH2PO4 K3PO4 KH2PO4 K2HPO4 (NH4)3PO4 H2SiO3 SiF4 FeS2 FeCO3 Cu(NO3)2 Na2ZnO2
K2ZnO2 PbCl2 AgBr AgI Ag2S Na2O2 NaClO3 HClO CaF2 NaH CH3COOC2H5 C2H5ONa C6H5OH Br2 HBrO3 KBrO3 NaBr
Ca(ClO)2 CaOCl2 MgS Mg3N2 Li2O NaAlO2 Na[Al(OH)4] BaSO4 Ba(OH)2 Ca(OH)2 Zn(OH)2 Al(OH)3 Fe(OH)3
NaH2PO3 Na2HPO3 Na2S2O3 Ca(NO2)2 P2O3 Cu CuO K3PO4 Na3PO4 Ca3(PO4)2 Fe2(SO4)3 FeCl2 KAlO2 P4 S8""".split()
)

# Các cặp ký tự hay bị OCR nhầm với nhau (ký tự đọc được -> các ứng viên có thể đúng)
NHAM_LAN = {
    "0": "O", "O": "0", "o": "O", "Q": "Ol", "D": "O",
    "1": "lI", "l": "1I", "I": "1l", "i": "1l",
    "5": "S", "S": "5", "s": "S543", "3": "S2",
    "2": "Z", "Z": "2", "z": "2",          # chỉ số dưới 2 viết nhỏ hay bị đọc thành z
    "8": "BS", "B": "8",              # S chụp ảnh nét đậm hay khớp mẫu số 8
    "c": "C", "C": "c", "r": "e", "t": "2", "9": "4g", "7": "2",  # g viết tay hay giống số 9
    "a": "42", "q": "4", "g": "9", "h": "H", "n": "HN", "k": "K",
    # kiểu viết tay: số 2 như 'α'/'d', Cl như 'Cℓ' (đọc ra Ce/CQ), ₃ như 's'/'J', ₄ như 'y'/'u'
    "d": "2", "x": "2", "e": "l2", "J": "3",  # số 2 viết như "α" hay khớp mẫu chữ e
    "y": "4", "u": "4", "U": "O", "p": "P", "f": "F", "b": "6",
    "4": "A",                         # chữ A viết tay (nét nhọn, thanh ngang thấp) hay khớp mẫu số 4
}

_MUI_TEN_THUAN_NGHICH = re.compile(r"(?:<=>|<->|⇌|⇄)")
_MUI_TEN = re.compile(r"(?:-{1,3}\s*>|={1,2}\s*>|—+\s*>|–+\s*>|→|⟶|➔|->|\*>|~+>|~)")
_SUB = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
_SUP_TO_ASCII = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻", "0123456789+-")
_TRANG_THAI = re.compile(r"(?:\((?:aq|s|l|g|r|k|dd)\)|[↓↑])+$", re.IGNORECASE)


def _bo_trang_thai(cthuc):
    """Bỏ ký hiệu trạng thái vật chất / kết tủa / bay hơi ở cuối công thức: (aq), (g), (s), (l), (r), (k), (dd), ↓, ↑."""
    return _TRANG_THAI.sub("", cthuc.strip())


def _chuan_dien_tich_unicode(cthuc):
    """Chuyển điện tích Unicode (vd Fe²⁺, SO₄²⁻) sang dạng ASCII có '^' (Fe^2+, SO4^2-)."""
    return re.sub(
        r"([⁰¹²³⁴⁵⁶⁷⁸⁹]*[⁺⁻])",
        lambda m: "^" + m.group(1).translate(_SUP_TO_ASCII),
        cthuc,
    )


def _tach_dien_tich(cthuc):
    """Tách (công_thức_không_điện_tích, điện_tích_int) hỗ trợ Fe2+, Fe^2+, SO4^2-, MnO4-, H+, OH-, e-."""
    s = _chuan_dien_tich_unicode(_bo_trang_thai(cthuc))
    if not s:
        return "", 0
    if re.fullmatch(r"e\^?-", s):
        return "e", -1
    m = re.search(r"\^([1-9]?)([+-])$", s)
    if m:
        mag = int(m.group(1)) if m.group(1) else 1
        return s[: m.start()], mag if m.group(2) == "+" else -mag
    m = re.fullmatch(r"([A-Z][a-z]?)([1-9])([+-])", s)
    if m:
        mag = int(m.group(2))
        return m.group(1), mag if m.group(3) == "+" else -mag
    if s.endswith(("+", "-")) and len(s) >= 2:
        dau = 1 if s[-1] == "+" else -1
        return s[:-1], dau
    return s, 0


def _tach_mot_phan_nguyen_to(phan):
    """Phân tích một công thức đơn (không dấu ngậm nước, không điện tích), cho phép liên kết hữu cơ (-, =, ≡)."""
    if not phan:
        return None
    s = re.sub(r"(?<=[A-Za-z0-9)])[-=≡](?=[A-Za-z(])", "", phan)
    tok = re.findall(r"[A-Z][a-z]?|\d+|\(|\)|.", s)
    sau = 0
    truoc = None
    co_nguyen_to = False
    for t in tok:
        if re.fullmatch(r"[A-Z][a-z]?", t):
            if t not in NGUYEN_TO:
                return None
            co_nguyen_to = True
        elif t.isdigit():
            if truoc is None or truoc == "(" or t.startswith("0"):
                return None
        elif t == "(":
            sau += 1
        elif t == ")":
            sau -= 1
            if sau < 0 or truoc == "(":
                return None
        else:
            return None
        truoc = t
    return tok if sau == 0 and co_nguyen_to else None


def _tach_nguyen_to(cthuc):
    """Phân tích công thức -> list token (hoặc None nếu không hợp lệ).
    Hỗ trợ: trạng thái (aq/s/l/g), ↓/↑, điện tích (Fe2+, SO4^2-, e-), muối ngậm nước (·/.), liên kết hữu cơ (-, =, ≡)."""
    than, _q = _tach_dien_tich(cthuc)
    if not than:
        return None
    if than == "e" and _q == -1:
        return ["e"]
    cac_phan = re.split(r"[·•.]", than)
    if len(cac_phan) > 1:
        ra = []
        for idx, p in enumerate(cac_phan):
            p = p.strip()
            if not p:
                return None
            m = re.fullmatch(r"([1-9]\d*)?(.+)", p)
            if not m:
                return None
            if idx == 0 and m.group(1):
                return None
            tok = _tach_mot_phan_nguyen_to(m.group(2))
            if tok is None:
                return None
            ra.extend(tok)
        return ra
    return _tach_mot_phan_nguyen_to(than)


def _hop_le(cthuc):
    return bool(cthuc) and _tach_nguyen_to(cthuc) is not None


def _ung_vien(cthuc, toi_da=3):
    """Sinh các công thức bằng cách hoán đổi tối đa `toi_da` ký tự dễ nhầm."""
    kq = {cthuc: 0}
    hien_tai = {cthuc}
    for so_lan in range(1, toi_da + 1):
        moi = set()
        for s in hien_tai:
            for i, ch in enumerate(s):
                for thay in NHAM_LAN.get(ch, ""):
                    v = s[:i] + thay + s[i + 1 :]
                    if v not in kq:
                        kq[v] = so_lan
                        moi.add(v)
        hien_tai = moi
        if len(kq) > 20000:  # chặn bùng nổ tổ hợp với chuỗi dài
            break
    return kq


_KC_NHAM = None


def _khoang_cach_nham():
    """Số lần hoán đổi ít nhất (theo NHAM_LAN, tối đa 3) để biến ký tự a thành ký tự b."""
    global _KC_NHAM
    if _KC_NHAM is None:
        kc = {}
        for a in set(NHAM_LAN) | {c for v in NHAM_LAN.values() for c in v}:
            d, hien = {a: 0}, [a]
            for buoc in (1, 2, 3):
                moi = []
                for x in hien:
                    for y in NHAM_LAN.get(x, ""):
                        if y not in d:
                            d[y] = buoc
                            moi.append(y)
                hien = moi
            kc[a] = d
        _KC_NHAM = kc
    return _KC_NHAM


_TU_DIEN_THEO_DAI = None


@lru_cache(maxsize=50000)
def _bien_the_trong_tu_dien(than):
    """Giống _ung_vien(than) rồi lọc chất trong từ điển, nhưng tính THẲNG trên từ điển (nhanh gấp hàng trăm lần):
    -> list (số hoán đổi, chuỗi) với chuỗi = [hệ số 0–2 chữ số sinh từ ký tự nhầm] + chất trong từ điển, tổng hoán đổi <= 3."""
    global _TU_DIEN_THEO_DAI
    if _TU_DIEN_THEO_DAI is None:
        _TU_DIEN_THEO_DAI = {}
        for c in CHAT_PHO_BIEN:
            _TU_DIEN_THEO_DAI.setdefault(len(c), []).append(c)
    kc = _khoang_cach_nham()
    n = len(than)
    ra = []
    for p in (0, 1, 2):  # p ký tự đầu thành hệ số
        if p >= n:
            break
        dau = []  # các cách đổi p ký tự đầu thành chữ số
        if p:
            lua = [[(d, (0 if ch == d else kc.get(ch, {}).get(d))) for d in "0123456789"] for ch in than[:p]]
            lua = [[(d, x) for d, x in l if x is not None] for l in lua]
            import itertools as _it
            for tohop in _it.product(*lua):
                so = "".join(d for d, _ in tohop)
                if so[0] != "0":
                    dau.append((so, sum(x for _, x in tohop)))
        else:
            dau = [("", 0)]
        for e in _TU_DIEN_THEO_DAI.get(n - p, []):
            tong = 0
            for a, b in zip(than[p:], e):
                if a != b:
                    x = kc.get(a, {}).get(b)
                    if x is None:
                        tong = 99
                        break
                    tong += x
                    if tong > 3:
                        break
            if tong > 3:
                continue
            for so, x in dau:
                if tong + x <= 3:
                    ra.append((tong + x, so + e))
    return ra


@lru_cache(maxsize=20000)
def sua_chat(token):
    """Sửa một chất (có thể kèm hệ số đứng trước, ví dụ '2H20' -> '2H2O')."""
    token = _bo_trang_thai(token.strip("<>-~=.,:;'\"_ "))
    chuan_nhanh = {"Fr": "Fe", "FcSO4": "FeSO4", "FCSO4": "FeSO4", "WS04": "H2SO4", "WS09": "H2SO4", "Ht": "H2"}
    if token in chuan_nhanh:
        return chuan_nhanh[token]

    # hệ số: số 1-9 (tối đa 2 chữ số), hoặc 'l'/'I' đọc nhầm của '1' đứng trước chữ in hoa/ngoặc
    m = re.fullmatch(r"([1-9]\d?|[lI](?=[A-Z(]))?(.*)", token)
    he_so, cthuc = (m.group(1) or "").replace("l", "1").replace("I", "1"), m.group(2)
    if not cthuc:
        return token
    ung = _ung_vien(cthuc)

    def tach(c):  # OCR có thể đọc hệ số thành chữ (Z -> 2, l -> 1): '2H2' -> ('2', 'H2')
        if not he_so:
            mh = re.fullmatch(r"([1-9])([A-Z(].*)", c)
            if mh:
                return mh.group(1), mh.group(2)
        return he_so, c

    ung = [(n, *tach(c)) for c, n in ung.items()]
    # 1) ưu tiên ứng viên nằm trong từ điển, ít hoán đổi nhất
    trong_td = [(n, hs, c) for n, hs, c in ung if c in CHAT_PHO_BIEN]
    if trong_td:
        _, hs, c = min(trong_td)
        return hs + c
    # 2) không có trong từ điển: giữ nguyên nếu công thức đã hợp lệ
    if _hop_le(cthuc):
        return he_so + cthuc
    # 2b) '502' = 5O2: hệ số 1 chữ số, chữ O bị đọc thành số 0 (không để thành hệ số 50)
    if len(he_so) == 2 and he_so[1] in "0":
        alt = sua_chat(he_so[1] + cthuc)
        if alt and not alt[0].isdigit() and _hop_le(alt):
            return he_so[0] + alt
    # 3) thêm 1 thao tác bất kỳ (thay 1 ký tự bằng chữ số/O, thêm hoặc bớt 1 ký tự) -> chất trong từ điển,
    #    chỉ nhận khi DUY NHẤT (vd chỉ số ₂ vỡ nét bị đọc 'Hjo' -> H2O)
    if len(cthuc) <= 12:
        gan = {}
        for n, hs, c in ung:
            if n <= 2:
                for moi in _sua_mot_buoc(c, rong=True):
                    gan.setdefault((hs, moi), n + 1)
        if gan:
            it = min(gan.values())
            tot = [k for k, v in gan.items() if v == it]
            if len(tot) == 1:
                return tot[0][0] + tot[0][1]
    # 4) lấy ứng viên hợp lệ ít hoán đổi nhất
    hop_le = [(n, hs, c) for n, hs, c in ung if _hop_le(c)]
    if hop_le:
        _, hs, c = min(hop_le)
        return hs + c
    return he_so + cthuc


def cac_phuong_an(token, toi_da=4):
    """Mọi chất trong từ điển hoà điểm tốt nhất (cùng số lần hoán đổi) — để chọn theo cả phương trình."""
    tot = sua_chat(token)
    m = re.fullmatch(r"([1-9]\d?)?(.*)", tot)
    he_so, c0 = m.group(1) or "", m.group(2)
    if c0 not in CHAT_PHO_BIEN:
        return [tot]
    t = token.strip("<>-~=.,:;'\"_ ")
    m2 = re.fullmatch(r"([1-9]\d?|[lI](?=[A-Z(]))?(.*)", t)
    goc = m2.group(2)
    ung = _ung_vien(goc)
    n0 = min((n for c, n in ung.items() if c == c0 or re.fullmatch(r"[1-9]" + re.escape(c0), c)), default=None)
    if n0 is None:
        return [tot]
    ra = [tot]
    for c, n in ung.items():
        if n != n0:
            continue
        mh = re.fullmatch(r"([1-9])([A-Z(].*)", c) if not he_so else None
        hs, cc = (mh.group(1), mh.group(2)) if mh else (he_so, c)
        if cc in CHAT_PHO_BIEN and hs + cc not in ra:
            ra.append(hs + cc)
    return ra[:toi_da]


def _tach_cum_ve(ve_str):
    """Tách các chất trong một vế theo dấu '+' toán tử, giữ nguyên điện tích ion (Fe2+, SO4^2-, e-)."""
    s = ve_str.strip()
    if not s:
        return []
    # Ưu tiên tách theo ' + ' khi có khoảng trắng quanh dấu '+'
    if re.search(r"\s\+\s", s):
        return [p.strip() for p in re.split(r"\s+\+\s+", s) if p.strip()]
    # Khi không có khoảng trắng: tránh cắt đứt điện tích 'Fe2++Cl2' hoặc 'SO4^2-+Ba^2+'
    parts = re.split(r"(?<![\^+-])\+(?=[A-Z0-9(e])", s)
    return [p.strip() for p in parts if p.strip()]


def sua_loi_ocr(van_ban):
    """Chuẩn hoá chuỗi OCR thành phương trình: sửa mũi tên, khoảng trắng, nhầm 0/O, 1/l, giữ '⇌' và ion."""
    s = re.sub(r"^\s*(?:\(?[a-zA-Z0-9]{1,2}\)|[a-zA-Z0-9]{1,2}[.)])\s*", "", van_ban.strip())
    s = re.sub(r"\s*\(\s*\d{1,2}\s*\)\s*$", "", s)
    s = s.replace("|", "1")
    s = s.translate(str.maketrans("−–—", "---"))
    s = _chuan_dien_tich_unicode(s)
    s = _MUI_TEN_THUAN_NGHICH.sub(" ⇌ ", s)
    s = _MUI_TEN.sub(" → ", s)
    # Tách theo mũi tên trước để giữ '=' trong liên kết hữu cơ (CH2=CH2)
    if "→" in s or "⇌" in s:
        phan = re.split(r"(→|⇌)", s)
    else:
        phan = re.split(r"(=)", s)
    ra = []
    for p in phan:
        p = p.strip()
        if not p:
            continue
        if p in ("→", "⇌", "="):
            ra.append(p)
        else:
            cum = _tach_cum_ve(p)
            ra_ve = []
            for c in cum:
                c_sach = re.sub(r"\s+", "", c)
                if not c_sach:
                    continue
                if re.search(r"[\^·•.\-≡]|^[A-Z][a-z]?\d[+-]$|e-$", c_sach) and _hop_le(_tach_he_so(c_sach)[1]):
                    ra_ve.append(c_sach)
                elif "=" in c_sach and _hop_le(_tach_he_so(c_sach)[1]):
                    ra_ve.append(c_sach)
                else:
                    ra_ve.append(sua_chat(c_sach))
            ra.append(" + ".join(ra_ve))
    return " ".join(ra).strip()


# ---------------------------------------------------------------------------
# 7. HIỂN THỊ PHƯƠNG TRÌNH, XÁC THỰC PTHH & CÂN BẰNG
# ---------------------------------------------------------------------------


def _chi_so_dep(cthuc, kieu):
    """H2O -> H₂O (kieu='unicode') hoặc H<sub>2</sub>O (kieu='html')."""
    def thay(m):
        so = m.group(2)
        return m.group(1) + (so.translate(_SUB) if kieu == "unicode" else f"<sub>{so}</sub>")
    return re.sub(r"([A-Za-z)])(\d+)", thay, cthuc)


def dinh_dang(phuong_trinh, kieu="unicode"):
    """Chỉ số dưới cho từng chất; hệ số đứng đầu giữ nguyên. Giữ mũi tên thuận nghịch '⇌'."""
    phan = re.split(r"(\s\+\s|\s→\s|\s⇌\s|\s=\s)", phuong_trinh)
    ra = []
    for p in phan:
        m = re.fullmatch(r"([1-9]\d?)?(.*)", p)
        ra.append(p if p.strip() in ("+", "→", "⇌", "=") else (m.group(1) or "") + _chi_so_dep(m.group(2), kieu))
    return "".join(ra)


def latex(phuong_trinh, dieu_kien=""):
    """Xuất LaTeX dạng mhchem: \\ce{2H2 + O2 ->[t^\\circ] 2H2O}  (cần \\usepackage[version=4]{mhchem})."""
    dk = dieu_kien.replace("°", "^\\circ").replace(" ", "~") if dieu_kien else ""
    if "⇌" in phuong_trinh:
        mui_ten = f"<=>[{dk}]" if dk else "<=>"
        return "\\ce{" + re.sub(r"\s*⇌\s*", f" {mui_ten} ", phuong_trinh) + "}"
    mui_ten = f"->[{dk}]" if dk else "->"
    so = 1 if phuong_trinh.count("→") <= 1 else 0  # chuỗi phản ứng: đổi mọi mũi tên
    return "\\ce{" + re.sub(r"\s*(→|=)\s*", lambda _: f" {mui_ten} ", phuong_trinh, count=so) + "}"


def _dem_mot_phan(tok):
    ngan_xep = [{}]
    i = 0
    while i < len(tok):
        t = tok[i]
        if t == "(":
            ngan_xep.append({})
        elif t == ")":
            nhom = ngan_xep.pop()
            n = 1
            if i + 1 < len(tok) and tok[i + 1].isdigit():
                n = int(tok[i + 1])
                i += 1
            for k, v in nhom.items():
                ngan_xep[-1][k] = ngan_xep[-1].get(k, 0) + v * n
        else:
            n = 1
            if i + 1 < len(tok) and tok[i + 1].isdigit():
                n = int(tok[i + 1])
                i += 1
            ngan_xep[-1][t] = ngan_xep[-1].get(t, 0) + n
        i += 1
    return ngan_xep[0]


def _dem_nguyen_tu(cthuc):
    """Đếm số nguyên tử từng nguyên tố. Hỗ trợ muối ngậm nước (·/.), điện tích (trả thêm không chứa _Q)."""
    than, _q = _tach_dien_tich(cthuc)
    if not than:
        return None
    if than == "e" and _q == -1:
        return {}
    cac_phan = re.split(r"[·•.]", than)
    tong = {}
    for idx, p in enumerate(cac_phan):
        p = p.strip()
        if not p:
            return None
        m = re.fullmatch(r"([1-9]\d*)?(.+)", p)
        if not m or (idx == 0 and m.group(1)):
            return None
        he_so = int(m.group(1)) if m.group(1) else 1
        tok = _tach_mot_phan_nguyen_to(m.group(2))
        if tok is None:
            return None
        for k, v in _dem_mot_phan(tok).items():
            tong[k] = tong.get(k, 0) + v * he_so
    return tong


def _tach_he_so(chat):
    m = re.fullmatch(r"([1-9]\d?)?(.*)", chat.strip())
    return (int(m.group(1)) if m.group(1) else 1), m.group(2)


def _hai_ve(phuong_trinh):
    """'A + B → C' (hoặc '⇌', '=') -> ([(1,'A'),(1,'B')], [(1,'C')]) hoặc None.
    Ưu tiên tách theo '→' / '⇌' trước để không tách nhầm liên kết đôi '=' trong CH2=CH2."""
    if re.search(r"→|⇌", phuong_trinh):
        vt = re.split(r"→|⇌", phuong_trinh)
    else:
        vt = phuong_trinh.split("=")
    if len(vt) != 2:
        return None
    ve = []
    for v in vt:
        ds = [_tach_he_so(c) for c in _tach_cum_ve(v) if c.strip()]
        if not ds:
            return None
        ve.append(ds)
    return ve


def _dem_ve(ve, gom_dien_tich=False):
    tong = {}
    q_tong = 0
    for he_so, cthuc in ve:
        d = _dem_nguyen_tu(cthuc)
        if d is None:
            return None
        for k, v in d.items():
            tong[k] = tong.get(k, 0) + v * he_so
        q_tong += _tach_dien_tich(cthuc)[1] * he_so
    if gom_dien_tich and q_tong != 0:
        tong["_Q"] = q_tong
    return tong


def kiem_tra_can_bang(phuong_trinh):
    """True/False nếu hai vế cân bằng số nguyên tử (và điện tích nếu có ion); None nếu không phân tích được."""
    hv = _hai_ve(phuong_trinh)
    if hv is None:
        return None
    co_ion = any(_tach_dien_tich(c)[1] != 0 for ve in hv for _, c in ve)
    a, b = _dem_ve(hv[0], gom_dien_tich=co_ion), _dem_ve(hv[1], gom_dien_tich=co_ion)
    if a is None or b is None:
        return None
    return a == b


def la_pthh(phuong_trinh):
    """Xác thực một chuỗi có phải PTHH thật không. Trả về (True/False, lý do)."""
    if not phuong_trinh or not re.search(r"→|⇌|=", phuong_trinh):
        return False, "Không có mũi tên phản ứng"
    hv = _hai_ve(phuong_trinh)
    if hv is None:
        return False, "Cần đúng một mũi tên và có chất ở cả hai vế"
    for ve in hv:
        for _, cthuc in ve:
            if not _hop_le(cthuc):
                return False, f'"{cthuc or "?"}" không phải công thức hoá học hợp lệ'
    nt_trai, nt_phai = set(_dem_ve(hv[0])), set(_dem_ve(hv[1]))
    chung = nt_trai & nt_phai
    if not chung or len(nt_trai - nt_phai) > 1 or len(nt_phai - nt_trai) > 1 or len(chung) < min(2, len(nt_trai | nt_phai)):
        return False, "Nguyên tố hai vế không khớp (không bảo toàn nguyên tố)"
    for ve in hv:
        if len({c for _, c in ve}) < len(ve):
            return False, "Một vế có cùng một chất lặp lại"
    ct_trai, ct_phai = {c for _, c in hv[0]}, {c for _, c in hv[1]}
    if ct_phai <= ct_trai or ct_trai <= ct_phai:
        return False, "Không có chất mới tạo thành (hai vế cùng các chất)"
    return True, ""


def la_chuoi(phuong_trinh):
    """Chuỗi phản ứng 'S → SO2 → SO3 → H2SO4'."""
    doan = [d.strip() for d in re.split(r"→|⇌", phuong_trinh)]
    if len(doan) < 3 or not all(doan):
        return False, "Không phải chuỗi (cần ít nhất 2 mũi tên, có chất ở mọi đoạn)"
    nt = []
    for d in doan:
        ds = [_tach_he_so(c)[1] for c in _tach_cum_ve(d) if c.strip()]
        if not ds or not all(_hop_le(c) for c in ds):
            return False, f'Đoạn "{d}" có chất không hợp lệ'
        nt.append(set().union(*[set(_dem_nguyen_tu(c)) for c in ds]))
    for a, b in zip(nt, nt[1:]):
        if not a & b:
            return False, "Hai chất liền nhau trong chuỗi không có nguyên tố chung"
    return True, ""


def can_bang(phuong_trinh):
    """Tìm bộ hệ số nguyên dương tối giản (khử Gauss trên số hữu tỉ), hỗ trợ cân bằng điện tích cho PT ion."""
    from fractions import Fraction
    from math import gcd

    hv = _hai_ve(phuong_trinh)
    if hv is None:
        return None
    mui_ten = "⇌" if "⇌" in phuong_trinh else "→"
    chat = [c for _, c in hv[0]] + [c for _, c in hv[1]]
    so_trai = len(hv[0])
    dem = [_dem_nguyen_tu(c) for c in chat]
    if any(d is None for d in dem):
        return None
    q_list = [_tach_dien_tich(c)[1] for c in chat]
    nt = sorted(set().union(*dem))
    n = len(chat)
    A = [[Fraction(dem[j].get(e, 0) * (1 if j < so_trai else -1)) for j in range(n)] for e in nt]
    if any(q != 0 for q in q_list):
        A.append([Fraction(q_list[j] * (1 if j < so_trai else -1)) for j in range(n)])
    tru, r = [], 0
    for c in range(n):
        p = next((i for i in range(r, len(A)) if A[i][c] != 0), None)
        if p is None:
            continue
        A[r], A[p] = A[p], A[r]
        A[r] = [v / A[r][c] for v in A[r]]
        for i in range(len(A)):
            if i != r and A[i][c] != 0:
                A[i] = [a - A[i][c] * b for a, b in zip(A[i], A[r])]
        tru.append(c)
        r += 1
    tu_do = [c for c in range(n) if c not in tru]
    if len(tu_do) != 1:
        return None
    f = tu_do[0]
    x = [Fraction(0)] * n
    x[f] = Fraction(1)
    for i, c in enumerate(tru):
        x[c] = -A[i][f]
    mau = 1
    for v in x:
        mau = mau * v.denominator // gcd(mau, v.denominator)
    xi = [int(v * mau) for v in x]
    g = 0
    for v in xi:
        g = gcd(g, abs(v))
    xi = [v // g for v in xi]
    if xi[0] < 0:
        xi = [-v for v in xi]
    if any(v <= 0 for v in xi):
        return None
    viet = [(str(k) if k > 1 else "") + c for k, c in zip(xi, chat)]
    return " + ".join(viet[:so_trai]) + f" {mui_ten} " + " + ".join(viet[so_trai:])


def _sua_mot_buoc(cthuc, rong=False):
    """Các chất trong từ điển cách `cthuc` đúng 1 thao tác: thêm 1 chữ số, bỏ 1 ký tự, hoặc đổi 1 ký tự dễ nhầm.
    rong=True: cho phép thay 1 ký tự BẤT KỲ bằng chữ số 2-9 hoặc chữ O."""
    ra = set()
    if rong:
        for i in range(len(cthuc)):
            for t in "23456789O":
                ra.add(cthuc[:i] + t + cthuc[i + 1 :])
    for i in range(len(cthuc) + 1):
        for d in "23456789":
            ra.add(cthuc[:i] + d + cthuc[i:])
    for i in range(len(cthuc)):
        ra.add(cthuc[:i] + cthuc[i + 1 :])
        for t in NHAM_LAN.get(cthuc[i], ""):
            ra.add(cthuc[:i] + t + cthuc[i + 1 :])
    return sorted(c for c in ra if c in CHAT_PHO_BIEN and c != cthuc)


def sua_theo_can_bang(phuong_trinh, khong_ro):
    """Chỉ với các chất đáng ngờ (OCR không chắc chắn HOẶC không có trong từ điển): thử sửa 1 bước
    sao cho PTHH cân bằng được. Chỉ nhận khi có DUY NHẤT một phương án; kết quả luôn được ghi chú lại.

    Ví dụ 'NaOH + H2SO → Na2SO4 + H2O' (mất chỉ số ₄) không cân bằng được; đổi H2SO -> H2SO4 thì được.
    Trả về (phương trình mới, [(cũ, mới)]) hoặc None nếu không tìm được phương án duy nhất.
    """
    hv = _hai_ve(phuong_trinh)
    if hv is None:
        return None
    phuong_an = []
    for v in (0, 1):
        for j, (hs, c) in enumerate(hv[v]):
            nghi_ngo = c in khong_ro or (str(hs) + c) in khong_ro or c not in CHAT_PHO_BIEN
            if not nghi_ngo:
                continue
            for moi in _sua_mot_buoc(c):
                ve = [list(hv[0]), list(hv[1])]
                ve[v][j] = (hs, moi)
                pt = " → ".join(" + ".join((str(h) if h > 1 else "") + x for h, x in d) for d in ve)
                if la_pthh(pt)[0] and can_bang(pt):
                    phuong_an.append((pt, [(c, moi)]))
    return phuong_an[0] if len(phuong_an) == 1 else None


# ---------------------------------------------------------------------------
# 8. PHÂN TÍCH CẤU TRÚC MỘT DÒNG: mũi tên, dấu '+', điều kiện phản ứng
# ---------------------------------------------------------------------------


def _thanh_phan(nhi_phan):
    """Các thành phần liên thông (nét chữ) của ảnh chữ đen nền trắng."""
    inv = (nhi_phan < 128).astype(np.uint8)
    n, nhan, tk, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
    tp = []
    for i in range(1, n):
        x, y, w, h, a = tk[i]
        if a >= 3:
            tp.append({"i": i, "x": int(x), "y": int(y), "w": int(w), "h": int(h), "a": int(a)})
    return tp, nhan


def _chieu_cao_chu(tp):
    hs = [c["h"] for c in tp if c["a"] >= 15 and c["w"] < 3 * c["h"] + 5]
    return float(np.percentile(hs, 75)) if hs else 0.0


def _loc_nhieu(tp, hc, tren, day):
    """Bỏ chấm vụn và mẩu dòng kẻ còn sót (nét dẹt nằm ở chân chữ hoặc dưới chân chữ)."""
    ra = []
    for c in tp:
        manh_dai = c["w"] >= 0.4 * hc and c["w"] >= 4 * c["h"]  # thân mũi tên vẽ mảnh: diện tích nhỏ nhưng dài
        if (c["a"] < max(6, 0.03 * hc * hc) and not manh_dai) or c["h"] <= 1:
            continue
        cy = c["y"] + c["h"] / 2
        det = c["h"] <= max(3, 0.2 * hc) and c["w"] >= 3 * c["h"]
        if det and (cy >= day - 0.2 * hc or c["w"] < 0.5 * hc):
            continue  # mẩu dòng kẻ / gạch chân còn sót
        if c["h"] < 0.28 * hc and c["w"] < 0.5 * hc and cy > day:
            continue  # chấm vụn dưới chân chữ
        ra.append(c)
    return ra


def _la_dau_cong(c, nhan, hc):
    """Dấu '+' (cả kiểu viết tay giống chữ t): có một nét ngang và một nét dọc cắt nhau ở khoảng giữa,
    4 góc gần như trống. (Chữ 't' không có trong ký hiệu nguyên tố nên nhận nhầm cũng không sao.)"""
    w, h = c["w"], c["h"]
    if not (0.3 * hc <= h <= 1.25 * hc and 0.3 * hc <= w <= 1.2 * hc and 0.45 <= w / max(h, 1) <= 2.0):
        return False
    m = nhan[c["y"] : c["y"] + h, c["x"] : c["x"] + w] == c["i"]
    if m.sum() / (w * h) > 0.5:
        return False
    # xét một DẢI vài hàng / cột liền nhau (nét '+' viết tay thường hơi nghiêng, không nằm trọn trên 1 hàng);
    # nét phải LIỀN MẠCH (chữ S: dải giữa cắt qua 3 nét rời -> không tính)
    def lien(v):
        tot = dai = 0
        for x in v:
            dai = dai + 1 if x else 0
            tot = max(tot, dai)
        return tot

    kh, kw = max(1, h // 7), max(1, w // 7)
    ngang = max((lien(m[r:r + kh, :].any(axis=0)) for r in range(int(h * 0.2), max(int(h * 0.2) + 1, int(np.ceil(h * 0.8)) - kh + 1))),
                default=0) >= 0.6 * w
    doc = max((lien(m[:, k:k + kw].any(axis=1)) for k in range(int(w * 0.2), max(int(w * 0.2) + 1, int(np.ceil(w * 0.8)) - kw + 1))),
              default=0) >= 0.6 * h
    gw, gh = max(1, int(w * 0.25)), max(1, int(h * 0.25))
    goc = [m[:gh, :gw].sum(), m[:gh, -gw:].sum(), m[-gh:, :gw].sum(), m[-gh:, -gw:].sum()]
    return ngang and doc and max(goc) <= 0.08 * m.sum() and sum(goc) <= 0.2 * m.sum()


def _co_khoang_trong(c, tp, hc, k=0.2):
    """Dấu '+' đứng riêng: hai bên có khoảng trống (H, F viết tay dính sát chữ bên cạnh)."""
    trai = phai = 1e9
    for d in tp:
        if d is c or d["y"] > c["y"] + c["h"] or d["y"] + d["h"] < c["y"]:
            continue
        if d["x"] + d["w"] <= c["x"] + 1:
            trai = min(trai, c["x"] - (d["x"] + d["w"]))
        elif d["x"] >= c["x"] + c["w"] - 1:
            phai = min(phai, d["x"] - (c["x"] + c["w"]))
        else:
            return False  # chồng lên nét khác
    return trai >= k * hc and phai >= k * hc


_GIONG_DAU_CONG = set("+tTrf")


def _cum_theo_khoang(tp, hc, khe=0.3):
    """Gom các nét thành cụm theo khoảng trống ngang (khoảng trống >= khe*hc thì tách cụm)."""
    cum = []
    for c in sorted(tp, key=lambda c: c["x"]):
        if cum and c["x"] <= cum[-1]["x1"] + khe * hc:
            cum[-1]["ds"].append(c)
            cum[-1]["x1"] = max(cum[-1]["x1"], c["x"] + c["w"])
        else:
            cum.append({"ds": [c], "x0": c["x"], "x1": c["x"] + c["w"]})
    return cum


def _tim_dau_cong_bang_ocr(nhi_phan, nhan, tp, hc, tren, day):
    """Dấu '+' viết tay không rõ hình chữ thập (giống 1, t, r…): cụm nhỏ đứng riêng giữa dòng -> OCR để quyết định."""
    ra = []
    for k in _cum_theo_khoang(tp, hc):
        ds = k["ds"]
        y0 = min(c["y"] for c in ds)
        y1 = max(c["y"] + c["h"] for c in ds)
        if len(ds) > 2 or k["x1"] - k["x0"] > 1.0 * hc or y1 - y0 > 1.05 * hc or y1 - y0 < 0.3 * hc:
            continue
        if not (tren + 0.05 * hc <= (y0 + y1) / 2 <= day - 0.1 * hc):
            continue
        if CHE_DO_DOC == "doi_chieu" or not _co_easyocr():  # không cần EasyOCR: đối chiếu cụm nhỏ với mẫu chữ/số/dấu '+'
            import doi_chieu_mau as _D
            kq_ = _D.doi_chieu(_cat_nhom(nhi_phan, nhan, ds, le=0) < 128, tap=_D.CHU_HOA + _D.CHU_THUONG + _D.CHU_SO + "+", top=1)
            chu = kq_[0][0] if kq_ else ""
        else:
            chu, _ = doc_mot_chat(_cat_nhom(nhi_phan, nhan, ds), allowlist=KY_TU_CONG_THUC + "+")
        if len(chu) == 1 and chu in _GIONG_DAU_CONG:
            ra.extend(ds)
    return ra


def _giong_mui_ten(c, nhan, hc):
    """Mũi tên ngắn, đầu to (chữ in cỡ nhỏ: '→' chỉ rộng ~1.7 lần cao): một hàng gần như kín cả chiều ngang (thân),
    phần bên trái chỉ có thân mảnh, phần bên phải có đầu cao (> nửa chiều cao)."""
    w, h = c["w"], c["h"]
    if not (w >= 0.7 * hc and h <= 0.85 * hc and w >= 1.3 * h):  # font Computer Modern: đầu mũi tên cao
        return False
    m = nhan[c["y"]:c["y"] + h, c["x"]:c["x"] + w] == c["i"]
    hang = int(np.argmax(m.sum(axis=1)))
    if m[hang].sum() < 0.8 * w:
        return False
    trai = m[:, : max(1, int(0.45 * w))]
    day_than = max(1, int(round(0.2 * h)))
    ngoai = trai.sum() - trai[max(0, hang - day_than): hang + day_than + 1].sum()
    phai = m[:, int(0.7 * w):]
    cao_dau = np.nonzero(phai.any(axis=1))[0]
    return ngoai <= 0.1 * max(1, trai.sum()) and len(cao_dau) and (cao_dau[-1] - cao_dau[0] + 1) >= 0.5 * h


def phan_tich_dong(nhi_phan, can_mui_ten=True):
    """Phân tích cấu trúc một dòng bằng thành phần liên thông.

    Trả về dict: mui_ten (comp hoặc None), loai_mui_ten, dieu_kien [comps], cac_chat_trai / cac_chat_phai
    ([[comps], ...] — mỗi nhóm là một chất), cong_dau / cong_cuoi (dòng bắt đầu / kết thúc bằng '+',
    dùng để ghép PTHH viết tràn sang dòng dưới), nhan, hc, tren, day.
    Không có mũi tên: trả None nếu can_mui_ten=True, ngược lại mọi chất nằm trong cac_chat_trai.
    """
    tp, nhan = _thanh_phan(nhi_phan)
    if not tp:
        return None
    hc = _chieu_cao_chu(tp)
    if hc < 6:
        return None
    tren, day = _duong_chu(tp, hc)
    tp_goc = tp  # trước khi lọc nhiễu (gạch mảnh của dấu '=' có thể bị lọc)
    tp = _loc_nhieu(tp, hc, tren, day)
    W0 = nhi_phan.shape[1]
    # mép tờ giấy / đoạn kẻ ở sát hai cạnh vùng cắt: chạm cạnh trái/phải và cao hơn hẳn chữ (nét dọc) hoặc dẹt và dài
    tp = [c for c in tp if not ((c["x"] <= 1 or c["x"] + c["w"] >= W0 - 1)
                                and (c["h"] >= 1.6 * hc or (c["w"] >= 1.2 * hc and c["h"] <= 0.3 * hc)))]
    if not tp:
        return None
    W = nhi_phan.shape[1]
    # 1) mũi tên = nét ngang dẹt nằm khoảng giữa dòng; đầu mũi tên có thể dính liền hoặc viết rời ('-)', '- >')
    def dau_mui_ten(c0):
        tam = c0["y"] + c0["h"] / 2
        return [c for c in tp if c is not c0 and c0["x"] + c0["w"] - 0.3 * hc <= c["x"] <= c0["x"] + c0["w"] + 0.45 * hc
                and c["w"] <= 0.9 * hc and c["h"] <= 0.9 * hc and c["w"] <= 1.2 * c["h"] + 2
                and abs(c["y"] + c["h"] / 2 - tam) <= 0.35 * hc]

    def hai_ben(c0):
        trai = sum(d["a"] for d in tp if d["x"] + d["w"] <= c0["x"] and d["h"] >= 0.5 * hc)
        phai = sum(d["a"] for d in tp if d["x"] >= c0["x"] + c0["w"] and d["h"] >= 0.5 * hc)
        return trai > 0 and phai > 0

    det = [c for c in tp_goc if c["w"] >= 0.4 * hc and c["w"] / max(c["h"], 1) >= 2.0]

    def dau_bang(c0):  # hai gạch ngắn chồng nhau = dấu '=' của toán, không phải mũi tên
        for d in det:
            if d["i"] == c0["i"]:
                continue
            chong = min(d["x"] + d["w"], c0["x"] + c0["w"]) - max(d["x"], c0["x"])
            giong = (min(d["w"], c0["w"]) >= 0.6 * max(d["w"], c0["w"])        # hai gạch dài gần bằng nhau
                     and abs(d["x"] - c0["x"]) <= 0.3 * max(d["w"], c0["w"])     # thẳng hàng ở đầu
                     and max(d["h"], c0["h"]) <= 0.3 * hc)                       # đều mảnh (đầu mũi tên thì không)
            if giong and chong > 0.5 * min(d["w"], c0["w"]) and abs((d["y"] + d["h"] / 2) - (c0["y"] + c0["h"] / 2)) < 0.7 * hc:
                return max(d["w"], c0["w"]) < 1.3 * hc
        return False

    ung = []
    for c in tp:
        if dau_bang(c):
            continue
        if c["w"] >= 0.45 * hc and (c["w"] / max(c["h"], 1) >= 2.0 or _giong_mui_ten(c, nhan, hc)) and c["w"] < 0.6 * W \
                and tren - 0.35 * hc <= c["y"] + c["h"] / 2 <= day - 0.05 * hc and hai_ben(c):
            dau = [] if _giong_mui_ten(c, nhan, hc) else dau_mui_ten(c)  # đã có đầu liền thân: không gộp thêm
            # thân dài thì chắc là mũi tên; thân ngắn ('->' viết vội) phải có đầu mũi tên đi kèm
            if c["w"] >= 0.9 * hc or (dau and c["w"] >= 0.45 * hc) or (c["w"] >= 0.6 * hc and c["h"] > 0.25 * hc):
                ung.append((c["w"] + (hc if dau or c["h"] > 0.25 * hc else 0), c, dau))
    mt = None
    if ung:
        _, c0, dau = max(ung, key=lambda t: t[0])
        mt = dict(c0)
        mt["ids"] = [c0["i"]]
        loai = "→"
        for _, c, _ in ung:  # hai nét ngang chồng nhau (⇌ hoặc '=' kéo dài) -> gộp
            if c["i"] != c0["i"] and min(c["x"] + c["w"], mt["x"] + mt["w"]) - max(c["x"], mt["x"]) > 0.5 * min(c["w"], mt["w"]):
                loai = "⇌" if max(c["h"], mt["h"]) > 0.25 * hc else "→"
                mt["ids"].append(c["i"])
                x1 = max(c["x"] + c["w"], mt["x"] + mt["w"])
                y1 = max(c["y"] + c["h"], mt["y"] + mt["h"])
                mt["x"], mt["y"] = min(c["x"], mt["x"]), min(c["y"], mt["y"])
                mt["w"], mt["h"] = x1 - mt["x"], y1 - mt["y"]
                break
        for c in dau:
            mt["ids"].append(c["i"])
            mt["w"] = max(c["x"] + c["w"], mt["x"] + mt["w"]) - mt["x"]
        mt["loai"] = loai
    if mt is None and can_mui_ten:
        return None
    # CHUỖI PHẢN ỨNG (S → SO2 → SO3 → H2SO4): các mũi tên khác cùng hàng, không chồng lên mũi tên đã chọn
    cac_mt = [mt] if mt is not None else []
    if mt is not None:
        diem0 = max(t[0] for t in ung)
        cy0 = mt["y"] + mt["h"] / 2
        for d_, c, dau_c in sorted(ung, key=lambda t: -t[0]):
            if any(c["i"] in m["ids"] for m in cac_mt):
                continue
            if d_ < 0.5 * diem0 or abs(c["y"] + c["h"] / 2 - cy0) > 0.35 * hc:
                continue
            if any(min(c["x"] + c["w"], m["x"] + m["w"]) - max(c["x"], m["x"]) > 0 for m in cac_mt):
                continue
            if not (c["w"] >= 0.9 * hc or dau_c or _giong_mui_ten(c, nhan, hc)):
                continue
            m2 = dict(c)
            m2["ids"] = [c["i"]] + [d["i"] for d in dau_c]
            for d in dau_c:
                m2["w"] = max(d["x"] + d["w"], m2["x"] + m2["w"]) - m2["x"]
            m2["loai"] = "→"
            cac_mt.append(m2)
        cac_mt.sort(key=lambda m: m["x"])
    id_mt = {i for m in cac_mt for i in m["ids"]}
    con_lai = [c for c in tp if c["i"] not in id_mt]
    dieu_kien = []
    for m in cac_mt:
        bx0, bx1 = m["x"], m["x"] + m["w"]
        # điều kiện phản ứng: nằm HẲN phía trên hoặc phía dưới mũi tên (hệ số đứng sát đầu mũi tên thì không phải)
        my0, my1 = m["y"], m["y"] + m["h"]
        dk = [c for c in con_lai if bx0 - 2 <= c["x"] + c["w"] / 2 <= bx1 + 2
              and (c["y"] + c["h"] <= my0 + 0.35 * (my1 - my0) or c["y"] >= my0 + 0.65 * (my1 - my0))]
        con_lai = [c for c in con_lai if c not in dk]
        dieu_kien += dk
    if mt is not None:
        ax0, ax1 = mt["x"], mt["x"] + mt["w"]
    con_lai = [c for c in con_lai if not (c["y"] + c["h"] < tren + 0.1 * hc or c["y"] > day + 0.15 * hc)]
    cong = [c for c in con_lai if _la_dau_cong(c, nhan, hc) and c["h"] <= 1.25 * hc  # '+' viết tay có thể cao hơn chữ hoa
            and tren + 0.1 * hc <= c["y"] + c["h"] / 2 <= day - 0.15 * hc and _co_khoang_trong(c, con_lai, hc, 0.3)]
    con_lai = [c for c in con_lai if c not in cong]
    # dấu '+' viết nhỏ (sau khi lọc chỉ còn một cụm tròn): cụm gọn nằm giữa dòng, cách xa chữ cả hai bên
    for c in list(con_lai):
        cy = c["y"] + c["h"] / 2
        if not (0.3 * hc <= c["w"] <= 0.6 * hc and 0.3 * hc <= c["h"] <= 0.6 * hc and 0.6 <= c["w"] / c["h"] <= 1.6
                and tren + 0.15 * hc <= cy <= day - 0.1 * hc):
            continue  # phải gần vuông, không quá nhỏ (chấm vụn) và không hẹp (nét chữ i, l)
        if (nhan[c["y"]:c["y"] + c["h"], c["x"]:c["x"] + c["w"]] == c["i"]).mean() < 0.5:
            continue  # cụm đặc (dấu + nhỏ bị nhoè), không phải chữ rỗng như o, c, 5
        trai = [c["x"] - (d["x"] + d["w"]) for d in con_lai if d is not c and d["x"] + d["w"] <= c["x"] and d["h"] >= 0.5 * hc]
        phai = [d["x"] - (c["x"] + c["w"]) for d in con_lai if d is not c and d["x"] >= c["x"] + c["w"] and d["h"] >= 0.5 * hc]
        if trai and phai and 0.4 * hc <= min(trai) <= 3 * hc and 0.4 * hc <= min(phai) <= 3 * hc:
            cong.append(c)
    con_lai = [c for c in con_lai if c not in cong]
    # dấu '+' viết tay giống chữ 't' (nét dọc dài, nét ngang ngắn): đứng RIÊNG giữa hai khoảng trống lớn
    for c in list(con_lai):
        if not _cong_viet_tay(c, nhan, hc):
            continue
        cy = c["y"] + c["h"] / 2
        if not (tren - 0.1 * hc <= cy <= day - 0.25 * hc) or _la_chi_so(c, hc, tren, day):
            continue
        ben = [d for d in con_lai if d is not c and d["h"] >= 0.45 * hc
               and min(d["x"] + d["w"], c["x"] + c["w"]) - max(d["x"], c["x"]) <= 0]
        trai = [c["x"] - (d["x"] + d["w"]) for d in ben if d["x"] + d["w"] <= c["x"]]
        phai = [d["x"] - (c["x"] + c["w"]) for d in ben if d["x"] >= c["x"] + c["w"]]
        if trai and phai and min(trai) >= 0.55 * hc and min(phai) >= 0.55 * hc:
            cong.append(c)
    con_lai = [c for c in con_lai if c not in cong]
    cong += _tim_dau_cong_bang_ocr(nhi_phan, nhan, con_lai, hc, tren, day)
    con_lai = [c for c in con_lai if c not in cong]
    moc = sorted([c["x"] + c["w"] / 2 for c in cong])

    def nhom(ds):
        ds = sorted(ds, key=lambda c: c["x"])
        ra = {}
        for c in ds:
            k = sum(1 for m in moc if m < c["x"] + c["w"] / 2)
            ra.setdefault(k, []).append(c)
        return [ra[k] for k in sorted(ra)]

    chuoi = None
    if len(cac_mt) >= 2:  # các đoạn giữa những mũi tên
        bien = [-1e9] + [m["x"] + m["w"] / 2 for m in cac_mt] + [1e9]
        chuoi = [nhom([c for c in con_lai if bien[k] < c["x"] + c["w"] / 2 < bien[k + 1]]) for k in range(len(bien) - 1)]
    if mt is not None:
        trai = nhom([c for c in con_lai if c["x"] + c["w"] / 2 < ax0])
        phai = nhom([c for c in con_lai if c["x"] + c["w"] / 2 > ax1])
        if can_mui_ten and (not trai or not phai):
            return None
    else:
        trai, phai = nhom(con_lai), []
    nho = lambda g: max(c["h"] for c in g) < 0.45 * hc or sum(c["a"] for c in g) < 0.12 * hc * hc
    trai = [g for g in trai if not nho(g)]  # mẩu lề, vết bẩn
    if chuoi:
        chuoi = [[g for g in doan if not nho(g)] for doan in chuoi]
    phai = [g for g in phai if not nho(g)]
    tat_ca = trai + phai
    x_dau = min((c["x"] for g in tat_ca for c in g), default=0)
    x_cuoi = max((c["x"] + c["w"] for g in tat_ca for c in g), default=0)
    return {"mui_ten": mt, "cac_mui_ten": cac_mt, "chuoi": chuoi, "loai_mui_ten": mt["loai"] if mt else "", "dieu_kien": dieu_kien, "cong": cong,
            "cac_chat_trai": trai, "cac_chat_phai": phai, "nhan": nhan, "hc": hc, "tren": tren, "day": day,
            "cong_dau": bool(moc) and moc[0] < x_dau, "cong_cuoi": bool(moc) and moc[-1] > x_cuoi}


def _cong_viet_tay(c, nhan, hc):
    """Nét giống '+' viết tay: hẹp (<= 0.75 hc), cao 0.5–1.3 hc, có một hàng ở khoảng giữa rộng hơn hẳn
    độ dày nét dọc (nét ngang cắt qua)."""
    if not (0.5 * hc <= c["h"] <= 1.3 * hc and c["w"] <= 0.75 * hc and c["a"] >= 0.04 * hc * hc):
        return False
    m = nhan[c["y"]:c["y"] + c["h"], c["x"]:c["x"] + c["w"]] == c["i"]
    rong = np.array([(int(np.ptp(np.nonzero(r)[0])) + 1) if r.any() else 0 for r in m])
    co = rong[rong > 0]
    if len(co) < 5:
        return False
    day_net = float(np.median(co))
    giua = rong[int(0.15 * c["h"]):int(0.8 * c["h"]) + 1]
    return len(giua) > 0 and giua.max() >= max(2.2 * day_net, 0.3 * hc) and (rong >= 0.7 * giua.max()).sum() <= 0.35 * c["h"]


def _duong_chu(tp, hc):
    """Đường đỉnh chữ hoa và đường chân chữ (baseline) của dòng, tính từ các nét cao ~ chữ hoa/chữ số."""
    lon = [c for c in tp if c["h"] >= 0.85 * hc] or tp
    return float(np.median([c["y"] for c in lon])), float(np.median([c["y"] + c["h"] for c in lon]))


def _la_chi_so(c, hc, tren, day):
    """Chỉ số dưới: nét nhỏ, đỉnh thấp hơn hẳn đỉnh chữ hoa, đáy thò xuống dưới đường chân chữ."""
    return (0.28 * hc <= c["h"] <= 0.85 * hc and c["a"] >= 0.04 * hc * hc
            and c["y"] >= tren + 0.3 * hc and c["y"] + c["h"] >= day + 0.12 * hc)


def ghep_lai_chi_so(nhan, nhom, hc, tren, day):
    """Vẽ lại một cụm nét với chỉ số dưới được PHÓNG TO về cỡ chữ thường và đặt lên đường chân chữ.

    'H₂SO₄' viết tay -> ảnh 'H2SO4' cỡ chữ đều nhau: EasyOCR đọc chữ số cỡ thường chính xác hơn nhiều
    (bản cũ hay đọc ₂ thành 'z', ₄ thành 'a', ₃ thành 's'). Theo quy ước, số đứng sau ký hiệu nguyên tố
    luôn là chỉ số dưới nên không mất thông tin.
    """
    hc = max(hc, 8.0)
    don_vi = []  # gộp các nét chồng nhau theo phương ngang (dấu chấm chữ i, hai nét của '=')
    for c in sorted(nhom, key=lambda c: c["x"]):
        if don_vi:
            u = don_vi[-1]
            chong = u["x1"] - c["x"]
            if chong > 0.5 * min(c["w"], u["x1"] - u["x0"]):
                u["ds"].append(c)
                u["x1"] = max(u["x1"], c["x"] + c["w"])
                u["y0"] = min(u["y0"], c["y"])
                u["y1"] = max(u["y1"], c["y"] + c["h"])
                continue
        don_vi.append({"ds": [c], "x0": c["x"], "x1": c["x"] + c["w"], "y0": c["y"], "y1": c["y"] + c["h"]})
    pad = int(0.5 * hc)
    y_day = pad + int(1.3 * hc)
    H = y_day + int(0.7 * hc) + pad
    manh, x, x_truoc = [], pad, None
    for u in don_vi:
        m = np.isin(nhan[u["y0"] : u["y1"], u["x0"] : u["x1"]], [c["i"] for c in u["ds"]]).astype(np.uint8) * 255
        if all(_la_chi_so(c, hc, tren, day) for c in u["ds"]):
            s = 0.95 * hc / max(1, m.shape[0])
            m = cv2.resize(m, (max(1, int(m.shape[1] * s)), max(1, int(m.shape[0] * s))), interpolation=cv2.INTER_LINEAR)
            y0 = y_day - m.shape[0]
        else:
            y0 = int(round(y_day - (day - u["y0"])))
        khe = 0 if x_truoc is None else max(int(0.12 * hc), int(u["x0"] - x_truoc))
        x += khe
        manh.append((x, y0, m))
        x += m.shape[1]
        x_truoc = u["x1"]
    nen = np.zeros((H, x + pad), np.uint8)
    for x0, y0, m in manh:
        y0c, y1c = max(0, y0), min(H, y0 + m.shape[0])
        if y1c > y0c:
            nen[y0c:y1c, x0 : x0 + m.shape[1]] = np.maximum(nen[y0c:y1c, x0 : x0 + m.shape[1]], m[y0c - y0 : y1c - y0])
    _, nen = cv2.threshold(nen, 127, 255, cv2.THRESH_BINARY)
    return cv2.bitwise_not(nen)


def _cat_nhom(nhi_phan, nhan, nhom, le=4):
    """Ảnh trắng đen chỉ chứa các nét thuộc `nhom` (che các nét khác)."""
    x0 = max(0, min(c["x"] for c in nhom) - le)
    x1 = min(nhi_phan.shape[1], max(c["x"] + c["w"] for c in nhom) + le)
    y0 = max(0, min(c["y"] for c in nhom) - le)
    y1 = min(nhi_phan.shape[0], max(c["y"] + c["h"] for c in nhom) + le)
    vung = nhan[y0:y1, x0:x1]
    giu = np.isin(vung, [c["i"] for c in nhom])
    return np.where(giu, 0, 255).astype(np.uint8)


def _chuan_dieu_kien(s):
    s = s.strip()
    if re.fullmatch(r"[tT+fr4][°o0Oº*'?]?|to|t\s*0|\+\s*[0o°]", s):
        return "t°"
    s = re.sub(r"(?<![A-Za-z])[t+][°o0º](?![A-Za-z0-9])", "t°", s)
    s = re.sub(r"^[4+f](?=\s*,)", "t°", s)
    return s.replace("to,", "t°,").replace("t0", "t°")


# ---------------------------------------------------------------------------
# 9. NHẬN DIỆN MỘT DÒNG (dùng cho cả vùng tự tìm lẫn vùng người dùng khoanh)
# ---------------------------------------------------------------------------
NGUONG_KHONG_RO = 40.0  # % — cụm nào OCR tin cậy dưới ngưỡng này sẽ được đánh dấu [không rõ: ...]


# ---------------------------------------------------------------------------
# 8b. ĐỌC CÓ RÀNG BUỘC TỪ ĐIỂN (giải mã CTC theo từ điển chất)
# ---------------------------------------------------------------------------
# EasyOCR là mạng CRNN + CTC: với mỗi khung hình (cột ảnh) mạng cho xác suất của từng ký tự.
# Thay vì chỉ lấy chuỗi "đoán tốt nhất" (rất hay sai với chữ viết tay), ta tính xác suất CTC của MỌI chất
# trong từ điển (kèm hệ số 2..9) trên cùng ảnh đó và chọn chất có xác suất lớn nhất.

def _ctc_logp(anh_nhi_phan, reader=None):
    """Ảnh trắng đen một cụm -> (log-xác suất T x C, ảnh đã đưa vào mạng)."""
    import torch
    reader = reader or _reader_en()
    img = _chuan_bi_cho_ocr(anh_nhi_phan)
    h, w = img.shape
    W = max(8, int(np.ceil(64 * w / h)))
    img64 = cv2.resize(img, (W, 64), interpolation=cv2.INTER_CUBIC)
    t = (torch.from_numpy(img64).float() / 255.0 - 0.5) / 0.5
    with torch.no_grad():
        out = reader.recognizer(t[None, None], torch.zeros(1, 1, dtype=torch.long))
    # làm mềm (temperature scaling): mô hình quá tự tin, ký tự gần đúng (s/3, z/2…) phải còn chút xác suất
    logp = torch.log_softmax(out / NHIET_DO, 2)[0]
    # dấu cách / chấm vụn giữa các nét viết tay không mang thông tin: gộp vào ký tự trống (blank) của CTC
    d = reader.converter.dict
    bo = [d[ch] for ch in " ~`'\".;:_" if ch in d]
    logp[:, 0] = torch.logsumexp(logp[:, [0] + bo], dim=1)
    logp[:, bo] = -1e4
    return logp, img


def _ctc_tham_lam(logp, reader=None):
    """Giải mã tham lam: chuỗi + khung hình (giữa) của từng ký tự."""
    reader = reader or _reader_en()
    chi_so = logp.argmax(1).tolist()
    chu, khung, truoc = [], [], 0
    for t, k in enumerate(chi_so):
        if k != 0 and k != truoc:
            chu.append(reader.character[k - 1])
            khung.append([t, t])
        elif k != 0 and khung:
            khung[-1][1] = t
        truoc = k
    return "".join(chu), [(a + b) / 2 for a, b in khung], float(logp.max(1).values.sum())


_UNG_VIEN_TD = None
PHAT_RAC = 3.0        # phạt (nats) cho mỗi nét "rác" bị bỏ qua (nhãn a), đầu mũi tên, ↓ ↑ …)
NHIET_DO = 3.0        # nhiệt độ làm mềm xác suất CTC
PHAT_RAC_KHUNG = 0.5  # phạt thêm cho mỗi khung hình (cột ảnh) mà nét rác chiếm


PHAT_THIEU_KY_TU = 0.8  # phạt cho mỗi chỉ số dưới / dấu ngoặc mà mô hình không nhìn thấy (chữ viết tay)


def _khung_xuong(c):
    """Bỏ chỉ số dưới và ngoặc: '(NH2)2CO' -> 'NHCO' (chữ viết tay hay bị mất các nét nhỏ này)."""
    return re.sub(r"(?<=[A-Za-z)])\d+|[()]", "", c)


def _ung_vien_tu_dien():
    """Danh sách chuỗi đích -> [(chất, phạt)], gồm dạng đầy đủ và dạng khung xương."""
    global _UNG_VIEN_TD
    if _UNG_VIEN_TD is None:
        bang = {}
        for c in sorted(CHAT_PHO_BIEN):
            bien_the = {c, _khung_xuong(c)}
            if "Si" in c:  # nét chữ i viết dính vào S, mô hình không thấy
                bien_the |= {v.replace("Si", "S") for v in list(bien_the)}
            for hs in [""] + list("23456789"):
                for v in bien_the:
                    if v:
                        thieu_i = c.count("Si") - v.count("Si")  # nét i dính vào S: phạt nhẹ hơn
                        phat = PHAT_THIEU_KY_TU * (len(c) - len(v) - thieu_i) + 0.4 * thieu_i
                        bang.setdefault(hs + v, []).append((hs + c, phat))
        _UNG_VIEN_TD = bang
    return _UNG_VIEN_TD


def _nll_ctc(logp, ung_vien, reader=None):
    """-log P(chuỗi | ảnh) theo CTC cho nhiều chuỗi cùng lúc. Ký tự '§' = một nét bất kỳ (rác)."""
    import torch
    reader = reader or _reader_en()
    d = dict(reader.converter.dict)
    T, C = logp.shape
    # "một ký tự nào đó", bị phạt theo TỪNG khung hình nó chiếm -> chỉ đáng dùng cho nét thừa ngắn
    rac = torch.logsumexp(logp[:, 1:], dim=1, keepdim=True) - PHAT_RAC_KHUNG
    lp_mo_rong = torch.cat([logp, rac], 1)
    d["§"] = C
    ok = [u for u in ung_vien if u and all(ch in d for ch in u)]
    ra = {}
    for k in range(0, len(ok), 3000):
        lo = ok[k : k + 3000]
        dich = torch.tensor([d[ch] for u in lo for ch in u], dtype=torch.long)
        dai = torch.tensor([len(u) for u in lo], dtype=torch.long)
        lp = lp_mo_rong[:, None, :].expand(T, len(lo), C + 1)
        nll = torch.nn.functional.ctc_loss(lp, dich, torch.full((len(lo),), T, dtype=torch.long), dai,
                                           blank=0, reduction="none", zero_infinity=False)
        for u, v in zip(lo, nll.tolist()):
            if np.isfinite(v) and v < 1e4:
                ra[u] = v + PHAT_RAC * u.count("§")
    return ra


def doc_theo_tu_dien(cac_anh):
    """Chọn chất trong từ điển khớp nhất với (các phiên bản) ảnh của MỘT chất.

    Cho phép bỏ qua tối đa 2 nét rác ở đầu và 1 ở cuối (mỗi nét bị phạt PHAT_RAC).
    Trả về dict: chat, nll, bien (độ chênh với phương án khác công thức gần nhất), tham_lam, top."""
    tot = {}
    tham_lam = ""
    for anh in cac_anh:
        logp, _ = _ctc_logp(anh)
        if logp.shape[0] < 2:
            continue
        chu, _, _ = _ctc_tham_lam(logp)
        tham_lam = tham_lam or chu
        co_so = _ung_vien_tu_dien()
        diem = _nll_ctc(logp, co_so + ["§" + u for u in co_so])
        gop = {}
        for u, v in diem.items():
            g = u.lstrip("§")
            gop[g] = min(gop.get(g, 1e9), v)
        dau = sorted(gop, key=gop.get)[:60]
        them = _nll_ctc(logp, [a + u + b for u in dau for a in ("", "§", "§§") for b in ("", "§")])
        for u, v in them.items():
            g = u.strip("§")
            gop[g] = min(gop[g], v)
        for u, v in gop.items():
            tot[u] = min(tot.get(u, 1e9), v)
    if not tot:
        return None
    xep = sorted(tot, key=tot.get)
    goc = _tach_he_so(xep[0])[1]
    khac = next((u for u in xep[1:] if _tach_he_so(u)[1] != goc), None)
    bien = (tot[khac] - tot[xep[0]]) if khac else 99.0
    return {"chat": xep[0], "nll": tot[xep[0]], "bien": bien, "tham_lam": tham_lam,
            "top": [(u, round(tot[u], 2)) for u in xep[:5]]}


# ---------------------------------------------------------------------------
# 8c. BỘ ĐỌC CẢ DÒNG RapidOCR (PP-OCRv3) + GIẢI MÃ TỪ ĐIỂN CÓ TẬP NHẦM LẪN CHỮ VIẾT TAY
# ---------------------------------------------------------------------------
# Đọc CẢ DÒNG một lần (mô hình thấy đủ ngữ cảnh), rồi cắt ma trận xác suất theo vị trí x của từng chất
# (lấy từ phân tích hình học: mũi tên, dấu +) và giải mã mỗi đoạn theo từ điển chất.
_RAPID = None
_RAPID_ENGINE = None


def _rapid():
    global _RAPID, _RAPID_ENGINE
    if _RAPID is None:
        with _KHOA_RAPID:
            if _RAPID is None:
                try:
                    from rapidocr_onnxruntime import RapidOCR
                    eng = RapidOCR()
                    tr = getattr(eng, "text_rec", None) or getattr(eng, "text_recognizer", None)
                    if tr is None:
                        raise AttributeError("RapidOCR không có text_rec / text_recognizer")
                    _RAPID_ENGINE = eng
                    ch = ["blank"] + list(tr.postprocess_op.character[1:])
                    _RAPID = (tr, ch, {c: i for i, c in enumerate(ch)})
                except Exception as e:
                    print("Không dùng được RapidOCR:", e)
                    _RAPID = False
                    _RAPID_ENGINE = False
    return _RAPID


_LATEX_OCR = None
_TROCR = None
_GLM_OCR = None
_GLM_MODEL = _os.environ.get("PTHH_GLM_MODEL", "zai-org/GLM-OCR")
_VLM_CACHE = (0.0, False)
_VLM_URL = _os.environ.get("PTHH_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
_VLM_MODEL = _os.environ.get("PTHH_VLM_MODEL", "qwen2.5vl:3b")
_VLM_PROMPT = (
    "Đọc chính xác phương trình hoá học viết tay hoặc in trong ảnh. "
    "Chỉ trả về DUY NHẤT phương trình trên 1 dòng (dùng '->' hoặc '⇌' cho mũi tên, "
    "giữ đúng chỉ số dưới/trên như H2SO4, Fe2+, SO4^2-, ↓, ↑). "
    "Không giải thích, không thêm markdown hay dấu ngoặc kép."
)


def _ten_vlm_hien_tai():
    return _VLM_MODEL


def _vlm_san_sang(lam_moi=False):
    """True nếu Ollama local đang chạy và đã có model VLM."""
    global _VLM_CACHE
    import time
    bay_gio = time.time()
    if not lam_moi and bay_gio - _VLM_CACHE[0] < 15.0:
        return _VLM_CACHE[1]
    ok = False
    try:
        import requests
        r = requests.get(f"{_VLM_URL}/api/tags", timeout=1.5)
        if r.status_code == 200:
            ten_muc_tieu = _VLM_MODEL.lower()
            goc_muc_tieu = ten_muc_tieu.split(":")[0]
            ds = r.json().get("models", []) or []
            for m in ds:
                ten = str(m.get("name") or m.get("model") or "").lower()
                if ten == ten_muc_tieu or (":" not in ten_muc_tieu and ten.startswith(goc_muc_tieu + ":")):
                    ok = True
                    break
    except Exception:
        ok = False
    _VLM_CACHE = (bay_gio, ok)
    return ok


def _chuan_hoa_ket_qua_vlm(raw, cach_doc):
    if not raw:
        return None
    s = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", str(raw).strip()).strip()
    cac_dong = []
    for d in s.splitlines():
        t = d.strip().strip("`\"'").strip()
        t = re.sub(r"^\$+\s*|\s*\$+$", "", t).strip()
        if t:
            cac_dong.append(t)
    tho = next(
        (d for d in cac_dong if re.search(r"->|→|⇌|=>|=|\\rightarrow|\\longrightarrow|\\rightleftharpoons", d)),
        cac_dong[0] if cac_dong else "",
    )
    if "\\" in tho or "_" in tho or "{" in tho:
        tho = re.sub(r"([_^])\s+\{", r"\1{", tho)
        tho = re.sub(r"([_^])\s+([0-9A-Za-z])", r"\1\2", tho)
        tho = _latex_sang_pthh(tho)
        # GLM-OCR trả về công thức tách khoảng trắng từng ký tự: "K 2 C O 3 + 2 H C l → 2 K C l"
        # Nối lại từng cụm chất (giữ khoảng trắng quanh dấu +, →, ⇌, =)
        tho = re.sub(r"\s*([+→⇌=])\s*", r" \1 ", tho)
        cac_ve = []
        for phan in re.split(r"(\s+[+→⇌=]\s+)", tho):
            if re.fullmatch(r"\s+[+→⇌=]\s+", phan):
                cac_ve.append(phan.strip())
            else:
                cac_ve.append(re.sub(r"\s+", "", phan))
        tho = " ".join(p for p in cac_ve if p)
    if not tho:
        return None
    pt = sua_loi_ocr(tho)
    r = _ket_qua_rong(tho, pt, 95.0 if cach_doc == "glm_ocr" else 90.0)
    r.update({"cach_doc": cach_doc, "co_mui_ten": bool(re.search(r"→|⇌|=", pt))})
    return r


def _doc_bang_vlm(xam, goc=None):
    """Nhận diện một dòng PTHH (đặc biệt chữ viết tay) bằng VLM local qua Ollama (offline)."""
    if not _vlm_san_sang():
        return None
    anh = goc if (goc is not None and goc.size > 0) else xam
    if anh is None or anh.size == 0:
        return None
    bgr = cv2.cvtColor(anh, cv2.COLOR_GRAY2BGR) if anh.ndim == 2 else anh
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        return None
    import base64
    import requests
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    try:
        res = requests.post(
            f"{_VLM_URL}/api/generate",
            json={
                "model": _VLM_MODEL,
                "prompt": _VLM_PROMPT,
                "images": [b64],
                "stream": False,
                "options": {"temperature": 0.0, "num_predict": 128},
            },
            timeout=60,
        )
        if res.status_code != 200:
            return None
        raw = (res.json().get("response") or "").strip()
    except Exception:
        return None
    return _chuan_hoa_ket_qua_vlm(raw, "vlm_ollama")


def _latex_ocr():
    """Bộ nhận diện công thức hoá học Rapid-LaTeX-OCR (ONNX, offline)."""
    global _LATEX_OCR
    if _LATEX_OCR is None:
        with _KHOA_LATEX:
            if _LATEX_OCR is None:
                try:
                    from rapid_latex_ocr import LaTeXOCR
                    _LATEX_OCR = LaTeXOCR()
                    ed = getattr(_LATEX_OCR, "encoder_decoder", None)
                    if ed is not None and getattr(ed, "max_seq_len", 512) > 96:
                        ed.max_seq_len = 96
                except Exception as e:
                    print("Không dùng được Rapid-LaTeX-OCR:", e)
                    _LATEX_OCR = False
    return _LATEX_OCR


def _glm_co_san():
    """True nếu model GLM-OCR đã có sẵn trong cache local (không tự chặn mạng)."""
    try:
        from huggingface_hub import try_to_load_from_cache
        p = try_to_load_from_cache(_GLM_MODEL, "model.safetensors")
        return isinstance(p, str) and _os.path.isfile(p)
    except Exception:
        return False


def _glm_ocr():
    """Bộ nhận diện VLM chuyên OCR offline (zai-org/GLM-OCR, 0.9B, chạy trực tiếp bằng transformers)."""
    global _GLM_OCR
    if _GLM_OCR is None:
        with _KHOA_GLM:
            if _GLM_OCR is None:
                try:
                    import torch
                    from transformers import AutoProcessor, GlmOcrForConditionalGeneration
                    try:
                        proc = AutoProcessor.from_pretrained(_GLM_MODEL, local_files_only=True)
                        model = GlmOcrForConditionalGeneration.from_pretrained(
                            _GLM_MODEL, torch_dtype=torch.float32, local_files_only=True
                        )
                    except OSError:
                        proc = AutoProcessor.from_pretrained(_GLM_MODEL)
                        model = GlmOcrForConditionalGeneration.from_pretrained(
                            _GLM_MODEL, torch_dtype=torch.float32
                        )
                    model.eval()
                    _GLM_OCR = (proc, model)
                except Exception as e:
                    print("Không dùng được GLM-OCR:", e)
                    _GLM_OCR = False
    return _GLM_OCR


def _doc_bang_glm_ocr(xam, goc=None, prompt="Formula Recognition:"):
    """Nhận diện một dòng PTHH viết tay hoặc in bằng GLM-OCR (offline, không cần API)."""
    pair = _glm_ocr()
    if not pair:
        return None
    proc, model = pair
    import torch
    from PIL import Image
    anh = goc if (goc is not None and goc.size > 0) else xam
    if anh is None or anh.size == 0:
        return None
    rgb = cv2.cvtColor(anh, cv2.COLOR_GRAY2RGB) if anh.ndim == 2 else cv2.cvtColor(anh, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    try:
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": pil_img},
                {"type": "text", "text": prompt},
            ],
        }]
        inputs = proc.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        inputs.pop("token_type_ids", None)
        with _KHOA_GLM, torch.no_grad():
            ids = model.generate(**inputs, max_new_tokens=96, do_sample=False)
            raw = proc.decode(ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    except Exception as e:
        print("Lỗi suy luận GLM-OCR:", e)
        return None
    return _chuan_hoa_ket_qua_vlm(raw, "glm_ocr")


def _trocr_handwritten():
    """Bộ nhận diện chữ viết tay TrOCR (microsoft/trocr-small-handwritten, CPU offline)."""
    global _TROCR
    if _TROCR is None:
        with _KHOA_TROCR:
            if _TROCR is None:
                try:
                    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
                    ten = _os.environ.get("PTHH_TROCR_MODEL", "microsoft/trocr-small-handwritten")
                    try:
                        proc = TrOCRProcessor.from_pretrained(ten, local_files_only=True)
                        model = VisionEncoderDecoderModel.from_pretrained(ten, local_files_only=True)
                    except OSError:
                        proc = TrOCRProcessor.from_pretrained(ten)
                        model = VisionEncoderDecoderModel.from_pretrained(ten)
                    model.eval()
                    _TROCR = (proc, model)
                except Exception as e:
                    print("Không dùng được TrOCR:", e)
                    _TROCR = False
    return _TROCR


def _latex_sang_pthh(tex):
    """Chuyển chuỗi LaTeX (từ Rapid-LaTeX-OCR) thành phương trình hoá học chữ thuần."""
    if not tex:
        return ""
    s = str(tex).strip()
    s = re.sub(r"\\(?:displaystyle|textstyle|scriptstyle|left|right|quad|qquad|limits|nolimits)(?![A-Za-z])", " ", s)
    s = re.sub(r"\\(?:rm|bf|it|sf|tt|cal)(?![A-Za-z])", "", s)
    s = re.sub(r"\\[,;!:\s]", " ", s)
    s = re.sub(r"_\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"_([0-9A-Za-z])", r"\1", s)
    s = re.sub(r"\^\{([^{}]*)\}", r"^\1", s)
    s = re.sub(r"\\(?:mathrm|text|mathbf|mathit|mathsf|operatorname|mathcal|textbf|textit)\s*\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\(?:mathrm|text|mathbf|mathit|mathsf|operatorname|mathcal)\s*\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\(?:mathrm|text|mathbf|mathit|mathsf|operatorname|mathcal|textbf|textit)(?![A-Za-z])", "", s)
    s = re.sub(r"\\xrightarrow(?:\[[^\]]*\])?\s*\{(?:[^{}]|\{[^{}]*\})*\}", " → ", s)
    s = re.sub(r"\\xleftarrow(?:\[[^\]]*\])?\s*\{(?:[^{}]|\{[^{}]*\})*\}", " → ", s)
    s = re.sub(r"\\(?:rightleftharpoons|leftrightharpoons|leftrightarrow|Longleftrightarrow|Leftrightarrow)", " ⇌ ", s)
    s = re.sub(r"\\(?:longrightarrow|rightarrow|Longrightarrow|Rightarrow|to)(?![A-Za-z])", " → ", s)
    s = re.sub(r"\\(?:cdot|bullet|times)(?![A-Za-z])", "·", s)
    s = re.sub(r"\\uparrow(?![A-Za-z])", "↑", s)
    s = re.sub(r"\\downarrow(?![A-Za-z])", "↓", s)
    s = s.replace("{", "").replace("}", "").replace("\\", "")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _doc_bang_latex_ocr(xam, goc=None, nhieu_anh=True):
    """Nhận diện một dòng công thức PTHH bằng Rapid-LaTeX-OCR."""
    m = _latex_ocr()
    if not m:
        return None
    cac_anh = []
    if goc is not None and goc.size > 0:
        g = cv2.cvtColor(goc, cv2.COLOR_BGR2GRAY) if goc.ndim == 3 else goc
        cac_anh.append(g)
    if (nhieu_anh or not cac_anh) and xam is not None and xam.size > 0:
        cac_anh.append(xam)
    tot = None
    for anh in cac_anh:
        try:
            ok, buf = cv2.imencode(".png", anh)
            if not ok:
                continue
            with _KHOA_LATEX:
                kq = m(buf.tobytes())
            tex = kq[0] if isinstance(kq, tuple) else kq
        except Exception:
            continue
        tho = _latex_sang_pthh(tex)
        if not tho:
            continue
        pt = sua_loi_ocr(tho)
        r = _ket_qua_rong(tho, pt, 88.0)
        r.update({"cach_doc": "latex_ocr", "co_mui_ten": bool(re.search(r"→|⇌|=", pt))})
        d = (diem_hoa_hoc(r), len(pt))
        if tot is None or d > tot[0]:
            tot = (d, r)
        if d[0][:2] == (1, 1):
            break
    return tot[1] if tot else None


def _doc_bang_trocr(xam, goc=None):
    """Nhận diện một dòng viết tay bằng TrOCR (microsoft/trocr-small-handwritten)."""
    pair = _trocr_handwritten()
    if not pair:
        return None
    proc, model = pair
    from PIL import Image
    import torch
    anh = goc if (goc is not None and goc.size > 0) else xam
    if anh is None or anh.size == 0:
        return None
    if anh.ndim == 2:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(anh)
        rgb = cv2.cvtColor(clahe, cv2.COLOR_GRAY2RGB)
    else:
        rgb = cv2.cvtColor(anh, cv2.COLOR_BGR2RGB)
    try:
        pil_img = Image.fromarray(rgb)
        with _KHOA_TROCR, torch.no_grad():
            px = proc(images=pil_img, return_tensors="pt").pixel_values
            ids = model.generate(px, max_new_tokens=64)
            tho = (proc.batch_decode(ids, skip_special_tokens=True)[0] or "").strip()
    except Exception:
        return None
    if not tho:
        return None
    pt = sua_loi_ocr(tho)
    r = _ket_qua_rong(tho, pt, 82.0)
    r.update({"cach_doc": "trocr_tay", "co_mui_ten": bool(re.search(r"→|⇌|=", pt))})
    return r


def _doc_dong_rapid_truc_tiep(xam, goc=None):
    """Nhận diện trực tiếp một dòng bằng RapidOCR text_rec (nhanh, chính xác với chữ in & chữ rõ)."""
    if not _rapid() or not _RAPID_ENGINE or _RAPID_ENGINE.text_rec is None:
        return None
    cac_anh = []
    if xam is not None and xam.size > 0:
        img = cv2.cvtColor(xam, cv2.COLOR_GRAY2BGR) if xam.ndim == 2 else xam
        cac_anh.append(img)
    if goc is not None and goc.size > 0:
        g = cv2.cvtColor(goc, cv2.COLOR_BGR2GRAY) if goc.ndim == 3 else goc
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)
        cac_anh.append(cv2.cvtColor(clahe, cv2.COLOR_GRAY2BGR))
    tot = None
    for img in cac_anh:
        try:
            with _KHOA_RAPID:
                res, _ = _RAPID_ENGINE.text_rec([img])
        except Exception:
            continue
        if not res:
            continue
        tho, conf = res[0]
        tho = (tho or "").strip()
        if not tho:
            continue
        pt = sua_loi_ocr(tho)
        r = _ket_qua_rong(tho, pt, float(conf) * 100.0)
        r.update({"cach_doc": "dong_rapid", "co_mui_ten": bool(re.search(r"→|⇌|=", pt))})
        d = (diem_hoa_hoc(r), float(conf))
        if tot is None or d > tot[0]:
            tot = (d, r)
    return tot[1] if tot else None


def _phat_hien_vung_rapid(anh_thang, le=10):
    """Phát hiện các dòng văn bản/PTHH bằng RapidOCR DBNet (text_det) rồi gộp các mảnh cùng dòng."""
    if not _rapid() or not _RAPID_ENGINE or getattr(_RAPID_ENGINE, "text_det", None) is None:
        return None
    try:
        with _KHOA_RAPID:
            dt_boxes, _ = _RAPID_ENGINE.text_det(anh_thang)
    except Exception:
        return None
    if dt_boxes is None or len(dt_boxes) == 0:
        return None
    h, w = anh_thang.shape[:2]
    hop = []
    for poly in dt_boxes:
        pts = np.asarray(poly, dtype=np.float32)
        x0, y0 = int(max(0, pts[:, 0].min())), int(max(0, pts[:, 1].min()))
        x1, y1 = int(min(w - 1, pts[:, 0].max())), int(min(h - 1, pts[:, 1].max()))
        if x1 - x0 >= 8 and y1 - y0 >= 8:
            hop.append([x0, y0, x1, y1])
    if not hop:
        return None
    # Gộp các khung nằm trên cùng một dòng ngang (hoặc lồng nhau)
    hop.sort(key=lambda b: ((b[1] + b[3]) / 2.0, b[0]))
    dong = []
    for b in hop:
        bh = max(1, b[3] - b[1])
        byc = (b[1] + b[3]) / 2.0
        ghep = False
        for d in dong:
            dh = max(1, d[3] - d[1])
            dyc = (d[1] + d[3]) / 2.0
            ov_y = min(b[3], d[3]) - max(b[1], d[1])
            min_h = min(bh, dh)
            long_nhau = (ov_y > 0 and min(b[2], d[2]) - max(b[0], d[0]) > 0)
            if ov_y >= 0.25 * min_h or abs(byc - dyc) <= 0.70 * min_h or long_nhau:
                d[0] = min(d[0], b[0])
                d[1] = min(d[1], b[1])
                d[2] = max(d[2], b[2])
                d[3] = max(d[3], b[3])
                ghep = True
                break
        if not ghep:
            dong.append(list(b))
    # Đệm rộng cả ngang lẫn dọc để tránh cắt mất chỉ số dưới/trên, mũi tên hoặc ký tự cuối dòng
    dong_ra = []
    for b in dong:
        bh = max(1, b[3] - b[1])
        pad_x = max(le + 6, int(0.45 * bh))
        pad_y = max(le, int(0.28 * bh))
        dong_ra.append([max(0, b[0] - pad_x), max(0, b[1] - pad_y), min(w - 1, b[2] + pad_x), min(h - 1, b[3] + pad_y)])
    dong_ra.sort(key=lambda b: (b[1], b[0]))
    return dong_ra


# Bộ đọc dòng TỰ HUẤN LUYỆN (thư mục huan_luyen/): đặt pthh_rec.onnx + pthh_rec.json cạnh app.py.
# Có file -> dùng thay RapidOCR cho bước đọc cả dòng (cùng cách giải mã theo từ điển chất phía sau).
MO_HINH_DOC_DONG = "pthh_rec.onnx"
_RIENG = None


def _mo_hinh_rieng():
    global _RIENG
    if _RIENG is None:
        import json
        import os
        _RIENG = False
        for thu_muc in (os.path.dirname(os.path.abspath(__file__)), os.getcwd()):
            fp = os.path.join(thu_muc, MO_HINH_DOC_DONG)
            fj = os.path.splitext(fp)[0] + ".json"
            if os.path.exists(fp) and os.path.exists(fj):
                try:
                    import onnxruntime as ort
                    cfg = json.load(open(fj, encoding="utf-8"))
                    ss = ort.InferenceSession(fp, providers=["CPUExecutionProvider"])
                    ch = cfg["ky_tu"]
                    _RIENG = (ss, ch, {c: i for i, c in enumerate(ch)}, int(cfg.get("cao", 48)))
                    print("Dùng bộ đọc dòng tự huấn luyện:", fp)
                except Exception as e:  # noqa: BLE001
                    print("Không nạp được", fp, e)
                break
    return _RIENG


def _bo_doc_dong():
    """-> (ham: ảnh xám có viền -> ma trận xác suất T x C, danh sách ký tự (0 = blank), ký tự -> cột) hoặc None."""
    rieng = _mo_hinh_rieng()
    if rieng:
        ss, ch, d, cao = rieng

        def ham(img):
            h, w = img.shape[:2]
            W = max(16, min(1600, int(round(w * cao / max(h, 1)))))
            a = cv2.resize(img, (W, cao), interpolation=cv2.INTER_AREA if h > cao else cv2.INTER_CUBIC)
            x = ((a.astype(np.float32) / 255.0 - 0.5) / 0.5)[None, None]
            return ss.run(None, {ss.get_inputs()[0].name: x})[0][0]
        return ham, ch, d
    rp = _rapid()
    if not rp:
        return None
    tr, ch, d = rp

    def ham(img):
        img3 = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        h, w = img.shape[:2]
        return tr.session(tr.resize_norm_img(img3, w / h)[None].astype(np.float32))[0][0]
    return ham, ch, d


# ký tự đúng -> các ký tự mô hình hay đọc ra khi viết tay (vd số 2 viết kiểu 'α', Cl viết 'Cℓ')
NHAM_VIET_TAY = {
    "2": "αQ&adzZ∂ɑ,", "3": "gs,J}y)", "4": "uyqY", "5": "Ss", "6": "G", "7": "T", "8": "B", "9": "gq",
    "O": "0oDQUo()", "o": "O0", "l": "eQℓI1|iL", "C": "c(G", "c": "C(", "H": "hN#", "N": "nHMh", "a": "oαe",
    "S": "s5$", "K": "kR", "I": "l1|i", "(": "C[c{", ")": "J]}", "e": "cl", "g": "q9y", "n": "h", "P": "p",
    "F": "f", "B": "8", "M": "m", "Z": "z2", "u": "U", "r": "", "i": "l1|:;.·ı,'`!", "A": "",
}
NHIET_DO_DONG = 1.5
PHAT_NHAM = 1.0


def _ky_hieu_dich():
    return sorted(set("".join(CHAT_PHO_BIEN)) | set("23456789"))


def ma_tran_dong(anh_xam, gian=1.5):
    """Ảnh xám một dòng -> dict {L: log-xác suất T x (1 + K + 1) [blank, ký hiệu…, rác], cot: ký hiệu->cột,
    chu: chuỗi tham lam, khung: khung hình của từng ký tự tham lam, T}."""
    import torch
    doc, ch, d = _bo_doc_dong()
    if gian != 1.0:  # kéo giãn ngang -> nhiều khung hình hơn cho mỗi ký tự
        anh_xam = cv2.resize(anh_xam, (int(anh_xam.shape[1] * gian), anh_xam.shape[0]), interpolation=cv2.INTER_CUBIC)
    img = cv2.copyMakeBorder(anh_xam, 6, 6, 10, 10, cv2.BORDER_CONSTANT, value=255)
    h, w = img.shape[:2]
    p = doc(img)
    T = p.shape[0]
    # chuỗi tham lam + khung hình
    am = p.argmax(1)
    chu, khung, truoc = [], [], 0
    for t, k in enumerate(am):
        if k and k != truoc:
            chu.append(ch[k]); khung.append(t)
        truoc = k
    trong = [d[c] for c in " `" if c in d]  # dấu chấm KHÔNG gộp: có thể là nét chữ i (Si viết 'S·')
    ky = _ky_hieu_dich()
    tap = sorted({0, *trong} | {d[c] for c in ky if c in d} | {d[x] for c in ky for x in NHAM_VIET_TAY.get(c, "") if x in d})
    lp_full = torch.log(torch.from_numpy(p).float().clamp_min(1e-12))
    vi = {k: j for j, k in enumerate(tap)}
    lpR = torch.log_softmax(lp_full[:, tap], 1)
    lpT = torch.log_softmax(lpR / NHIET_DO_DONG, 1)
    cot_blank = torch.logsumexp(lpT[:, [vi[0]] + [vi[k] for k in trong]], 1, keepdim=True)
    cols, cot = [cot_blank], {}
    for c in ky:
        idx = ([vi[d[c]]] if c in d else []) + [vi[d[x]] for x in NHAM_VIET_TAY.get(c, "") if x in d and x != c]
        if not idx:
            continue
        # ':' '·' 'ı' nằm giữa một công thức hoá học gần như chắc chắn là nét chữ i (Si viết 'S:'/'S·')
        ky_nham = ([c] if c in d else []) + [x for x in NHAM_VIET_TAY.get(c, "") if x in d and x != c]
        pen = torch.tensor([0.0 if (x == c or (c == "i" and x in ":·ı!")) else -(0.3 if c == "i" else PHAT_NHAM)
                            for x in ky_nham])
        cols.append(torch.logsumexp(lpT[:, idx] + pen, 1, keepdim=True))
        cot[c] = len(cols) - 1
    p_rong = torch.from_numpy(p[:, [0] + trong].sum(1)).float()
    rac = torch.log((1 - p_rong).clamp_min(1e-9))[:, None] - PHAT_RAC_KHUNG
    cols.append(rac)
    cot["§"] = len(cols) - 1
    return {"L": torch.cat(cols, 1), "cot": cot, "chu": "".join(chu), "khung": khung, "T": T,
            "w": w, "le": 10, "gian": gian}


def _nll_doan(M, t0, t1, ung_vien):
    import torch
    L = M["L"][max(0, t0) : min(M["T"], t1)]
    T, K = L.shape
    d = M["cot"]
    ok = [u for u in ung_vien if u and all(ch in d for ch in u) and len(u) <= T]
    ra = {}
    for k in range(0, len(ok), 3000):
        lo = ok[k : k + 3000]
        dich = torch.tensor([d[ch] for u in lo for ch in u], dtype=torch.long)
        dai = torch.tensor([len(u) for u in lo], dtype=torch.long)
        nll = torch.nn.functional.ctc_loss(L[:, None, :].expand(T, len(lo), K), dich,
                                           torch.full((len(lo),), T, dtype=torch.long), dai,
                                           blank=0, reduction="none", zero_infinity=False)
        for u, v in zip(lo, nll.tolist()):
            if np.isfinite(v) and v < 1e4:
                ra[u] = v + PHAT_RAC * u.count("§")
    return ra


def _gop_tu_dien(M, t0, t1, ung=None):
    """-> dict chất -> nll (cho phép nét rác ở hai đầu, thiếu chỉ số/ngoặc) trên MỘT phiên bản ảnh.
    ung: danh sách CHẤT cần tính lại kỹ (giai đoạn 2); None = toàn bộ từ điển."""
    bang = _ung_vien_tu_dien()
    if ung is None:
        dich = list(bang)
        diem = _nll_doan(M, t0, t1, dich + ["§" + u for u in dich])
    else:
        dich = [u for u in bang if any(c in ung for c, _ in bang[u])]
        diem = _nll_doan(M, t0, t1, [a + u + b for u in dich for a in ("", "§", "§§") for b in ("", "§")])
    gop = {}
    for u, v in diem.items():
        for c, phat in bang.get(u.strip("§"), []):
            if ung is None or c in ung:
                gop[c] = min(gop.get(c, 1e9), v + phat)
    return gop


def giai_ma_doan(M, t0, t1):
    """Chất trong từ điển khớp nhất với đoạn [t0, t1).
    M là một phiên bản, hoặc danh sách [(M, t0, t1), ...] của nhiều phiên bản ảnh -> cộng điểm các phiên bản."""
    pb = M if isinstance(M, list) else [(M, t0, t1)]
    PHAT_THIEU = 25.0  # phiên bản không tính được chất đó (đoạn quá ngắn) -> phạt
    dong = [_gop_tu_dien(m, a, b) for m, a, b in pb]
    dong = [d for d in dong if d]
    if not dong:
        return None
    nen = [min(d.values()) + PHAT_THIEU for d in dong]
    tong = {u: sum(d.get(u, n) for d, n in zip(dong, nen)) for u in set().union(*dong)}
    dau = sorted(tong, key=tong.get)[:60]
    dong2 = [_gop_tu_dien(m, a, b, dau) for m, a, b in pb]
    dong2 = dong2[: len(dong)]
    for u in dau:
        tong[u] = sum(min(d2.get(u, 1e9), d.get(u, n)) for d, d2, n in zip(dong, dong2, nen))
    xep = sorted(tong, key=tong.get)
    goc = _tach_he_so(xep[0])[1]
    khac = next((u for u in xep[1:] if _tach_he_so(u)[1] != goc), None)
    k = len(dong)
    return {"chat": xep[0], "nll": tong[xep[0]] / k, "bien": (tong[khac] - tong[xep[0]]) / k if khac else 99.0,
            "top": [(u, round(tong[u] / k, 2)) for u in xep[:8]], "so_pb": k}


def _doc_dong_rapid(nhi_phan, xam, ct, goc=None):
    """Đọc PTHH trên một dòng: RapidOCR đọc cả dòng theo NHIỀU PHIÊN BẢN ảnh (ảnh xám sạch / ảnh gốc,
    có / không kéo giãn) -> cắt theo vị trí từng chất -> giải mã từ điển, cộng điểm các phiên bản."""
    hc = ct["hc"] if ct else 20.0
    y0 = y1 = None
    if ct:  # cắt sát dải chữ theo chiều dọc: chữ to hơn sau khi mô hình đưa về cao 48 px
        y0 = int(max(0, ct["tren"] - 0.75 * hc))
        y1 = int(min(xam.shape[0], ct["day"] + 0.75 * hc))
        if y1 - y0 < 0.8 * hc:
            y0 = y1 = None
    bang = (lambda im: im[y0:y1]) if y0 is not None else (lambda im: im)
    nguon = [(bang(xam), 1.0), (bang(xam), 1.5)]
    if goc is not None:
        nguon.append((bang(goc), 1.0))
    PB = []
    for img, gi in nguon:
        m = ma_tran_dong(img, gian=gi)
        sc = m["w"] / m["T"]
        m["x_cua"] = (lambda m_, sc_: (lambda t: ((t + 0.5) * sc_ - m_["le"]) / m_["gian"]))(m, sc)
        m["t_cua"] = (lambda m_, sc_: (lambda x: (x * m_["gian"] + m_["le"]) / sc_))(m, sc)
        PB.append(m)
    M = PB[0]
    x_cua, t_cua = M["x_cua"], M["t_cua"]
    chu, khung = M["chu"], M["khung"]

    def doan_pb(a_, b_):
        return [(m, int(np.floor(m["t_cua"](a_))) - 1, int(np.ceil(m["t_cua"](b_))) + 1) for m in PB]

    # vị trí '+' và mũi tên theo bộ đọc dòng (bổ sung cho phân tích hình học)
    cx_pb = [[m["x_cua"](m["khung"][k]) for k, c in enumerate(m["chu"]) if c == "+"] for m in PB]
    cong_x = [x for x in cx_pb[0] + cx_pb[1] if sum(any(abs(x - y) < 0.5 * hc for y in ds) for ds in cx_pb) >= 2]
    gop_x = []  # gộp các vị trí '+' gần nhau (cùng một dấu, mỗi phiên bản lệch vài pixel)
    for x in sorted(cong_x):
        if gop_x and x - gop_x[-1][-1] < 0.6 * hc:
            gop_x[-1].append(x)
        else:
            gop_x.append([x])
    cong_x = [float(np.mean(g)) for g in gop_x]
    mt = ct["mui_ten"] if ct else None
    ax = (mt["x"], mt["x"] + mt["w"]) if mt else None
    if ax is None:
        m = re.search(r"[-~]+[>)}\]]|→|=+>|—+>|~", chu)
        if m:
            ax = (x_cua(khung[m.start()]) - 0.2 * hc, x_cua(khung[m.end() - 1]) + 0.2 * hc)
    # các đoạn chất: lấy từ nhóm hình học, tách thêm theo '+' mà bộ đọc dòng thấy
    nhom = (ct["cac_chat_trai"] + ct["cac_chat_phai"]) if ct else []
    doan = []
    for g in nhom:
        x0, x1 = min(c["x"] for c in g), max(c["x"] + c["w"] for c in g)
        cat = [x for x in cong_x if x0 + 0.3 * hc < x < x1 - 0.3 * hc]
        moc = [x0] + cat + [x1]
        for a_, b_ in zip(moc[:-1], moc[1:]):
            doan.append((a_ + (0.25 * hc if a_ in cat else 0), b_ - (0.25 * hc if b_ in cat else 0)))
    doan = [(a_, b_) for a_, b_ in doan if b_ - a_ >= 0.4 * hc]  # bỏ đoạn quá hẹp
    if ax is not None and ct and ct["mui_ten"] is None:  # mũi tên chỉ bộ đọc dòng thấy: tách đoạn tại đó
        moi = []
        for a_, b_ in doan:
            if a_ < ax[0] < b_ or a_ < ax[1] < b_:
                if ax[0] - a_ > 0.4 * hc:
                    moi.append((a_, ax[0]))
                if b_ - ax[1] > 0.4 * hc:
                    moi.append((ax[1], b_))
            elif not (ax[0] <= a_ and b_ <= ax[1]):
                moi.append((a_, b_))
        doan = moi
    # cụm nét theo khoảng trống (để bỏ nhãn đầu dòng và tìm dấu '+' bị sót)
    tat_ca = [c for g in nhom for c in g]
    cum = _cum_theo_khoang(tat_ca, hc, khe=0.3) if tat_ca else []
    tl = lambda x0_, x1_: "".join(c for c, k in zip(chu, khung) if t_cua(x0_) - 1 <= k < t_cua(x1_) + 1)
    doan = sorted(doan)
    if doan and len(cum) >= 2:
        k0 = cum[0]
        khe_sau = cum[1]["x0"] - k0["x1"]
        chu0 = tl(k0["x0"], k0["x1"]).strip()
        la_nhan = re.fullmatch(r"[\[(]?[a-hjgyJ]?\s*[)\].,/|1lI]?|[1-9][).,]?|[a-h]", chu0 or "x") is not None
        if k0["x1"] - k0["x0"] <= 1.3 * hc and khe_sau >= 0.45 * hc and la_nhan and doan[0][0] <= k0["x0"] + 1:
            a0, b0 = doan[0]
            if b0 > cum[1]["x0"]:
                doan[0] = (cum[1]["x0"], b0)
            else:
                doan = doan[1:]
    trai, phai, khong_ro, tho = [], [], [], []
    for a_, b_ in doan:
        t0, t1 = int(np.floor(t_cua(a_))) - 1, int(np.ceil(t_cua(b_))) + 1
        # không phiên bản nào đọc ra ký tự nào trong đoạn -> không có bằng chứng, không "ép" thành chất
        if not any(any(ch.strip() for ch, k in zip(m["chu"], m["khung"]) if a2 <= k < b2) for m, a2, b2 in doan_pb(a_, b_)):
            continue
        kq = giai_ma_doan(doan_pb(a_, b_), 0, 0)
        if kq is not None:
            kq["_pb"] = doan_pb(a_, b_)
        if kq is None:
            continue
        # thiếu dấu '+': thử bỏ một cụm hẹp ở giữa đoạn (chính là dấu +) và đọc hai bên riêng
        trong = [k for k in cum if k["x0"] >= a_ - 1 and k["x1"] <= b_ + 1]
        tot_tach = None
        for j in range(1, len(trong) - 1):
            k = trong[j]
            if k["x1"] - k["x0"] > 1.0 * hc:
                continue
            cj = tl(k["x0"], k["x1"]).strip()
            if cj and not all(ch in _CO_THE_LA_CONG for ch in cj):
                continue
            A = giai_ma_doan(doan_pb(a_, trong[j - 1]["x1"]), 0, 0)
            B = giai_ma_doan(doan_pb(trong[j + 1]["x0"], b_), 0, 0)
            if A and B:
                A["_pb"], B["_pb"] = doan_pb(a_, trong[j - 1]["x1"]), doan_pb(trong[j + 1]["x0"], b_)
            if A and B and _tach_he_so(A["chat"])[1] != _tach_he_so(B["chat"])[1]:
                tong = A["nll"] + B["nll"] + (2.0 if cj else 3.5)
                if tong < kq["nll"] and (tot_tach is None or tong < tot_tach[0]):
                    tot_tach = (tong, A, B)
        if tot_tach:
            for kq2 in tot_tach[1:]:
                (trai if ax is None or (a_ + b_) / 2 < ax[0] else phai).append(kq2)
                tho.append(kq2["chat"])
            continue
        doc_tl = "".join(c for c, k in zip(chu, khung) if t0 <= k < t1)
        (trai if ax is None or (a_ + b_) / 2 < ax[0] else phai).append(kq)
        tho.append(doc_tl)
    for kq in trai + phai:
        if kq["bien"] < 1.0:
            khong_ro.append(kq["chat"])
    return trai, phai, khong_ro, chu, ax is not None


def _ket_qua_rong(tho, sua, tin_cay):
    return {"van_ban_tho": tho, "phuong_trinh": sua, "do_tin_cay": round(float(tin_cay), 1),
            "dieu_kien": "", "khong_ro": [], "cach_doc": "ca_dong", "cac_chat": [], "phuong_an": [],
            "cong_dau": False, "cong_cuoi": False, "co_mui_ten": "→" in sua}


_NHAN_DAU_DONG = re.compile(r"^(?:[a-hA-HjJyg]\s*[)\]}.:/|17lI>]|\d{1,2}\s*[).:,]|[*xX]\s*\d)\s*")


def _diem_chat(c):
    hs, cc = _tach_he_so(c)
    return 2 if cc in CHAT_PHO_BIEN else (1 if _hop_le(cc) else 0)


_CO_THE_LA_CONG = set("+tTrf1lI|i4xy")
_DIEM = {2: 3, 1: 1, 0: -3}


def _tach_cum(tho):
    """Chuỗi OCR của một nhóm -> các chất. Dấu '+' viết tay hay bị đọc thành t, 1, l, I, r, f…: thử mọi
    cách cắt tại các ký tự đó (quy hoạch động) và chọn cách cho nhiều chất có trong từ điển nhất."""
    tho = re.sub(r"\s+", "", tho)
    if not tho:
        return []
    if len(tho) > 40:
        return [x for x in tho.split("+") if x]
    n = len(tho)
    vi_tri = [i for i, ch in enumerate(tho) if ch in _CO_THE_LA_CONG]

    @lru_cache(maxsize=None)
    def tot(i):  # (điểm, danh sách đoạn) tốt nhất cho tho[i:]
        if i >= n:
            return (0, ())
        ket = None
        for j in [p for p in vi_tri if p >= i] + [n]:
            doan = tho[i:j]
            if j < n and tho[j] != "+" and (j == i):
                continue
            sau = tot(j + 1) if j < n else (0, ())
            if not doan:
                d = (sau[0] - (0 if j < n and tho[j] == "+" else 2), sau[1])
            else:
                phat = 2 if re.match(r"[1lI|][A-Z(]", doan) else 0  # hệ số 1 không bao giờ được viết
                d = (_DIEM[_diem_chat(sua_chat(doan))] + sau[0] - (1 if j < n else 0) - phat, (doan,) + sau[1])
            if ket is None or d[0] > ket[0]:
                ket = d
            if j < n and tho[j] == "+":
                break  # '+' thật: bắt buộc cắt
        return ket

    return list(tot(0)[1])


def _doc_nhom(nhi_phan, ct, nh, la_dau=False):
    """OCR một nhóm nét (một chất). Thử ảnh đã phóng chỉ số dưới; nếu kết quả không có trong từ điển thì
    thử thêm ảnh gốc của nhóm và giữ bản tốt hơn. Trả về list (thô, đã sửa, tin cậy, phương án)."""
    anh_1 = ghep_lai_chi_so(ct["nhan"], nh, ct["hc"], ct["tren"], ct["day"])
    ket = []
    for anh in (anh_1, None):
        if anh is None:
            if ket and min(_diem_chat(x[1]) for x in ket[-1]) == 2:
                break
            anh = _cat_nhom(nhi_phan, ct["nhan"], nh)
        tho, tc = doc_mot_chat(anh, allowlist=KY_TU_CONG_THUC + "+")
        if la_dau:
            tho = _NHAN_DAU_DONG.sub("", tho)
        cum = [(t, sua_chat(t), tc, cac_phuong_an(t)) for t in _tach_cum(tho)]
        if cum:
            ket.append(cum)
    if not ket:
        return []
    return max(ket, key=lambda cum: (min(_diem_chat(x[1]) for x in cum), np.mean([x[2] for x in cum])))


def _chon_to_hop(ve_trai, ve_phai):
    """Chất nào có nhiều phương án hoà điểm (vd 'FeCQ3' -> FeCO3 / FeCl3): chọn tổ hợp làm PTHH hợp lệ
    và cân bằng được. Trả về (trái, phải) là list chuỗi chất."""
    import itertools
    trai = [x[3] for x in ve_trai]
    phai = [x[3] for x in ve_phai]
    tat = trai + phai
    if all(len(p) == 1 for p in tat) or __import__("math").prod(len(p) for p in tat) > 256:
        return [p[0] for p in trai], [p[0] for p in phai]
    tot = None
    for combo in itertools.product(*tat):
        pt = " + ".join(combo[: len(trai)]) + " → " + " + ".join(combo[len(trai):])
        diem = (la_pthh(pt)[0], can_bang(pt) is not None, kiem_tra_can_bang(pt) is True)
        if tot is None or diem > tot[0]:
            tot = (diem, combo)
    combo = tot[1]
    return list(combo[: len(trai)]), list(combo[len(trai):])


def _doc_dieu_kien(nhi_phan, ct):
    if not ct["dieu_kien"]:
        return ""
    mt = ct["mui_ten"]
    tren = [c for c in ct["dieu_kien"] if c["y"] + c["h"] <= mt["y"] + mt["h"] / 2]
    duoi = [c for c in ct["dieu_kien"] if c not in tren]
    phan = []
    for nh in (tren, duoi):
        if nh and sum(c["a"] for c in nh) >= 12:
            if CHE_DO_DOC == "doi_chieu":
                s_ = _doc_cum_doi_chieu(nhi_phan, ct, nh, "t°xcp,0123456789")
            else:
                s_, _ = doc_mot_chat(_cat_nhom(nhi_phan, ct["nhan"], nh), allowlist=None, reader=_reader_vi())
            if s_:
                phan.append(_chuan_dieu_kien(s_))
    return ", ".join(phan)


def _doc_theo_cau_truc(nhi_phan, ct):
    """OCR riêng từng chất (đã tách bằng mũi tên & dấu '+'), đọc điều kiện bằng bộ tiếng Việt."""
    khong_ro, tin, ve_doc = [], [], []
    dau = True
    for ve in (ct["cac_chat_trai"], ct["cac_chat_phai"]):
        cac = []
        for nh in ve:
            for x in _doc_nhom(nhi_phan, ct, nh, la_dau=dau):
                tin.append(x[2])
                if x[2] < NGUONG_KHONG_RO or _diem_chat(x[1]) < 2:
                    khong_ro.append(x[1])
                cac.append(x)
            dau = False
        ve_doc.append(cac)
    mui = ct["loai_mui_ten"]
    if ct["mui_ten"] is None:  # không có mũi tên: chỉ là dãy chất (có thể là phần nối tiếp của PTHH dòng trên)
        if not ve_doc[0]:
            return None
        cac_chat = [x[1] for x in ve_doc[0]]
        r = _ket_qua_rong(" + ".join(x[0] for x in ve_doc[0]), " + ".join(cac_chat), np.mean(tin))
        r.update({"cach_doc": "cau_truc", "cac_chat": cac_chat, "khong_ro": khong_ro,
                  "phuong_an": [x[3] for x in ve_doc[0]], "cong_dau": ct["cong_dau"], "cong_cuoi": ct["cong_cuoi"],
                  "co_mui_ten": False})
        return r
    if not ve_doc[0] and not ve_doc[1]:
        return None
    trai, phai = _chon_to_hop(ve_doc[0], ve_doc[1])
    tho = " + ".join(x[0] for x in ve_doc[0]) + f" {mui} " + " + ".join(x[0] for x in ve_doc[1])
    sua = " + ".join(trai) + " → " + " + ".join(phai)
    r = _ket_qua_rong(tho, sua, np.mean(tin) if tin else 0)
    r.update({"dieu_kien": _doc_dieu_kien(nhi_phan, ct), "khong_ro": [k for k in khong_ro if k in trai + phai],
              "cach_doc": "cau_truc", "mui_ten": mui, "cong_cuoi": ct["cong_cuoi"] or not phai,
              "co_mui_ten": True, "phuong_an": [x[3] for x in ve_doc[0] + ve_doc[1]]})
    return r


def giai_ma_phuong_trinh(trai, phai, delta=8.0, toi_da=3000):
    """Chọn tổ hợp chất cho cả phương trình: duyệt theo tổng điểm (nll) tăng dần, ưu tiên tổ hợp
    bảo toàn nguyên tố, cân bằng được, và cân bằng đúng với hệ số đã viết. trai/phai: list kết quả giai_ma_doan."""
    import heapq
    ds = [k["top"] for k in trai + phai]
    n_t = len(trai)
    if not ds:
        return [], []
    goc = tuple(0 for _ in ds)
    tong = lambda idx: sum(ds[i][j][1] for i, j in enumerate(idx))
    best_nll = tong(goc)
    hang = [(best_nll, goc)]
    da = {goc}
    tot = None
    dem = 0
    while hang and dem < toi_da:
        v, idx = heapq.heappop(hang)
        if v > best_nll + delta:
            break
        dem += 1
        chat = [ds[i][j][0] for i, j in enumerate(idx)]
        pt = " + ".join(chat[:n_t]) + " → " + " + ".join(chat[n_t:])
        loi = [_tach_he_so(c)[1] for c in chat[:n_t]], [_tach_he_so(c)[1] for c in chat[n_t:]]
        trung = len(set(loi[0])) < len(loi[0]) or len(set(loi[1])) < len(loi[1])
        ok = la_pthh(pt)[0] if n_t and len(chat) > n_t else False
        if ok:
            hv = _hai_ve(pt)
            chat_che = set(_dem_ve(hv[0])) == set(_dem_ve(hv[1]))
            cb = can_bang(pt) is not None
            dung = kiem_tra_can_bang(pt) is True
            diem = v - 3.0 * chat_che - 4.0 * cb - 4.0 * dung + 8.0 * trung
            if tot is None or diem < tot[0]:
                tot = (diem, chat)
            if chat_che and cb and dung and not trung:
                break
        for i in range(len(ds)):
            if idx[i] + 1 < len(ds[i]):
                moi = idx[:i] + (idx[i] + 1,) + idx[i + 1 :]
                if moi not in da:
                    da.add(moi)
                    heapq.heappush(hang, (tong(moi), moi))
    chat = tot[1] if tot else [k["chat"] for k in trai + phai]
    return chat[:n_t], chat[n_t:]


def _bu_mot_chat(trai, phai, tr_, ph_, chenh_toi_da=6.0, phat_doi_them=1.0):
    """Phương trình đọc ra không cân bằng được: thay MỘT chất bằng bất kỳ chất nào trong từ điển (và nếu cần, đổi
    thêm một chất khác sang một gợi ý hàng đầu của chính vị trí đó) sao cho PTHH hợp lệ và cân bằng được.
    Chỉ nhận khi các chất mới vẫn khớp ảnh gần bằng lựa chọn cũ (tổng chênh <= chenh_toi_da nats).
    Ví dụ 'Fe + SO3 → FeSO4 + O3' (chữ H₂ viết tay bị đọc sai) -> 'Fe + H2SO4 → FeSO4 + H2'.
    Trả về (trái, phải, chất được thay) hoặc None."""
    ds, chon, n_t = trai + phai, list(tr_) + list(ph_), len(trai)
    if len(chon) != len(ds):
        return None
    nll_chon = []
    for k, c in zip(ds, chon):
        top = dict(k["top"])
        nll_chon.append(top.get(c, k["nll"]))
    # phương án đổi thêm cho từng vị trí: các gợi ý hàng đầu gần điểm tốt nhất
    doi_them = [[(u, v - nll_chon[j]) for u, v in k["top"][:6] if u != chon[j] and v <= k["nll"] + 4]
                for j, k in enumerate(ds)]
    tot = None
    for i, k in enumerate(ds):
        if not k.get("_pb"):
            continue
        for j in [None] + [j for j in range(len(ds)) if j != i]:
            for uj, cj in ([(None, 0.0)] if j is None else doi_them[j]):
                nen = list(chon)
                if j is not None:
                    nen[j] = uj
                ung = []
                for c in CHAT_PHO_BIEN:
                    moi = nen[:i] + [c] + nen[i + 1:]
                    pt = " + ".join(moi[:n_t]) + " → " + " + ".join(moi[n_t:])
                    if c != _tach_he_so(chon[i])[1] and la_pthh(pt)[0] and can_bang(pt):
                        ung.append((c, moi))
                if ung:
                    tot = _chon_bu(k, (i, j, uj, cj, ung), tot, chenh_toi_da, phat_doi_them)
    if tot is None:
        return None
    _, moi, c = tot
    return moi[:n_t], moi[n_t:], c


def _chon_bu(k, ung_vien, tot, chenh_toi_da, phat_doi_them):
    i, j, uj, cj, ung = ung_vien
    if "_diem" not in k:
        k["_diem"] = {}
    can = {c for c, _ in ung if c not in k["_diem"]}
    if can:
        dong = [_gop_tu_dien(m, a, b, can) for m, a, b in k["_pb"]]
        dong = [d for d in dong if d]
        for c in can:
            k["_diem"][c] = sum(d.get(c, 1e9) for d in dong) / len(dong) if dong else 1e9
    for c, moi in ung:
        chenh = k["_diem"][c] - k["nll"] + (cj + phat_doi_them if j is not None else 0.0)
        if chenh <= chenh_toi_da and (tot is None or chenh < tot[0]):
            tot = (chenh, moi, c)
    return tot


def _doc_theo_rapid(nhi_phan, xam, ct, goc=None):
    """Kết quả dạng giống _doc_theo_cau_truc nhưng dùng bộ đọc dòng RapidOCR + từ điển."""
    trai, phai, khong_ro, chu, co_mt = _doc_dong_rapid(nhi_phan, xam, ct, goc)
    if not trai and not phai:
        return None
    pa = lambda k: [u for u, v in k["top"] if v - k["nll"] <= 0.7][:3] or [k["chat"]]
    if not co_mt or not phai or not trai:
        ds = trai + phai
        cac = [k["chat"] for k in ds]
        r = _ket_qua_rong(chu, " + ".join(cac), 100 * np.mean([min(1.0, k["bien"] / 3) for k in ds]))
        r.update({"cach_doc": "dong_rapid", "cac_chat": cac, "khong_ro": khong_ro, "phuong_an": [pa(k) for k in ds],
                  "cong_dau": bool(ct and ct["cong_dau"]) or chu.lstrip().startswith("+"),
                  "cong_cuoi": bool(ct and ct["cong_cuoi"]) or chu.rstrip().endswith("+") or (co_mt and not phai),
                  "co_mui_ten": bool(co_mt)})
        if co_mt and trai and not phai:
            r["phuong_trinh"] = " + ".join(cac) + " →"
            r["cac_chat"] = []
        return r
    tr_, ph_ = giai_ma_phuong_trinh(trai, phai)
    pt0 = " + ".join(tr_) + " → " + " + ".join(ph_)
    if not (la_pthh(pt0)[0] and can_bang(pt0)):
        bu = _bu_mot_chat(trai, phai, tr_, ph_)
        if bu:
            tr_, ph_, moi = bu
            khong_ro = list(khong_ro) + [moi]
    r = _ket_qua_rong(chu, " + ".join(tr_) + " → " + " + ".join(ph_),
                      100 * np.mean([min(1.0, k["bien"] / 3) for k in trai + phai]))
    r.update({"dieu_kien": _doc_dieu_kien(nhi_phan, ct) if ct and ct["mui_ten"] else "",
              "khong_ro": [k for k in khong_ro if k in tr_ + ph_], "cach_doc": "dong_rapid", "mui_ten": "→",
              "cong_cuoi": bool(ct and ct["cong_cuoi"]) or chu.rstrip().endswith("+"), "co_mui_ten": True})
    return r


def doan_mui_ten(phuong_trinh):
    """Mũi tên bị OCR đọc thành '+' ('2Na + Cl2 + 2NaCl'): thử biến từng dấu '+' thành '→', chọn cách DUY NHẤT
    cho PTHH hợp lệ (ưu tiên cân bằng đúng, rồi cân bằng được). Trả về PTHH mới hoặc None."""
    chat = [c.strip() for c in phuong_trinh.split("+")]
    if "→" in phuong_trinh or "=" in phuong_trinh or len(chat) < 3 or not all(chat):
        return None
    ung = []
    for i in range(1, len(chat)):
        pt = " + ".join(chat[:i]) + " → " + " + ".join(chat[i:])
        if la_pthh(pt)[0]:
            ung.append(((kiem_tra_can_bang(pt) is True, can_bang(pt) is not None), pt))
    if not ung:
        return None
    tot = max(d for d, _ in ung)
    cac_tot = [pt for d, pt in ung if d == tot]
    return cac_tot[0] if len(cac_tot) == 1 else None




def _sua_chi_so_theo_he_so(phuong_trinh):
    """PTHH đã hợp lệ nhưng chưa cân bằng với hệ số đang có (vd: '2NaClO3 → 2NaCl + 3O3' do nhầm 2 thành 3):
    thử đổi 1 chữ số chỉ số dễ nhầm (2<->3, 5<->6, 3<->8) của 1 chất sang chất khác trong CHAT_PHO_BIEN.
    Chỉ nhận khi có DUY NHẤT 1 phương án làm PTHH cân bằng ĐÚNG ngay với hệ số đã viết."""
    hv = _hai_ve(phuong_trinh)
    if hv is None:
        return None
    doi_so = {"3": "28", "2": "3", "5": "6", "6": "5", "8": "3"}
    phuong_an = []
    for v in (0, 1):
        for j, (hs, c) in enumerate(hv[v]):
            for idx, ch in enumerate(c):
                for thay in doi_so.get(ch, ""):
                    moi = c[:idx] + thay + c[idx + 1:]
                    if moi == c or moi not in CHAT_PHO_BIEN:
                        continue
                    ve = [list(hv[0]), list(hv[1])]
                    ve[v][j] = (hs, moi)
                    pt = " → ".join(" + ".join((str(h) if h > 1 else "") + x for h, x in d) for d in ve)
                    if la_pthh(pt)[0] and kiem_tra_can_bang(pt) is True:
                        phuong_an.append((pt, [(c, moi)]))
    return phuong_an[0] if len(phuong_an) == 1 else None


def _co_dang_pthh_chua_ro(r):
    """Chỉ giữ trạng thái pthh_chua_ro khi chuỗi đọc ra thật sự có dấu hiệu chất hoá học,
    tránh khoanh nhầm dòng văn bản tiếng Anh/Việt ở mọi chế độ đọc."""
    pt = (r.get("phuong_trinh") or "").strip()
    if not pt:
        return False
    cac_chat = [c.strip() for c in re.split(r"\s*[+→=]\s*", pt) if c.strip()]
    # PTHH phổ thông hiếm khi có quá 7 chất; dòng văn bản bị băm nhỏ thường sinh ra 8–12 cụm
    if len(cac_chat) < 2 or len(cac_chat) > 7:
        return False
    # Loại nếu có cụm quá dài hoặc chứa từ văn bản (>=3 chữ thường liên tiếp)
    if any(len(c) > 14 or re.search(r"[a-z]{3,}", c) for c in cac_chat):
        return False
    khong_ro = r.get("khong_ro") or []
    # Loại ngay nếu >= 50% số chất bị đánh dấu không rõ
    if len(khong_ro) / len(cac_chat) >= 0.5:
        return False
    so_td = sum(1 for c in cac_chat if _bo_trang_thai(_tach_he_so(c)[1]) in CHAT_PHO_BIEN and not re.match(r"^1[A-Za-z]", c))
    so_hl = sum(1 for c in cac_chat if _hop_le(_tach_he_so(c)[1]) and not re.match(r"^1[A-Za-z]", c))
    return so_td >= 2 or (so_td >= 1 and so_hl / len(cac_chat) >= 0.65)


_GIAI_MA = None
_HE_SO_NHAM = {"7": "21", "2": "73", "3": "85", "8": "36", "5": "6", "6": "5", "4": "1", "9": "4"}
_CHU_NHAM = {"I": "li", "l": "I", "i": "l", "0": "O", "O": "0", "S": "5", "5": "S", "c": "C", "C": "c", "k": "K", "K": "k",
             "3": "2", "2": "3", "8": "3", "5": "6", "6": "5", "a": "2", "n": "2", "s": "2"}


def _ghep_pt(ve):
    return " → ".join(" + ".join((str(h) if h > 1 else "") + c for h, c in v) for v in ve)


def _sua_chu_ngoai_tu_dien(pt):
    """Chất không có trong từ điển nhưng đổi 1 ký tự dễ nhầm (I/l, 0/O, S/5...) thì có: 'SIF4' -> 'SiF4'."""
    hv = _hai_ve(pt)
    if hv is None:
        return None
    sua, doi = [], False
    ve = [list(hv[0]), list(hv[1])]
    for v in (0, 1):
        for j, (hs, c) in enumerate(ve[v]):
            if c in CHAT_PHO_BIEN:
                continue
            ung = {c[:k] + t + c[k + 1:] for k, ch in enumerate(c) for t in _CHU_NHAM.get(ch, "")}
            ung = [u for u in ung if u in CHAT_PHO_BIEN]
            if len(ung) == 1:
                ve[v][j] = (hs, ung[0])
                sua.append((c, ung[0]))
                doi = True
    if not doi:
        return None
    moi = _ghep_pt(ve)
    if not la_pthh(moi)[0] or (kiem_tra_can_bang(pt) is True and kiem_tra_can_bang(moi) is not True):
        return None
    return moi, sua


def _bu_he_so_thieu(pt):
    """PTHH có viết hệ số nhưng thiếu vài hệ số (chữ số nhỏ bị mất khi đọc: '2C2H6 + 7O2 → CO2 + 6H2O').
    Nếu bộ hệ số cân bằng duy nhất KHỚP mọi hệ số đã viết (> 1) thì điền các hệ số còn thiếu."""
    hv = _hai_ve(pt)
    if hv is None or not any(h > 1 for v in hv for h, _ in v):
        return None
    cb = can_bang(pt)
    hv2 = _hai_ve(cb) if cb else None
    if hv2 is None or [len(v) for v in hv] != [len(v) for v in hv2]:
        return None
    them = []
    for v in (0, 1):
        for (h1, c1), (h2, c2) in zip(hv[v], hv2[v]):
            if c1 != c2 or (h1 > 1 and h1 != h2):
                return None
            if h1 == 1 and h2 > 1:
                them.append((c1, f"{h2}{c1}"))
    return (cb, them) if them else None


def _sua_he_so_nham(pt):
    """PTHH hợp lệ nhưng lệch cân bằng ở đúng MỘT hệ số, và chữ số đọc ra hay nhầm với chữ số đúng
    (7~2, 3~8, 5~6...): 'H2 + Cl2 → 7HCl' -> 'H2 + Cl2 → 2HCl'."""
    hv = _hai_ve(pt)
    cb = can_bang(pt)
    if hv is None or not cb:
        return None
    hv2 = _hai_ve(cb)
    if hv2 is None or [len(v) for v in hv] != [len(v) for v in hv2]:
        return None
    khac = [(v, j) for v in (0, 1) for j in range(len(hv[v])) if hv[v][j][0] != hv2[v][j][0]]
    if len(khac) != 1:
        return None
    v, j = khac[0]
    a, b = str(hv[v][j][0]), str(hv2[v][j][0])
    if a != "1" and len(a) == 1 and len(b) == 1 and b in _HE_SO_NHAM.get(a, ""):  # chỉ sửa hệ số ĐÃ VIẾT
        return cb, [(a + hv[v][j][1], b + hv[v][j][1])]
    return None


# cặp (đọc ra, thật) hay gặp ở ảnh chụp sách: chỉ số 2 đọc thành chữ, O thành G, H2 thành Ba ...
_NHAM_CHAT = [("Ba", "H2"), ("Ga", "O2"), ("Gs", "O2"), ("Oa", "O2"), ("Na", "N2"), ("Mn", "N2"), ("Ha", "H2"),
              ("a", "2"), ("n", "2"), ("s", "2"), ("o", "2"), ("y", "2"), ("z", "2"),
              ("1", "3"), ("3", "2"), ("2", "3"), ("8", "3"), ("7", "2"), ("9", "2"), ("4", "2"), ("5", "6"), ("6", "5"),
              ("1", "2"), ("4", "3"), ("I", "l"), ("l", "I"), ("i", "l"), ("C", "O"), ("Y", "H"), ("t", "(")]


def _bien_the_chat(c):
    """Các chất trong từ điển có được bằng 1 lần thay cặp ký tự dễ nhầm."""
    ra = set()
    for a, b in _NHAM_CHAT:
        k = c.find(a)
        while k >= 0:
            moi = c[:k] + b + c[k + len(a):]
            if moi != c and moi in CHAT_PHO_BIEN:
                ra.add(moi)
            k = c.find(a, k + 1)
    return ra


def _sua_theo_nham_can_bang(pt):
    """PTHH hợp lệ nhưng KHÔNG cân bằng với hệ số đã đọc. Thử (ít thay đổi nhất trước):
       bỏ hệ số / bỏ 'chất' rác ở đầu dòng (nhãn a., b), 3. đọc nhầm), thay 1–2 chất bằng biến thể dễ nhầm
       ('BaO'->'H2O', 'SGa'->'SO2', 'Na'->'N2'). Chỉ nhận khi PTHH mới CÂN BẰNG ĐÚNG và là phương án duy nhất."""
    hv = _hai_ve(pt)
    if hv is None or sum(len(v) for v in hv) > 8:
        return None
    goc = [list(hv[0]), list(hv[1])]
    phuong_an = []
    # 1) nhãn đầu dòng (hệ số thừa hoặc 'chất' rác ngắn ở đầu)
    co_so = [(0, goc, [])]
    h0, c0 = goc[0][0]
    if h0 > 1:
        co_so.append((1, [[(1, c0)] + goc[0][1:], goc[1]], [(f"{h0}{c0}", c0)]))
    if h0 >= 10:  # nhãn '9.' dính vào hệ số: '92NaClO3' -> '2NaClO3'
        co_so.append((1, [[(int(str(h0)[1:]), c0)] + goc[0][1:], goc[1]], [(f"{h0}{c0}", f"{str(h0)[1:]}{c0}")]))
    if len(goc[0]) >= 2 and len(c0) <= 2:
        co_so.append((1, [goc[0][1:], goc[1]], [(c0, "")]))
    # 2) thay 1–2 chất bằng biến thể dễ nhầm
    for muc0, g, sua0 in co_so:
        if muc0:
            phuong_an.append((muc0, g, sua0))
        vt = [(v, j) for v in (0, 1) for j in range(len(g[v]))]
        bt = {(v, j): sorted(_bien_the_chat(g[v][j][1])) for v, j in vt}
        for v, j in vt:
            for m in bt[(v, j)]:
                ve = [list(g[0]), list(g[1])]
                ve[v][j] = (ve[v][j][0], m)
                phuong_an.append((muc0 + 1, ve, sua0 + [(g[v][j][1], m)]))
        if muc0:
            continue
        for x in range(len(vt)):
            for y in range(x + 1, len(vt)):
                for m1 in bt[vt[x]]:
                    for m2 in bt[vt[y]]:
                        ve = [list(g[0]), list(g[1])]
                        (v1, j1), (v2, j2) = vt[x], vt[y]
                        ve[v1][j1] = (ve[v1][j1][0], m1)
                        ve[v2][j2] = (ve[v2][j2][0], m2)
                        phuong_an.append((2, ve, [(g[v1][j1][1], m1), (g[v2][j2][1], m2)]))
    dung = {}
    for muc, ve, sua in phuong_an:
        if not ve[0] or not ve[1]:
            continue
        moi = _ghep_pt(ve)
        if la_pthh(moi)[0] and kiem_tra_can_bang(moi) is True:
            dung.setdefault(muc, {})[moi] = sua
    for muc in sorted(dung):
        if len(dung[muc]) == 1:
            moi, sua = next(iter(dung[muc].items()))
            return moi, sua
        return None
    return None


_SUA_CHAT = None


def _sua_tung_chat(pt):
    """Thay chất ngoài từ điển bằng chất gần nhất trong từ điển, chỉ nhận khi PTHH cân bằng được."""
    global _SUA_CHAT
    hv = _hai_ve(pt) if pt and pt.count("→") == 1 else None
    if hv is None:
        return None
    if _SUA_CHAT is None:
        import giai_ma_pthh as _G
        _SUA_CHAT = _G.SuaTheoChat(CHAT_PHO_BIEN, la_pthh, kiem_tra_can_bang, can_bang, _hop_le)
    try:
        return _SUA_CHAT.sua(hv)
    except Exception:
        return None


def _giai_ma_tu_dien(chuoi):
    """Giải mã lại dòng đọc sai bằng từ điển chất + cân bằng nguyên tố (xem giai_ma_pthh.py)."""
    global _GIAI_MA
    if _GIAI_MA is None:
        import giai_ma_pthh as _G
        _GIAI_MA = _G.GiaiMa(CHAT_PHO_BIEN, la_pthh, kiem_tra_can_bang, can_bang, _hop_le, la_chuoi)
    try:
        return _GIAI_MA.giai(chuoi)
    except Exception:
        return None


def _tin_cay_hoa_hoc(r, loai):
    """Độ tin cậy cuối = độ khớp ảnh × hệ số hoá học, để độ tin cậy khớp với khả năng ĐỌC ĐÚNG:
       - tỉ lệ chất có trong từ điển (chất lạ thường là đọc sai): hệ số 0,35 + 0,65·tỉ_lệ²;
       - PTHH cân bằng đúng như viết ×1; cân bằng được ×0,95; không cân bằng được ×0,6; đọc chưa chắc ×0,6.
    Đo trên 150 ảnh viết tay + 150 ảnh chụp sách: nhóm ≥ 80% đúng 89–100%, nhóm 60–80% đúng ~95%."""
    tc = float(r.get("do_tin_cay_anh", r.get("do_tin_cay", 0)))
    r["do_tin_cay_anh"] = round(tc, 1)
    pt = r.get("phuong_trinh") or ""
    hv = _hai_ve(pt) if pt.count("→") == 1 else None
    if hv:
        chat = [c for v in hv for _, c in v]
    else:
        chat = [_tach_he_so(c.strip())[1] for c in re.split(r"[+→]", pt) if c.strip()]
    ti_le = sum(c in CHAT_PHO_BIEN for c in chat) / max(1, len(chat))
    he_so = 0.35 + 0.65 * ti_le ** 2
    if loai == "chuoi":
        pass
    elif loai != "PTHH":
        he_so *= 0.6
    elif kiem_tra_can_bang(pt) is True:
        pass
    elif hv and can_bang(pt) is not None:
        he_so *= 0.95
    else:
        he_so *= 0.6
    return round(min(100.0, tc * he_so), 1)


def _hoan_thien(r, nhi_phan=None):
    """Điền các trường cuối cùng: PTHH (cân bằng, LaTeX…) hoặc phân loại dòng không phải PTHH."""
    r.setdefault("da_sua", [])
    if r["phuong_trinh"].count("→") >= 2 and la_chuoi(r["phuong_trinh"])[0]:
        pt = r["phuong_trinh"]
        r.update({"loai": "PTHH", "van_ban": pt, "phuong_trinh_dep": dinh_dang(pt, "unicode"),
                  "phuong_trinh_html": dinh_dang(pt, "html"), "latex": latex(pt, r.get("dieu_kien", "")),
                  "can_bang": None, "trang_thai": "chuỗi phản ứng", "pt_can_bang": None, "ly_do": "", "chuoi": True})
        r["do_tin_cay"] = _tin_cay_hoa_hoc(r, "chuoi")
        if r.get("khong_ro"):
            r["van_ban"] = pt + "  [không rõ: " + "; ".join(r["khong_ro"]) + "]"
        return r
    ok, ly_do = la_pthh(r["phuong_trinh"])
    if not ok:
        moi = doan_mui_ten(r["phuong_trinh"])
        if moi:  # mũi tên nhỏ / mảnh bị đọc thành '+'
            r["phuong_trinh"] = moi
            r["da_sua"] = r["da_sua"] + [("+", "→ (mũi tên bị đọc thành dấu +)")]
            ok, ly_do = la_pthh(moi)
    if not ok and _hai_ve(r["phuong_trinh"]) is not None:  # vd '3O3 → 2O3' (chỉ số 2 đọc thành 3)
        sn = _sua_theo_nham_can_bang(r["phuong_trinh"])
        if sn:
            r["phuong_trinh"], r["da_sua"] = sn[0], r["da_sua"] + sn[1]
            ok, ly_do = la_pthh(r["phuong_trinh"])
    if not ok:  # vẫn chưa phải PTHH: giải mã lại bằng từ điển chất + bảo toàn nguyên tố
        for nguon in (r["phuong_trinh"], r.get("van_ban_tho") or ""):
            gm = _giai_ma_tu_dien(nguon)
            if gm:
                r["phuong_trinh"] = gm[0]
                r["da_sua"] = r["da_sua"] + [(a, b) for a, b in gm[1]][:6]
                r["giai_ma"] = True
                if r["phuong_trinh"].count("→") >= 2:  # giải mã ra chuỗi phản ứng
                    return _hoan_thien(r, nhi_phan)
                ok, ly_do = la_pthh(r["phuong_trinh"])
                break
    # sửa từng chất theo từ điển (chất ngoài từ điển -> chất gần nhất), chỉ nhận khi PTHH cân bằng được
    if not ok or not all(c in CHAT_PHO_BIEN for v in (_hai_ve(r["phuong_trinh"]) or []) for _, c in v) \
            or (kiem_tra_can_bang(r["phuong_trinh"]) is not True and can_bang(r["phuong_trinh"]) is None):
        st = _sua_tung_chat(r["phuong_trinh"])
        if st:
            r["phuong_trinh"], r["da_sua"] = st[0], r["da_sua"] + st[1]
            ok, ly_do = la_pthh(r["phuong_trinh"])
    if ok:
        sc = _sua_chu_ngoai_tu_dien(r["phuong_trinh"])
        if sc:
            r["phuong_trinh"], r["da_sua"] = sc[0], r["da_sua"] + sc[1]
    if ok and can_bang(r["phuong_trinh"]) is None:
        sua = sua_theo_can_bang(r["phuong_trinh"], r["khong_ro"])
        if sua:
            r["phuong_trinh"], r["da_sua"] = sua
            ok, ly_do = la_pthh(r["phuong_trinh"])
    if ok and kiem_tra_can_bang(r["phuong_trinh"]) is False:
        sua_cs = _sua_chi_so_theo_he_so(r["phuong_trinh"])
        if sua_cs:
            r["phuong_trinh"], ds_cs = sua_cs
            r["da_sua"] = r["da_sua"] + ds_cs
            ok, ly_do = la_pthh(r["phuong_trinh"])
    if ok and kiem_tra_can_bang(r["phuong_trinh"]) is False:
        sh = _sua_he_so_nham(r["phuong_trinh"])
        if sh:
            r["phuong_trinh"], r["da_sua"] = sh[0], r["da_sua"] + sh[1]
    if ok and kiem_tra_can_bang(r["phuong_trinh"]) is False:
        sn = _sua_theo_nham_can_bang(r["phuong_trinh"])
        if sn:
            r["phuong_trinh"], r["da_sua"] = sn[0], r["da_sua"] + sn[1]
    if ok and kiem_tra_can_bang(r["phuong_trinh"]) is False:  # có hệ số mà lệch: thiếu/thừa chỉ số ('P' -> 'P4')
        hv = _hai_ve(r["phuong_trinh"])
        if hv:
            _sua_tung_chat("H2 → H2")  # khởi tạo bộ sửa
            try:
                sc = _SUA_CHAT.sua_can_bang(hv)
            except Exception:
                sc = None
            if sc:
                r["phuong_trinh"], r["da_sua"] = sc[0], r["da_sua"] + sc[1]
    if ok and kiem_tra_can_bang(r["phuong_trinh"]) is False:
        bh = _bu_he_so_thieu(r["phuong_trinh"])
        if bh:
            r["phuong_trinh"], r["da_sua"] = bh[0], r["da_sua"] + bh[1]
    if ok and kiem_tra_can_bang(r["phuong_trinh"]) is False:  # thử giải mã lại cả dòng, chỉ nhận nếu CÂN BẰNG
        gm = _giai_ma_tu_dien(r["phuong_trinh"])
        if gm and kiem_tra_can_bang(gm[0]) is True:
            r["phuong_trinh"], r["da_sua"] = gm[0], r["da_sua"] + gm[1][:6]
    if ok:
        cb = kiem_tra_can_bang(r["phuong_trinh"])
        pt_cb = r["phuong_trinh"] if cb else can_bang(r["phuong_trinh"])
        r.update({
            "loai": "PTHH",
            "van_ban": r["phuong_trinh"],
            "phuong_trinh_dep": dinh_dang(r["phuong_trinh"], "unicode"),
            "phuong_trinh_html": dinh_dang(r["phuong_trinh"], "html"),
            "latex": latex(r["phuong_trinh"], r.get("dieu_kien", "")),
            "can_bang": cb,
            "trang_thai": "đã cân bằng" if cb else "chưa cân bằng",
            "pt_can_bang": pt_cb,
            "ly_do": "",
        })
        r["do_tin_cay"] = _tin_cay_hoa_hoc(r, "PTHH")
        ghi_chu = [f"{a} → đã sửa thành {b} để PTHH cân bằng được" for a, b in r["da_sua"]]
        ghi_chu += [k for k in r["khong_ro"] if k not in {a for a, _ in r["da_sua"]}]
        if ghi_chu:
            r["van_ban"] = r["phuong_trinh"] + "  [không rõ: " + "; ".join(ghi_chu) + "]"
        return r
    # không phải PTHH: đọc lại bằng tiếng Việt (chỉ khi có cài EasyOCR) hoặc dùng text thô của RapidOCR
    anh_vi = r.get("_xam") if r.get("_xam") is not None else nhi_phan
    if CHE_DO_DOC == "doi_chieu" or anh_vi is None or not _co_easyocr():
        vi, tc_vi = r.get("van_ban_tho", ""), float(r.get("do_tin_cay", 0.0))
    else:
        try:
            vi, tc_vi = doc_chu(anh_vi, "vie")
        except Exception:
            vi, tc_vi = r.get("van_ban_tho", ""), float(r.get("do_tin_cay", 0.0))
    cac = r.get("cac_chat") or []
    if len(cac) == 1 and _diem_chat(cac[0]) == 2 and len(vi.split()) <= 2:
        loai, van_ban = "cong_thuc", cac[0]
        ly_do = "Công thức hoá học đơn lẻ, không phải phương trình"
    elif r.get("mui_ten_hinh") and r.get("co_mui_ten") and _co_dang_pthh_chua_ro(r):
        # có mũi tên vẽ thật giữa các cụm chữ VÀ có ít nhất 1 chất hợp lệ/trong từ điển (loại dòng văn bản thường)
        loai, van_ban = "pthh_chua_ro", r["phuong_trinh"] or vi
        ly_do = "Dòng PTHH nhưng đọc chưa chắc chắn (" + ly_do + ") — hãy sửa trong ô nhập"
    elif r.get("co_mui_ten") and "→" in r["phuong_trinh"]:
        loai, van_ban = "khac", vi or r["phuong_trinh"]
        ly_do = "Có mũi tên nhưng chưa đọc được trọn PTHH: " + ly_do
    elif re.search(r"[A-Za-zÀ-ỹ]{3,}", vi) and len(re.findall(r"[a-zà-ỹ]", vi)) >= 0.4 * max(1, len(vi.replace(" ", ""))):
        loai, van_ban = "van_ban", vi
        ly_do = "Dòng chữ / lời giải, không phải phương trình"
    else:
        loai, van_ban = "khac", vi or r["van_ban_tho"]
        ly_do = ly_do or "Không phải phương trình hoá học"
    tc = max(tc_vi, r["do_tin_cay"])
    if loai == "pthh_chua_ro":
        tc = _tin_cay_hoa_hoc(dict(r, do_tin_cay=tc), "pthh_chua_ro")
    if tc < NGUONG_KHONG_RO and van_ban:
        van_ban = f"[không rõ: {van_ban}]"
    r.update({"loai": loai, "van_ban": van_ban, "phuong_trinh_dep": "", "phuong_trinh_html": "",
              "latex": "", "can_bang": None, "trang_thai": "", "pt_can_bang": None, "ly_do": ly_do,
              "do_tin_cay": round(float(tc), 1)})
    return r


# Tuỳ chọn: mô hình YOLO nhận KÝ TỰ hoá học tự huấn luyện (giống ocr.pt của bài biển số).
# Đặt file 'ky_tu_pthh.pt' cạnh app.py. Tên lớp (names) là chính ký tự: 0-9, A-Z, a-z, '(', ')', '+',
# và 'arrow' cho mũi tên, 'up'/'down' cho ↑ ↓ (bị bỏ qua). CHƯA KIỂM THỬ vì chưa có mô hình.
MO_HINH_KY_TU = "ky_tu_pthh.pt"
_YOLO_KT = None


def _yolo_ky_tu():
    global _YOLO_KT
    if _YOLO_KT is None:
        import os
        _YOLO_KT = False
        if os.path.exists(MO_HINH_KY_TU):
            try:
                from ultralytics import YOLO
                _YOLO_KT = YOLO(MO_HINH_KY_TU)
            except Exception as e:
                print("Không nạp được", MO_HINH_KY_TU, e)
    return _YOLO_KT


def _doc_bang_yolo(xam):
    """Giống read_plate(): phát hiện từng ký tự, sắp xếp theo x, ghép chuỗi rồi sửa lỗi."""
    mh = _yolo_ky_tu()
    kq = mh(cv2.cvtColor(xam, cv2.COLOR_GRAY2BGR), verbose=False)[0]
    if len(kq.boxes) == 0:
        return None
    ten = kq.names
    kt = sorted(((float(b.xyxy[0][0] + b.xyxy[0][2]) / 2, ten[int(b.cls)], float(b.conf)) for b in kq.boxes))
    chuoi = "".join({"arrow": " → ", "up": "", "down": ""}.get(c, c) for _, c, _ in kt)
    r = _ket_qua_rong(chuoi, sua_loi_ocr(chuoi), 100 * np.mean([c for _, _, c in kt]))
    r["cach_doc"] = "yolo_ky_tu"
    return r


# ---------------------------------------------------------------------------
# 8d. ĐỌC BẰNG ĐỐI CHIẾU MẪU (template matching) — không dùng AI
# ---------------------------------------------------------------------------
def diem_hoa_hoc(r):
    """Điểm 'kiểm tra hoá học' của một kết quả đọc (so sánh dạng tuple, lớn hơn = tốt hơn):
    (là PTHH hợp lệ, cân bằng được, cân bằng đúng như viết, số chất có trong từ điển, độ tin cậy)."""
    pt = r.get("phuong_trinh", "") or ""
    if pt.count("→") >= 2 and la_chuoi(pt)[0]:  # chuỗi phản ứng hợp lệ: không cân bằng được vì thiếu chất phụ
        chat = [c for c in re.split(r"\s*[+→]\s*", pt) if c.strip()]
        return (1, 1, 1, sum(1 for c in chat if _tach_he_so(c)[1] in CHAT_PHO_BIEN), round(float(r.get("do_tin_cay", 0)), 1))
    ok = la_pthh(pt)[0]
    cb = ok and can_bang(pt) is not None
    dung = ok and kiem_tra_can_bang(pt) is True
    chat = [c for c in re.split(r"\s*[+→=]\s*", pt) if c.strip()]
    trong_td = sum(1 for c in chat if _tach_he_so(c)[1] in CHAT_PHO_BIEN)
    return (int(ok), int(cb), int(dung), trong_td, round(float(r.get("do_tin_cay", 0)), 1))


def _don_vi_ky_tu(nhom):
    """Gộp các nét chồng nhau theo phương ngang (chấm của chữ i, hai nét của chữ viết rời) thành một ký tự."""
    ra = []
    for c in sorted(nhom, key=lambda c: c["x"]):
        if ra:
            u = ra[-1]
            chong = min(u["x1"], c["x"] + c["w"]) - max(u["x0"], c["x"])
            if chong > 0.5 * min(c["w"], u["x1"] - u["x0"]):
                u["ds"].append(c)
                u["x0"], u["x1"] = min(u["x0"], c["x"]), max(u["x1"], c["x"] + c["w"])
                u["y0"], u["y1"] = min(u["y0"], c["y"]), max(u["y1"], c["y"] + c["h"])
                continue
        ra.append({"ds": [c], "x0": c["x"], "x1": c["x"] + c["w"], "y0": c["y"], "y1": c["y"] + c["h"]})
    return ra


def _mat_na_don_vi(ct, u):
    m = np.isin(ct["nhan"][u["y0"]:u["y1"], u["x0"]:u["x1"]], [c["i"] for c in u["ds"]])
    if "cot" in u:  # đơn vị là một phần (theo cột) của khối chữ dính
        a, b = u["cot"]
        m[:, : a - u["x0"]] = False
        m[:, b - u["x0"]:] = False
    return m


def _phan_loai_don_vi(ct, u, tap=None):
    """-> (list ứng viên [(ký tự, điểm, tương quan)], là chỉ số dưới?) cho một ký tự."""
    import doi_chieu_mau as _D
    m = _mat_na_don_vi(ct, u)
    ys = np.nonzero(m.any(axis=1))[0]
    if len(ys) == 0:
        return [], False
    y0, y1 = u["y0"] + ys[0], u["y0"] + ys[-1] + 1
    chi_so = all(_la_chi_so(c, ct["hc"], ct["tren"], ct["day"]) for c in u["ds"]) and "cot" not in u
    cao = max(1.0, ct["day"] - ct["tren"])  # chiều cao chữ hoa
    if chi_so:
        return _D.doi_chieu(m, tap="so", top=6), True
    return _D.doi_chieu(m, tap=tap or "chu_so_ngoac", tren=(ct["day"] - y0) / cao,
                        duoi=(y1 - ct["day"]) / cao, top=4), False


def _tach_chu_dinh(ct, u, ung):
    """Khối quá rộng mà khớp mẫu kém (2 ký tự dính nhau, vd 'H)' của font nghiêng): thử cắt tại các cột ít mực,
    đối chiếu từng nửa; nhận cách cắt khi điểm trung bình hai nửa cao hơn hẳn điểm của cả khối."""
    cao = max(1.0, ct["day"] - ct["tren"])
    w = u["x1"] - u["x0"]
    if w < 0.9 * cao or (ung and ung[0][1] >= 0.65):
        return None
    m = _mat_na_don_vi(ct, u)
    chieu = m.sum(axis=0).astype(float)
    tot = None
    for k in range(int(0.3 * w), int(0.7 * w) + 1):
        if chieu[k] > np.percentile(chieu, 35):
            continue
        tr = dict(u, cot=(u["x0"], u["x0"] + k))
        ph = dict(u, cot=(u["x0"] + k, u["x1"]))
        a, _ = _phan_loai_don_vi(ct, tr)
        b, _ = _phan_loai_don_vi(ct, ph)
        if a and b:
            d = (a[0][1] + b[0][1]) / 2
            if tot is None or d > tot[0]:
                tot = (d, (tr, a), (ph, b))
    if tot and tot[0] > (ung[0][1] if ung else 0) + 0.1:
        return [tot[1], tot[2]]
    return None


def _cat_chu_lien(ct, u, ung):
    """Chữ viết LIỀN nét (vd 'Cl', 'Cu', '2Al' một nét): cắt tại nhiều điểm rồi chọn cách cắt tốt nhất bằng
    QUY HOẠCH ĐỘNG (over-segmentation + DP, không AI):
      1) điểm cắt ứng viên = cực tiểu của phép chiếu dọc (cột ít mực) trong khối;
      2) mỗi đoạn giữa hai điểm cắt (rộng 0.35–1.4 chiều cao chữ) được đối chiếu với bộ mẫu;
      3) chọn dãy đoạn có tổng (điểm − 0.55) lớn nhất; nhận khi tốt hơn hẳn giữ nguyên cả khối.
    Trả về list [(đơn vị con, ứng viên)] hoặc None."""
    cao = max(1.0, ct["day"] - ct["tren"])
    W = u["x1"] - u["x0"]
    if W < 0.9 * cao or (ung and ung[0][1] >= 0.55):  # khớp khá (chữ in nghiêng như H) -> không cắt
        return None
    m = _mat_na_don_vi(ct, u)
    chieu = m.sum(axis=0).astype(float)
    nguong = max(1.0, float(np.percentile(chieu, 30)))
    cat = [k for k in range(max(1, int(0.2 * cao)), W - max(1, int(0.2 * cao)))
           if chieu[k] <= nguong and chieu[k] <= chieu[k - 1] and chieu[k] <= chieu[k + 1]]
    gon = []
    for k in cat:  # gộp các điểm cắt sát nhau, giữ cột ít mực nhất
        if gon and k - gon[-1] < 0.15 * cao:
            if chieu[k] < chieu[gon[-1]]:
                gon[-1] = k
        else:
            gon.append(k)
    if not gon:
        return None
    if len(gon) > 8:
        gon = sorted(sorted(gon, key=lambda k: chieu[k])[:8])
    P = [0] + gon + [W]
    bo_nho = {}

    def doan(i, j):
        if (i, j) not in bo_nho:
            v = dict(u, cot=(u["x0"] + P[i], u["x0"] + P[j]))
            bo_nho[(i, j)] = (v, _phan_loai_don_vi(ct, v)[0])
        return bo_nho[(i, j)]

    tot = [None] * len(P)
    tot[0] = (0.0, [])
    for j in range(1, len(P)):
        for i in range(j):
            if tot[i] is None or not (0.35 * cao <= P[j] - P[i] <= 1.4 * cao):
                continue
            v, uv = doan(i, j)
            if not uv:
                continue
            d = tot[i][0] + uv[0][1] - 0.55
            if tot[j] is None or d > tot[j][0]:
                tot[j] = (d, tot[i][1] + [(v, uv)])
    if tot[-1] is None or len(tot[-1][1]) < 2:
        return None
    giu_nguyen = (ung[0][1] - 0.55) if ung else -1.0
    return tot[-1][1] if tot[-1][0] > giu_nguyen + 0.15 else None


def _doc_cum_doi_chieu(nhi_phan, ct, nhom, tap):
    """Đọc một cụm (vd điều kiện trên mũi tên) bằng đối chiếu mẫu, không xét vị trí."""
    import doi_chieu_mau as _D
    ra = ""
    for u in _don_vi_ky_tu(nhom):
        kq = _D.doi_chieu(_mat_na_don_vi(ct, u), tap=tap, top=1)
        ra += kq[0][0] if kq else ""
    return ra


def _doc_chat_doi_chieu(ct, nhom):
    """Một chất (nhóm nét giữa hai dấu '+') -> (công thức, điểm trung bình, chi tiết từng ký tự).
    Lấy ký tự điểm cao nhất; nếu chuỗi đó không phải công thức trong từ điển thì thử các ứng viên hạng 2-3
    của từng ký tự (tối đa vài trăm tổ hợp) và chọn tổ hợp có trong từ điển / hợp lệ mà điểm giảm ít nhất."""
    import itertools
    ds = []
    for u in _don_vi_ky_tu(nhom):
        ung, chi_so = _phan_loai_don_vi(ct, u)
        tach = None if chi_so else (_tach_chu_dinh(ct, u, ung) or _cat_chu_lien(ct, u, ung))
        if tach:
            ds += [(uu, uu_ung, False) for uu, uu_ung in tach]
        elif ung:
            ds.append((u, ung, chi_so))
    if not ds:
        return "", 0.0, []
    import math
    # math.prod (số nguyên Python, không tràn): np.prod tràn số int64 với chuỗi dài (3^40 thành số âm) -> thử hàng tỉ tổ hợp
    k = 4 if len(ds) <= 6 else (3 if len(ds) <= 14 else 1)  # > 14 ký tự: dòng chữ thường, không phải một chất -> chỉ lấy ứng viên tốt nhất
    while k > 1 and math.prod(min(k, len(x[1])) for x in ds) > 600:
        k -= 1
    tot = None
    for combo in itertools.product(*[x[1][:k] for x in ds]):
        chuoi = "".join(c[0] for c in combo)
        diem = sum(c[1] for c in combo)
        ct_ = _bo_trang_thai(_tach_he_so(chuoi)[1])
        thuong = 1.2 * (ct_ in CHAT_PHO_BIEN) + 0.3 * _hop_le(ct_)
        thuong += 0.1 * (ct_ == chuoi)  # điểm gần bằng nhau: ưu tiên chất không có hệ số ('SO2' hơn '8O2' = 8 × O2)
        if tot is None or diem + thuong > tot[0]:
            tot = (diem + thuong, chuoi, combo)
    _, chuoi, combo = tot
    chi_tiet = [(u, c[0], c[1], cs) for (u, _, cs), c in zip(ds, combo)]
    return chuoi, float(np.mean([c[1] for c in combo])), chi_tiet


# Ký tự mà dấu '+' viết tay hay bị đọc thành (khi '+' đứng sát chữ, bị gộp vào cùng một chất)
_CONG_DOC_NHAM = set("+FAtTfB4Ilm")


@lru_cache(maxsize=50000)
def _sua_mot_chat(chat):
    """Sửa một chất đọc sai bằng từ điển, chỉ nhận khi sửa ÍT. Thử cả cách tách hệ số khác nhau
    ('24l' = hệ số '2' + '4l' -> 'Al'). -> (chất đã sửa, số ký tự đổi) hoặc None."""
    chat = _bo_trang_thai(chat)
    m = re.match(r"\d*", chat)
    so_dau = m.group(0)
    for i in range(len(so_dau), -1, -1):  # ưu tiên cách tách hệ số bình thường
        he_so, than = chat[:i], chat[i:]
        if not than or (he_so and (he_so[0] == "0" or int(he_so) > 20)):  # hệ số PTHH phổ thông <= 20
            continue
        if than in CHAT_PHO_BIEN:
            return chat if i == len(so_dau) else he_so + than, 0
        # Chu H bi tach thanh 2 net (FI, Fl, II, lI, Il) -> ghep lai thanh H neu khop tu dien
        for tach_h in ("FI", "Fl", "II", "lI", "Il", "1I", "I1"):
            if tach_h in than:
                ghep = than.replace(tach_h, "H")
                if ghep in CHAT_PHO_BIEN:
                    return he_so + ghep, 1
        if len(than) < 2:  # 1 ký tự đọc sai thì không đủ căn cứ để sửa
            continue
        # biến thể theo bảng ký tự dễ nhầm (không tự tách hệ số như sua_chat: '4l' phải thử được '4' -> 'A')
        # ứng viên có thể bắt đầu bằng chữ số sinh từ ký tự đọc nhầm ('eC0' -> '2CO': e->2 là hệ số)
        trong_td = []
        if len(than) > 16:  # dài hơn mọi chất trong từ điển: dòng chữ thường, không sửa
            continue
        for n, c in _bien_the_trong_tu_dien(than):
            mc = re.fullmatch(r"(\d{0,2})(.+)", c)
            if mc and mc.group(2) in CHAT_PHO_BIEN and not mc.group(1).startswith("0") \
                    and (not mc.group(1) or int(he_so + mc.group(1)) <= 20):
                trong_td.append((n, c))
        if trong_td:
            c = min(trong_td)[1]
            k = len(re.match(r"\d*", c).group(0))  # phần hệ số sinh từ ký tự nhầm: không tính vào số ký tự đổi
            doi = sum(a != b for a, b in zip(c[k:], than[k:]))
            if doi <= max(1, (len(than) - k) // 3):
                return he_so + c, doi
    return None


def _sua_chat_viet_tay(chat):
    """Sửa chất đọc ra bằng đối chiếu mẫu (luật + từ điển, không AI):
      1) bỏ trạng thái (aq)/(g)/(s)/(l) và ngoặc lẻ thừa ở đầu/cuối;
      2) chất có trong từ điển -> giữ nguyên;
      3) sửa ít ký tự dễ nhầm (A9NO3 -> AgNO3, 4l(OH)3 -> Al(OH)3, 24l -> 2Al, 2FI2O -> 2H2O);
      4) dấu '+' bị đọc thành chữ (Al2O3A3H2O, N2m3H2): bỏ 1 ký tự hay bị nhầm với '+', nếu hai phần còn lại đều
         là chất trong từ điển -> tách thành 2 chất.
    -> list chất (1 hoặc 2 phần tử) hoặc None nếu không sửa được."""
    chat = _bo_trang_thai(chat.strip())
    if chat.startswith("(") and ")" not in chat:
        chat = chat.lstrip("(")
    if chat.endswith(")") and "(" not in chat:
        chat = chat.rstrip(")")
    he_so, than = _tach_he_so(chat)
    if than in CHAT_PHO_BIEN:
        return [chat]
    mot = _sua_mot_chat(chat)
    if mot:
        return [mot[0]]
    tot = None
    for k in range(1, len(chat) - 1):
        if chat[k] not in _CONG_DOC_NHAM:
            continue
        trai, phai = _sua_mot_chat(chat[:k]), _sua_mot_chat(chat[k + 1:])
        if trai and phai and not re.fullmatch(r"\d+", trai[0]):
            doi = trai[1] + phai[1]
            if tot is None or doi < tot[0]:
                tot = (doi, [trai[0], phai[0]])
    return tot[1] if tot else None


def _bo_nhan_dau_dong(ct, nhom):
    """Bỏ nhãn đầu dòng 'a.', 'b.', '5.', '7.', '9.', '10.', 'a)', '1)' khỏi nhóm nét đầu tiên."""
    import doi_chieu_mau as _D
    hc = ct["hc"]
    day = ct["day"]
    u = _don_vi_ky_tu(nhom)
    for k in (1, 2, 3):
        if len(u) <= k:
            break
        khe = u[k]["x0"] - u[k - 1]["x1"]
        rong_nhan = u[k - 1]["x1"] - u[0]["x0"]
        if khe < 0.6 * hc or rong_nhan > 2.2 * hc:
            continue
        # 1) Khoảng trống quá rộng (>= 1.0 * hc) sau 1–3 ký tự đầu -> chắc chắn là nhãn ý (5., 7., 9., a., b.)
        if khe >= 1.0 * hc:
            bo = {c["i"] for x in u[:k] for c in x["ds"]}
            return [c for c in nhom if c["i"] not in bo]
        # 2) Kết thúc bằng dấu chấm nhỏ '.' (vd: a., b., 9.)
        uk = u[k - 1]
        la_cham = (uk["y1"] - uk["y0"] <= 0.35 * hc and uk["x1"] - uk["x0"] <= 0.35 * hc
                   and uk["y0"] >= day - 0.45 * hc)
        if la_cham and k >= 2:
            bo = {c["i"] for x in u[:k] for c in x["ds"]}
            return [c for c in nhom if c["i"] not in bo]
        # 3) Kết thúc bằng ')' hoặc ']' (vd: a), b), 1))
        cuoi = _D.doi_chieu(_mat_na_don_vi(ct, uk), tap=_D.CHU_HOA + _D.CHU_THUONG + _D.CHU_SO + ")]", top=2)
        if any(c in ")]" for c, _, _ in cuoi):
            bo = {c["i"] for x in u[:k] for c in x["ds"]}
            return [c for c in nhom if c["i"] not in bo]
    return nhom


def _doc_doi_chieu(nhi_phan, ct):
    """Đọc một dòng chỉ bằng đối chiếu mẫu. Mũi tên, dấu '+', chỉ số dưới: phân tích hình học (phan_tich_dong).
    Trả về dict kết quả giống các bộ đọc khác (cach_doc = 'doi_chieu') hoặc None."""
    if not ct or not (ct["cac_chat_trai"] or ct["cac_chat_phai"]):
        return None
    if ct["cac_chat_trai"]:  # nhãn 'a)' ở đầu dòng
        ct = dict(ct)
        dau = _bo_nhan_dau_dong(ct, ct["cac_chat_trai"][0])
        ct["cac_chat_trai"] = ([dau] if dau else []) + ct["cac_chat_trai"][1:]
        if ct.get("chuoi") and ct["chuoi"][0]:
            d0 = _bo_nhan_dau_dong(ct, ct["chuoi"][0][0])
            ct["chuoi"] = [([d0] if d0 else []) + ct["chuoi"][0][1:]] + ct["chuoi"][1:]
    ve, diem, chi_tiet, khong_ro = [], [], [], []
    for nhom_ve in (ct["cac_chat_trai"], ct["cac_chat_phai"]):
        cac = []
        for nh in nhom_ve:
            chat, d, ctt = _doc_chat_doi_chieu(ct, nh)
            if not chat:
                continue
            cac_sua = _sua_chat_viet_tay(chat) or [_bo_trang_thai(chat)]  # sửa theo từ điển chất; có thể tách thành 2 chất
            for chat in cac_sua:
                cac.append(chat)
                diem.append(d)
                if d < 0.45 or not _hop_le(_tach_he_so(chat)[1]):
                    khong_ro.append(chat)
            chi_tiet += ctt
        ve.append(cac)
    if not ve[0] and not ve[1]:
        return None
    tin_cay = 100 * float(np.clip(np.mean(diem), 0, 1)) if diem else 0.0
    if ct.get("chuoi"):  # chuỗi phản ứng: đọc từng đoạn giữa các mũi tên
        doan, diem2 = [], []
        for nhom_doan in ct["chuoi"]:
            cac = []
            for nh in nhom_doan:
                chat, d, _ = _doc_chat_doi_chieu(ct, nh)
                if chat:
                    cac.append(chat)
                    diem2.append(d)
            doan.append(" + ".join(sua_chat(c) for c in cac))  # sửa theo từ điển chất (vd 'H2sO4l' -> 'H2SO4')
        pt = " → ".join(doan)
        if la_chuoi(pt)[0]:
            r = _ket_qua_rong(pt, pt, 100 * float(np.clip(np.mean(diem2), 0, 1)) if diem2 else 0.0)
            r.update({"cac_chat": [], "co_mui_ten": True, "mui_ten": "→", "cach_doc": "doi_chieu", "khong_ro": khong_ro,
                      "chuoi": True})
            return r
    if ct["mui_ten"] is None:
        r = _ket_qua_rong(" + ".join(ve[0]), " + ".join(ve[0]), tin_cay)
        r.update({"cac_chat": ve[0], "co_mui_ten": False, "cong_dau": ct["cong_dau"], "cong_cuoi": ct["cong_cuoi"]})
    else:
        pt = " + ".join(ve[0]) + " → " + " + ".join(ve[1])
        r = _ket_qua_rong(pt, pt.strip(), tin_cay)
        dk = ""
        if ct["dieu_kien"]:
            mt = ct["mui_ten"]
            tren = [c for c in ct["dieu_kien"] if c["y"] + c["h"] <= mt["y"] + mt["h"] / 2]
            duoi = [c for c in ct["dieu_kien"] if c not in tren]
            dk = ", ".join(_chuan_dieu_kien(_doc_cum_doi_chieu(nhi_phan, ct, nh, "t°xcp,0123456789"))
                           for nh in (tren, duoi) if nh and sum(c["a"] for c in nh) >= 12)
        r.update({"cac_chat": [], "co_mui_ten": True, "mui_ten": "→", "dieu_kien": dk,
                  "cong_cuoi": ct["cong_cuoi"] or not ve[1]})
        if not ve[1]:
            r["phuong_trinh"] = " + ".join(ve[0]) + " →"
    r.update({"cach_doc": "doi_chieu", "khong_ro": khong_ro})
    return r


def hinh_doi_chieu(nhi_phan):
    """Ảnh minh hoạ cho báo cáo: khung từng ký tự + ký tự đối chiếu được + điểm; mũi tên đỏ, dấu '+' xanh lá.
    Khung xanh dương: điểm >= 0.6 (chắc chắn), khung cam: điểm thấp."""
    ct = phan_tich_dong(nhi_phan, can_mui_ten=False)
    t = max(1.0, 60.0 / max(1, nhi_phan.shape[0]))
    anh = cv2.cvtColor(cv2.resize(nhi_phan, None, fx=t, fy=t, interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
    anh = cv2.copyMakeBorder(anh, 0, 34, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    if not ct:
        return anh
    q = lambda v: int(round(v * t))  # noqa: E731
    if ct["mui_ten"]:
        m = ct["mui_ten"]
        cv2.rectangle(anh, (q(m["x"]), q(m["y"])), (q(m["x"] + m["w"]), q(m["y"] + m["h"])), (0, 0, 220), 1)
    for c in ct["cong"]:
        cv2.rectangle(anh, (q(c["x"]), q(c["y"])), (q(c["x"] + c["w"]), q(c["y"] + c["h"])), (0, 160, 0), 1)
    H = anh.shape[0]
    for nh in ct["cac_chat_trai"] + ct["cac_chat_phai"]:
        for u, ch, d, cs in _doc_chat_doi_chieu(ct, nh)[2]:
            mau = (200, 90, 0) if d >= 0.6 else (0, 140, 230)
            x0, x1 = u.get("cot", (u["x0"], u["x1"]))
            cv2.rectangle(anh, (q(x0), q(u["y0"])), (q(x1), q(u["y1"])), mau, 1)
            cv2.putText(anh, ch, (q(x0), H - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, mau, 1, cv2.LINE_AA)
            cv2.putText(anh, f"{d:.2f}"[1:] if 0 <= d < 1 else f"{d:.1f}", (q(x0), H - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.32, (90, 90, 90), 1, cv2.LINE_AA)
    return anh


def _doc_doi_chieu_2_bo(nhi_phan, ct):
    """Bộ mẫu 'tu_dong': đọc dòng bằng mẫu chữ in, và bằng mẫu chữ in + viết tay (nếu có thư mục mau_viet_tay/);
    giữ kết quả có diem_hoa_hoc cao hơn (đúng hoá học trước, độ tin cậy sau). Bộ mẫu khác: đọc một lần."""
    import doi_chieu_mau as _D
    if _D.CHE_DO_MAU != "tu_dong" or not _os.path.exists(_os.path.join(_D.THU_MUC_MAU_TAY, "mau.json")):
        if _D.CHE_DO_MAU == "tu_dong":
            _D.CHE_DO_MAU = "in"
            try:
                return _doc_doi_chieu(nhi_phan, ct)
            finally:
                _D.CHE_DO_MAU = "tu_dong"
        return _doc_doi_chieu(nhi_phan, ct)
    kq = []
    for bo in ("in", "ca_hai"):
        _D.CHE_DO_MAU = bo
        try:
            r = _doc_doi_chieu(nhi_phan, ct)
        finally:
            _D.CHE_DO_MAU = "tu_dong"
        if r is not None:
            r["bo_mau"] = bo
            kq.append(r)
    if not kq:
        return None
    r_in = next((r for r in kq if r["bo_mau"] == "in"), None)
    r_tay = next((r for r in kq if r["bo_mau"] == "ca_hai"), None)
    if r_in is None or r_tay is None:
        return kq[0]
    # chỉ lấy kết quả của bộ mẫu viết tay khi TỐT HƠN HẲN về hoá học (hợp lệ / cân bằng được / đã cân bằng):
    # dòng chữ in đọc bằng mẫu viết tay hay "ra" một PTHH trông hợp lệ nhưng sai
    return r_tay if diem_hoa_hoc(r_tay)[:4] > diem_hoa_hoc(r_in)[:4] else r_in


_OCR_LOI = None  # lỗi OCR lần đầu (thiếu easyocr / rapidocr, hết bộ nhớ...) -> các dòng sau đọc thẳng bằng đối chiếu mẫu


_CO_EASYOCR = None
_CO_TORCH = None


def _co_easyocr():
    global _CO_EASYOCR
    if _CO_EASYOCR is None:
        try:
            import easyocr  # noqa: F401
            _CO_EASYOCR = True
        except ImportError:
            _CO_EASYOCR = False
    return _CO_EASYOCR


def _co_torch():
    global _CO_TORCH
    if _CO_TORCH is None:
        try:
            import torch  # noqa: F401
            _CO_TORCH = True
        except ImportError:
            _CO_TORCH = False
    return _CO_TORCH


def nhan_dien_dong(nhi_phan, ngon_ngu="eng", hoan_thien=True, xam=None, goc=None, loai_anh=None):
    """Như _nhan_dien_dong, nhưng nếu OCR lỗi ở một dòng thì chỉ fallback dòng đó sang đối chiếu mẫu.
    Chỉ gán _OCR_LOI khi cả RapidOCR lẫn EasyOCR đều không khả dụng."""
    global _OCR_LOI
    cd = che_do_hien_tai()
    if cd != "doi_chieu" and _OCR_LOI is None:
        try:
            return _nhan_dien_dong(nhi_phan, ngon_ngu, hoan_thien, xam, goc, loai_anh=loai_anh)
        except ImportError as e:
            if not _rapid() and not _co_easyocr():
                _OCR_LOI = f"{type(e).__name__}: {e}"
                print("Không có bộ OCR nào, chuyển sang đối chiếu mẫu:", _OCR_LOI)
            else:
                print("Thiếu thư viện OCR phụ trên dòng này, dùng đối chiếu mẫu:", e)
                cu = getattr(_LUONG_LOCAL, "che_do", None)
                dat_che_do_luong("doi_chieu")
                try:
                    return _nhan_dien_dong(nhi_phan, ngon_ngu, hoan_thien, xam, goc, loai_anh=loai_anh)
                finally:
                    if cu is None:
                        xoa_che_do_luong()
                    else:
                        dat_che_do_luong(cu)
        except Exception as e:  # noqa: BLE001  lỗi riêng dòng này: không tắt OCR toàn server
            print("Lỗi khi đọc dòng bằng OCR, đọc lại bằng đối chiếu mẫu:", type(e).__name__, e)
            cu = getattr(_LUONG_LOCAL, "che_do", None)
            dat_che_do_luong("doi_chieu")
            try:
                return _nhan_dien_dong(nhi_phan, ngon_ngu, hoan_thien, xam, goc, loai_anh=loai_anh)
            finally:
                if cu is None:
                    xoa_che_do_luong()
                else:
                    dat_che_do_luong(cu)
    if cd == "doi_chieu":
        return _nhan_dien_dong(nhi_phan, ngon_ngu, hoan_thien, xam, goc, loai_anh=loai_anh)
    cu = getattr(_LUONG_LOCAL, "che_do", None)
    dat_che_do_luong("doi_chieu")
    try:
        r = _nhan_dien_dong(nhi_phan, ngon_ngu, hoan_thien, xam, goc, loai_anh=loai_anh)
    finally:
        if cu is None:
            xoa_che_do_luong()
        else:
            dat_che_do_luong(cu)
    r["canh_bao"] = "Không chạy được OCR (" + (_OCR_LOI or "") + ") — dòng này đọc bằng đối chiếu mẫu. Cài thư viện: pip install rapidocr_onnxruntime"
    return r


def _la_dong_van_ban_ro(r):
    if not r:
        return False
    tho = r.get("van_ban_tho") or ""
    return (
        r.get("do_tin_cay", 0) >= 85
        and not r.get("co_mui_ten")
        and "+" not in tho
        and "=" not in tho
        and len(re.findall(r"[a-z]{3,}", tho)) >= 2
    )


def _nhan_dien_dong(nhi_phan, ngon_ngu="eng", hoan_thien=True, xam=None, goc=None, loai_anh=None):
    """Nhận diện một dòng trắng đen. Trả về dict đầy đủ cho Web:

    loai           : 'PTHH' | 'cong_thuc' (công thức đơn lẻ) | 'van_ban' | 'khac' | 'noi_tiep' (phần tràn dòng)
    van_ban        : nội dung đọc được để hiển thị (tiếng Việt nếu là dòng chữ)
    phuong_trinh   : chữ thuần, vd '2H2 + O2 → 2H2O'
    phuong_trinh_dep / phuong_trinh_html / latex
    dieu_kien      : điều kiện ghi trên/dưới mũi tên (vd 't°')
    can_bang       : True/False/None ; trang_thai: 'đã cân bằng' | 'chưa cân bằng'
    pt_can_bang    : PTHH với hệ số tối giản (nếu tìm được)
    khong_ro       : các cụm OCR không chắc chắn
    """
    cd = che_do_hien_tai()
    ct = phan_tich_dong(nhi_phan, can_mui_ten=False)
    if cd == "doi_chieu":
        r_dc = _doc_doi_chieu_2_bo(nhi_phan, ct) if ct else None
        r = r_dc or _ket_qua_rong("", "", 0.0)
        r.update({"_nhi_phan": nhi_phan, "_xam": xam, "mui_ten_hinh": bool(ct and ct.get("mui_ten")), "cach_doc": "doi_chieu"})
        r["ung_vien"] = [("doi_chieu", r["phuong_trinh"], diem_hoa_hoc(r))]
        return _hoan_thien(r, nhi_phan) if hoan_thien else r

    ung_vien_obj = []
    if xam is not None and _yolo_ky_tu():
        r0 = _doc_bang_yolo(xam)
        if r0 is not None and la_pthh(r0["phuong_trinh"])[0]:
            ung_vien_obj.append(r0)

    la_van_ban_ro = False
    if cd == "vlm":
        r_vl = _doc_bang_glm_ocr(xam, goc) if _glm_co_san() else _doc_bang_vlm(xam, goc)
        if r_vl is not None:
            ung_vien_obj.append(r_vl)

    elif cd == "cong_thuc":
        r_lx = _doc_bang_latex_ocr(xam, goc)
        if r_lx is not None:
            ung_vien_obj.append(r_lx)

    elif cd == "viet_tay":
        r_vt = _doc_bang_glm_ocr(xam, goc) if _glm_co_san() else (_doc_bang_vlm(xam, goc) if _vlm_san_sang() else _doc_bang_trocr(xam, goc))
        if r_vt is not None:
            ung_vien_obj.append(r_vt)

    elif cd == "ocr":
        r_rp = _doc_dong_rapid_truc_tiep(xam, goc) if (xam is not None or goc is not None) else None
        if r_rp is not None:
            ung_vien_obj.append(r_rp)

    else:  # ket_hop: RapidOCR + Rapid-LaTeX-OCR + (GLM-OCR / VLM Ollama / TrOCR khi chưa ra PTHH cân bằng được)
        r_rp = _doc_dong_rapid_truc_tiep(xam, goc) if (xam is not None or goc is not None) else None
        if r_rp is not None:
            ung_vien_obj.append(r_rp)
        if _la_dong_van_ban_ro(r_rp):
            la_van_ban_ro = True
        else:
            if loai_anh != "viet_tay" and not any(diem_hoa_hoc(u)[:2] == (1, 1) for u in ung_vien_obj):
                r_lx = _doc_bang_latex_ocr(xam, goc, nhieu_anh=False)
                if r_lx is not None:
                    ung_vien_obj.append(r_lx)
            if loai_anh != "danh_may" and not any(diem_hoa_hoc(u)[:2] == (1, 1) for u in ung_vien_obj):
                if _glm_co_san():
                    r_gl = _doc_bang_glm_ocr(xam, goc)
                    if r_gl is not None:
                        ung_vien_obj.append(r_gl)
                elif _vlm_san_sang():
                    r_vl = _doc_bang_vlm(xam, goc)
                    if r_vl is not None:
                        ung_vien_obj.append(r_vl)
                else:
                    r_tr = _doc_bang_trocr(xam, goc)
                    if r_tr is not None:
                        ung_vien_obj.append(r_tr)

    if ung_vien_obj:
        r = max(ung_vien_obj, key=lambda u: (diem_hoa_hoc(u), u.get("do_tin_cay", 0.0)))
    else:
        r = _ket_qua_rong("", "", 0.0)

    # Trong chế độ ket_hop, dùng So khớp ký tự (doi_chieu_mau) làm dự phòng khi mọi mô hình AI đều không ra PTHH hợp lệ
    ung_vien = [(u.get("cach_doc", "ocr"), u["phuong_trinh"], diem_hoa_hoc(u)) for u in ung_vien_obj]
    if cd == "ket_hop" and not la_van_ban_ro and ct and not la_pthh(r["phuong_trinh"])[0]:
        r_dc = _doc_doi_chieu_2_bo(nhi_phan, ct)
        if r_dc is not None:
            ung_vien.append(("doi_chieu", r_dc["phuong_trinh"], diem_hoa_hoc(r_dc)))
            if diem_hoa_hoc(r_dc) > diem_hoa_hoc(r):
                r = r_dc
    if not ung_vien:
        ung_vien = [(r.get("cach_doc", "ocr"), r["phuong_trinh"], diem_hoa_hoc(r))]
    r["ung_vien"] = ung_vien
    r["_nhi_phan"] = nhi_phan
    r["_xam"] = xam
    r["mui_ten_hinh"] = bool(ct and ct.get("mui_ten"))
    return _hoan_thien(r, nhi_phan) if hoan_thien else r


def ghep_dong_noi_tiep(cac_dong, cac_box, rong):
    """PTHH viết tràn sang dòng dưới (dòng dưới thụt vào bên phải và/hoặc bắt đầu bằng '+'):
    ghép phần nối tiếp vào PTHH dòng trên nếu kết quả là PTHH hợp lệ. Dòng ghi chú (vd 'vàng', 'đỏ nâu')
    nằm giữa thì bỏ qua. Sửa tại chỗ: dòng được ghép đổi loai = 'noi_tiep'."""
    n = len(cac_dong)
    for i in range(n):
        r = cac_dong[i]
        if r.get("loai") == "noi_tiep" or not r.get("co_mui_ten"):
            continue
        for j in range(i + 1, min(n, i + 3)):
            q = cac_dong[j]
            if q.get("co_mui_ten") and q.get("loai") in ("PTHH", "pthh_chua_ro"):
                break  # gặp PTHH mới
            if not q.get("cac_chat"):
                continue
            thut_vao = cac_box[j][0] >= cac_box[i][0] + 0.15 * rong
            if not (thut_vao or q.get("cong_dau")):
                continue
            if not (r.get("cong_cuoi") or q.get("cong_dau") or r.get("loai") != "PTHH"):
                continue
            goc = re.sub(r"\s*\+\s*$", "", r["phuong_trinh"])
            moi = goc + (" + " if not goc.endswith("→") else " ") + " + ".join(q["cac_chat"])
            if la_pthh(moi)[0]:
                r["phuong_trinh"] = moi
                r["khong_ro"] = r.get("khong_ro", []) + q.get("khong_ro", [])
                r["van_ban_tho"] = r.get("van_ban_tho", "") + " / " + q.get("van_ban_tho", "")
                r["da_sua"] = []
                _hoan_thien(r, r.get("_nhi_phan"))
                r["noi_tiep"] = j
                q.update({"loai": "noi_tiep", "van_ban": q.get("phuong_trinh", ""), "ly_do": f"Phần nối tiếp của dòng {i + 1}",
                          "phuong_trinh_dep": "", "phuong_trinh_html": "", "latex": "", "can_bang": None,
                          "trang_thai": "", "pt_can_bang": None, "noi_tiep_cua": i})
                break
    return cac_dong


# giữ tên hàm cũ để code cũ vẫn chạy
def _ket_qua_dong(nhi_phan_dong, ngon_ngu="eng"):
    return nhan_dien_dong(nhi_phan_dong, ngon_ngu)


def xu_ly_B(anh_bgr, cach_sac="unsharp", ngon_ngu="eng"):
    nhi_phan, cac_buoc = tien_xu_ly(anh_bgr, cach_sac)
    return nhan_dien_dong(nhi_phan, ngon_ngu), cac_buoc


def anh_sang_base64(anh):
    """Ảnh numpy -> chuỗi base64 PNG, tiện cho Web (<img src="data:image/png;base64,...">)."""
    ok, buf = cv2.imencode(".png", anh)
    return base64.b64encode(buf.tobytes()).decode("ascii")


# ---------------------------------------------------------------------------
# 10. CHẠY TRỌN LUỒNG A + B
# ---------------------------------------------------------------------------


def thu_nho(anh, canh_max=1600):
    """Ảnh điện thoại rất lớn (4000 px) làm Canny/Hough chậm: thu về tối đa canh_max px."""
    h, w = anh.shape[:2]
    t = canh_max / max(h, w)
    return cv2.resize(anh, None, fx=t, fy=t, interpolation=cv2.INTER_AREA) if t < 1 else anh


def phong_to_anh_nho(anh, canh_toi_thieu=900):
    """Ảnh nhỏ cắt sát chữ (ảnh chụp màn hình, ảnh render một dòng PTHH, ~300x40 px): thêm viền màu nền
    để chữ không chạm mép ảnh. (Đã thử phóng to thêm: kết quả KÉM đi — bộ đọc chữ quen cỡ chữ gốc.)"""
    h, w = anh.shape[:2]
    if max(h, w) >= canh_toi_thieu:
        return anh
    vien = max(8, int(0.25 * min(h, w)))
    vien_anh = np.concatenate([anh[0], anh[-1], anh[:, 0], anh[:, -1]]).reshape(-1, anh.shape[2] if anh.ndim == 3 else 1)
    mau = [int(v) for v in np.median(vien_anh, axis=0)]
    return cv2.copyMakeBorder(anh, vien, vien, vien, vien, cv2.BORDER_CONSTANT, value=mau)


def phong_to_chu_nho(anh, cao_muc_tieu=30.0, cao_toi_thieu=16.0):
    """Ảnh chụp cả trang nhưng nhỏ (vd 400x500 px) -> chữ chỉ cao ~10 px, lọc xong nét chữ dính thành cục.
    Đo chiều cao chữ; nhỏ hơn cao_toi_thieu thì phóng to để chữ cao ~cao_muc_tieu (tối đa x3).
    Ảnh chữ đã đủ to (kể cả ảnh render một dòng) giữ nguyên — phóng to ảnh đó làm kết quả kém đi."""
    xam = cv2.cvtColor(anh, cv2.COLOR_BGR2GRAY) if anh.ndim == 3 else anh
    K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    bh = cv2.subtract(cv2.morphologyEx(xam, cv2.MORPH_CLOSE, K), xam)
    _, nb = cv2.threshold(bh, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    tp, _ = _thanh_phan(255 - nb)
    tp = [c for c in tp if c["h"] >= 4]
    if len(tp) < 15:
        return anh
    hc = _chieu_cao_chu(tp)
    if not (4 <= hc < cao_toi_thieu):
        return anh
    t = min(3.0, cao_muc_tieu / hc, 2000 / max(anh.shape[:2]))
    return cv2.resize(anh, None, fx=t, fy=t, interpolation=cv2.INTER_CUBIC) if t > 1.2 else anh


def tach_dong(nhi_phan, le=6):
    """Tách các dòng chữ bằng phép chiếu ngang. Trả về list (y0, y1) của từng dòng."""
    inv = nhi_phan < 128
    h, w = inv.shape
    co_muc = inv.sum(axis=1) > max(1, 0.002 * w)
    khe = max(8, int(0.012 * h))  # khoảng trống nhỏ hơn khe vẫn tính cùng một dòng (chỉ số dưới, điều kiện...)
    dong, bd, trong = [], None, 0
    for y in range(h):
        if co_muc[y]:
            if bd is None:
                bd = y
            trong = 0
        elif bd is not None:
            trong += 1
            if trong > khe:
                dong.append((bd, y - trong))
                bd, trong = None, 0
    if bd is not None:
        dong.append((bd, h - 1 - trong))
    cao_nhat = max([b - a for a, b in dong], default=0)
    dong = [(a, b) for a, b in dong if b - a >= max(12, 0.25 * cao_nhat)]
    # dòng quá cao (các dòng viết sát nhau, ghi chú chen giữa nối liền chúng): cắt tại điểm trũng của phép chiếu
    if dong:
        tv = float(np.median([b - a for a, b in dong]))
        tp_, _ = _thanh_phan(nhi_phan)
        hc_ = _chieu_cao_chu(tp_) if tp_ else 0
        if hc_ >= 8:  # ước lượng chiều cao một dòng từ chiều cao chữ (khi ít dòng, trung vị không tin được)
            tv = min(tv, 2.6 * hc_)
        chieu = np.convolve(inv.sum(axis=1).astype(float), np.ones(5) / 5, mode="same")
        moi = []
        for a, b in dong:
            if b - a <= 1.7 * tv:
                moi.append((a, b))
                continue
            cat, y = [a], a + int(0.6 * tv)
            while y < b - 0.6 * tv:
                vung = chieu[y : int(min(b - 0.5 * tv, y + 0.8 * tv)) + 1]
                if len(vung) == 0:
                    break
                k = y + int(np.argmin(vung))
                if chieu[k] < 0.5 * np.percentile(chieu[a : b + 1], 90):
                    cat.append(k)
                    y = k + int(0.6 * tv)
                else:
                    y += max(1, int(0.3 * tv))
            cat.append(b)
            moi += [(c0, c1) for c0, c1 in zip(cat[:-1], cat[1:]) if c1 - c0 >= 0.35 * tv]
        dong = moi
        if hc_ >= 8:  # tách tiếp các khối còn cao bằng mật độ TÂM nét chữ (nét móc dưới/nét cao không nối các dòng)
            dong = [d for a, b in dong for d in _tach_khoi_theo_tam(nhi_phan, a, b, hc_, tp_)]
    if len(dong) >= 2:
        tv_h = float(np.median([b - a for a, b in dong]))
        dong = [(a, b) for a, b in dong if not ((a <= 2 or b >= h - 3) and (b - a) < 0.6 * tv_h)]
    return [(max(0, a - le), min(h - 1, b + le)) for a, b in dong]


def _tach_khoi_theo_tam(nhi_phan, a, b, hc, tp):
    """Tách một khối cao (nhiều dòng viết sát nhau) thành từng dòng.

    Mỗi nét chữ (thành phần liên thông cỡ một chữ) góp một "đỉnh" Gauss tại TÂM của nó, nặng theo bề rộng.
    Các dòng = các đỉnh của đường mật độ tâm cách nhau >= 1.1 chiều cao chữ (chỉ số dưới chỉ lệch ~0.5 hc nên
    không tạo đỉnh riêng). Cắt tại chỗ ít mực nhất giữa hai đỉnh liền nhau. Khối thấp hơn 2.2 hc giữ nguyên.
    """
    if b - a < 2.2 * hc:
        return [(a, b)]
    n = b - a + 1
    mat_do = np.zeros(n)
    ys = np.arange(n)
    sg = 0.25 * hc
    for c in tp:
        cy = c["y"] + c["h"] / 2 - a
        if 0 <= cy < n and 0.35 * hc <= c["h"] <= 2.2 * hc and c["a"] >= 15:
            mat_do += min(c["w"], 3 * hc) * np.exp(-0.5 * ((ys - cy) / sg) ** 2)
    if mat_do.max() <= 0:
        return [(a, b)]
    dinh = []
    for y in np.argsort(-mat_do):  # đỉnh lớn trước, bỏ đỉnh quá gần đỉnh đã chọn
        if mat_do[y] < 0.22 * mat_do.max():
            break
        if all(abs(int(y) - d) >= 1.1 * hc for d in dinh):
            dinh.append(int(y))
    dinh.sort()
    if len(dinh) < 2:
        return [(a, b)]
    muc = (nhi_phan[a : b + 1] < 128).sum(axis=1).astype(float)
    muc = np.convolve(muc, np.ones(3) / 3, mode="same")
    cat = [0]
    for p, q in zip(dinh[:-1], dinh[1:]):
        lo, hi = p + int(0.35 * hc), q - int(0.35 * hc)
        if hi <= lo:
            lo, hi = p + 1, q
        # chỗ ít mực + ít tâm nét nhất giữa hai đỉnh
        diem = muc[lo:hi] / (muc.max() + 1e-6) + mat_do[lo:hi] / mat_do.max()
        cat.append(lo + int(np.argmin(diem)))
    cat.append(n - 1)
    return [(a + c0, a + c1) for c0, c1 in zip(cat[:-1], cat[1:]) if c1 - c0 >= 0.5 * hc]


def xu_ly_A(anh_bgr):
    """Chỉ phần A: thu nhỏ -> nắn thẳng -> xoay thẳng chữ. Trả về (anh_thang, goc, cac_buoc_A)."""
    cac_buoc = {}
    anh = thu_nho(anh_bgr)
    if KHU_NHOE:  # phát hiện & khử nhoè (Wiener) TRƯỚC khi phóng to: phóng to làm vệt nhoè dài thêm
        import khu_nhoe as _KN
        sach, tt = _KN.khu_nhoe(anh)
        if tt["nhoe"]:
            cac_buoc["0. Ảnh gốc (bị nhoè)"] = anh
            mo_ta = (f"nhoè σ≈{tt.get('sigma_psf')}" if tt["kieu"] == "gauss"
                     else f"rung tay {tt['L']} px, góc {tt['goc']:.0f}°")
            cac_buoc[f"A0. Khử nhoè bằng lọc Wiener ({mo_ta})"] = sach
            anh = sach
    anh = phong_to_chu_nho(phong_to_anh_nho(anh))
    cac_buoc["0. Ảnh gốc"] = anh
    nan = nan_thang_anh(anh)
    cac_buoc["A1. Nắn thẳng tờ giấy"] = nan
    sua, goc, chu = sua_goc_nghieng(nan)
    cac_buoc["A2. Điểm chữ tìm được (cho Hough)"] = (chu.astype(np.uint8) * 255)
    # đo lại chỉ trên NÉT CHỮ (đã xoá dòng kẻ): dòng kẻ cong / lượn sóng làm phép đo trên làm lệch về 0°
    them = goc_nghieng_chu(sua)
    if abs(them) >= 0.5:
        h, w = sua.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), -them, 1)
        sua = cv2.warpAffine(sua, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
        goc += them
    cac_buoc[f"A3. Xoay thẳng hàng chữ (lệch {goc:+.2f}°)"] = sua
    return sua, goc, cac_buoc


def goc_nghieng_chu(anh, toi_da=6.0):
    """Góc nghiêng hàng chữ đo bằng phép chiếu (bỏ phiếu Hough) trên ảnh trắng đen ĐÃ XOÁ dòng kẻ / ô li."""
    nb = tien_xu_ly(anh)[0]
    h, w = nb.shape
    le = max(4, int(0.03 * min(h, w)))
    chu = nb < 128
    chu[:le], chu[-le:], chu[:, :le], chu[:, -le:] = False, False, False, False
    y, x = np.nonzero(chu)
    if len(x) < 200:
        return 0.0
    if len(x) > 60000:  # đủ điểm để ước lượng, chạy nhanh hơn
        chon = np.random.default_rng(0).choice(len(x), 60000, replace=False)
        x, y = x[chon], y[chon]
    cac_goc = np.arange(90 - toi_da, 90 + toi_da + 0.01, 0.25)
    diem = []
    for t in np.deg2rad(cac_goc):
        rho = np.round(x * np.cos(t) + y * np.sin(t)).astype(int)
        diem.append(np.sum(np.bincount(rho - rho.min()).astype(float) ** 2))
    return float(90 - cac_goc[int(np.argmax(diem))])


# Tuỳ chọn: nếu có mô hình YOLO tự huấn luyện để khoanh dòng PTHH (giống best.pt của bài biển số)
# thì đặt file vào cạnh app.py với tên dưới đây — phat_hien_vung sẽ dùng nó thay cho phép chiếu ngang.
MO_HINH_DONG = "dong_pthh.pt"
_YOLO_DONG = None


def _yolo_dong():
    global _YOLO_DONG
    if _YOLO_DONG is None:
        import os
        _YOLO_DONG = False
        if os.path.exists(MO_HINH_DONG):
            try:
                from ultralytics import YOLO
                _YOLO_DONG = YOLO(MO_HINH_DONG)
            except Exception as e:
                print("Không nạp được", MO_HINH_DONG, e)
    return _YOLO_DONG


_BO_NHO_TRANG = OrderedDict()  # ảnh trắng đen của cả trang, khỏi tính lại mỗi lần đọc một vùng


def nhi_phan_trang(anh_thang, cach_sac="unsharp"):
    """Ảnh trắng đen (đã xóa bóng + dòng kẻ) của cả trang, có lưu tạm theo ảnh."""
    import hashlib
    mau = np.ascontiguousarray(anh_thang[::17, ::19]).tobytes()
    khoa = (hashlib.md5(mau).hexdigest(), anh_thang.shape, cach_sac)
    with _KHOA_CACHE:
        kq = _BO_NHO_TRANG.get(khoa)
    if kq is None:
        kq = tien_xu_ly(anh_thang, cach_sac)
        with _KHOA_CACHE:
            _BO_NHO_TRANG[khoa] = kq
            while len(_BO_NHO_TRANG) > 8:
                _BO_NHO_TRANG.popitem(last=False)
    return kq


def phat_hien_vung(anh_thang, cach_sac="unsharp", le=10):
    """Tự tìm các dòng chữ trên ảnh đã thẳng. Trả về (list box [x0,y0,x1,y1], cac_buoc_B)."""
    nhi_phan, cac_buoc = nhi_phan_trang(anh_thang, cach_sac)
    cac_buoc = {("B" + k if k[0].isdigit() else k): v for k, v in cac_buoc.items()}
    h, w = nhi_phan.shape
    yolo = _yolo_dong()
    if yolo:
        kq = yolo(anh_thang, verbose=False)[0]
        box = sorted(([int(v) for v in b.xyxy[0].tolist()] for b in kq.boxes), key=lambda b: (b[1], b[0]))
        return box, cac_buoc
    if che_do_hien_tai() != "doi_chieu":
        # Ảnh chỉ có 1 dòng (render / crop đơn): dùng projection profile nhanh & không cắt mép chữ/chỉ số
        dong_pp = tach_dong(nhi_phan)
        if len(dong_pp) > 1:
            box_rp = _phat_hien_vung_rapid(anh_thang, le=le)
            if box_rp:
                hop = cv2.cvtColor(nhi_phan, cv2.COLOR_GRAY2BGR)
                for x0, y0, x1, y1 in box_rp:
                    cv2.rectangle(hop, (x0, y0), (x1, y1), (0, 140, 255), 2)
                cac_buoc["B8. Các dòng chữ tách được (DBNet)"] = hop
                return box_rp, cac_buoc
    box = []
    for y0, y1 in tach_dong(nhi_phan):
        cot = np.where((nhi_phan[y0 : y1 + 1] < 128).sum(axis=0) > 0)[0]
        if len(cot) and (nhi_phan[y0 : y1 + 1] < 128).sum() >= 0.002 * w * (y1 - y0):
            bh = max(1, y1 - y0)
            pad_x = max(le, int(0.25 * bh))
            pad_y = max(4, int(0.20 * bh))
            box.append([max(0, int(cot.min()) - pad_x), max(0, y0 - pad_y), min(w - 1, int(cot.max()) + pad_x), min(h - 1, y1 + pad_y)])
    hop = cv2.cvtColor(nhi_phan, cv2.COLOR_GRAY2BGR)
    for x0, y0, x1, y1 in box:
        cv2.rectangle(hop, (x0, y0), (x1, y1), (0, 140, 255), 2)
    cac_buoc["B8. Các dòng chữ tách được"] = hop
    return box, cac_buoc


def phan_loai_loai_anh(anh_thang, cac_box, cach_sac="unsharp"):
    """Phân loại ảnh là viết tay ('viet_tay') hay đánh máy ('danh_may') để định tuyến model phù hợp."""
    nb_trang, buoc = nhi_phan_trang(anh_thang, cach_sac)
    xam_trang = buoc["8. Ảnh xám sạch (cho OCR)"]
    gray = cv2.cvtColor(anh_thang, cv2.COLOR_BGR2GRAY) if anh_thang.ndim == 3 else anh_thang
    bg = gray[nb_trang > 128]
    bg_med = float(np.median(bg)) if bg.size else 255.0
    bg_std = float(np.std(bg)) if bg.size else 0.0
    confs, valids = [], 0
    for b in (cac_box or [])[:3]:
        x0, y0, x1, y1 = [int(round(v)) for v in b]
        x0, x1 = sorted((max(0, x0), min(gray.shape[1], x1)))
        y0, y1 = sorted((max(0, y0), min(gray.shape[0], y1)))
        if x1 - x0 < 12 or y1 - y0 < 12:
            continue
        r = _doc_dong_rapid_truc_tiep(xam_trang[y0:y1, x0:x1], gray[y0:y1, x0:x1])
        if r:
            confs.append(float(r.get("do_tin_cay", 0.0)))
            if diem_hoa_hoc(r)[:2] == (1, 1):
                valids += 1
    rapid_avg = (sum(confs) / len(confs)) if confs else 0.0
    if valids >= 1 and rapid_avg >= 88.0:
        return "danh_may"
    if (bg_med < 242.0 or bg_std > 22.0) and valids == 0:
        return "viet_tay"
    if rapid_avg < 87.0 and valids == 0:
        return "viet_tay"
    return "danh_may"


def doc_vung(anh_thang, box, cach_sac="unsharp", ngon_ngu="eng", trang=True, loai_anh=None):
    """Đọc một vùng (box = [x0,y0,x1,y1] trên ảnh đã thẳng). Dùng cho cả vùng tự tìm lẫn vùng người dùng khoanh.

    Vùng có nhiều dòng (người dùng khoanh cả PTHH tràn 2 dòng) -> đọc từng dòng rồi ghép.
    trang=False: anh_thang chỉ là ảnh vùng cắt (không có ảnh cả trang).
    """
    h, w = anh_thang.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    x0, x1 = sorted((max(0, x0), min(w, x1)))
    y0, y1 = sorted((max(0, y0), min(h, y1)))
    if x1 - x0 < 12 or y1 - y0 < 12:
        raise ValueError("Vùng khoanh quá nhỏ.")
    cat = anh_thang[y0:y1, x0:x1]
    if trang:
        nb_trang, buoc = nhi_phan_trang(anh_thang, cach_sac)
        nhi_phan = nb_trang[y0:y1, x0:x1].copy()
        xam = buoc["8. Ảnh xám sạch (cho OCR)"][y0:y1, x0:x1]
    else:
        nhi_phan, buoc = tien_xu_ly(cat, cach_sac)
        xam = buoc["8. Ảnh xám sạch (cho OCR)"]
    dong = tach_dong(nhi_phan, le=4) if nhi_phan.shape[0] > 40 else []
    goc = cv2.cvtColor(cat, cv2.COLOR_BGR2GRAY) if cat.ndim == 3 else cat
    if len(dong) <= 1:
        r = nhan_dien_dong(nhi_phan, ngon_ngu, xam=xam, goc=goc, loai_anh=loai_anh)
    else:
        cac = [nhan_dien_dong(nhi_phan[a : b + 1], ngon_ngu, xam=xam[a : b + 1], goc=goc[a : b + 1], loai_anh=loai_anh) for a, b in dong]
        cot = [np.where((nhi_phan[a : b + 1] < 128).any(axis=0))[0] for a, b in dong]
        bx = [[int(c.min()) if len(c) else 0, a, int(c.max()) if len(c) else 0, b] for c, (a, b) in zip(cot, dong)]
        ghep_dong_noi_tiep(cac, bx, nhi_phan.shape[1])
        for q, b_ in zip(cac, bx):  # khung từng dòng con, theo toạ độ ảnh cả trang
            q["box"] = [x0 + b_[0], y0 + b_[1], x0 + b_[2] + 1, y0 + b_[3] + 1]
        for q in cac:  # PTHH tràn dòng: khung gộp cả dòng nối tiếp
            if q.get("noi_tiep") is not None:
                q["box"] = gop_khung(q["box"], cac[q["noi_tiep"]]["box"])
        chinh = [q for q in cac if q["loai"] == "PTHH"] or [q for q in cac if q["loai"] == "pthh_chua_ro"]
        if len(chinh) == 1:
            r = chinh[0]
        elif chinh:  # nhiều PTHH trong một vùng: gộp để hiển thị, PTHH đầu tiên đưa vào ô phân tích
            r = dict(chinh[0])
            r["van_ban"] = "\n".join(q["van_ban"] for q in chinh)
            r["cac_pthh_trong_vung"] = [q["phuong_trinh"] for q in chinh]
            r["dong_con"] = [{k: v for k, v in q.items() if k not in ("_nhi_phan", "_xam")} for q in chinh[1:]]
        else:
            r = dict(cac[0])
            r["van_ban"] = " / ".join(q["van_ban"] for q in cac if q["van_ban"])
    r.pop("_nhi_phan", None)
    r.pop("_xam", None)
    r["crop"] = cat
    r["nhi_phan"] = nhi_phan
    if r.get("loai") not in ("PTHH", "pthh_chua_ro") or not r.get("box"):
        r["box"] = [x0, y0, x1, y1]
    return r


def gop_khung(a, b):
    """Khung bao hai khung [x0, y0, x1, y1]."""
    return [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]


def chi_lay_pthh(cac_dong):
    """Từ kết quả doc_tat_ca: danh sách PTHH (mỗi PTHH một khung; PTHH tràn dòng -> khung gộp;
    vùng chứa nhiều PTHH -> tách khung từng dòng) và danh sách vùng KHÔNG phải PTHH."""
    pthh, khac = [], []
    for r in cac_dong:
        if r.get("loai") in ("PTHH", "pthh_chua_ro"):
            q = dict(r)
            if r.get("noi_tiep") is not None and r["noi_tiep"] < len(cac_dong):
                q["box"] = gop_khung(q["box"], cac_dong[r["noi_tiep"]]["box"])
            pthh.append(q)
            pthh += [dict(c) for c in r.get("dong_con", []) if c.get("box")]
        elif r.get("loai") != "noi_tiep":
            khac.append(r)
    return pthh, khac


def doc_tat_ca(anh_thang, cac_box, cach_sac="unsharp", ngon_ngu="eng", loai_anh=None):
    """Đọc lần lượt các vùng rồi ghép các PTHH viết tràn dòng. Trả về list kết quả (cùng thứ tự cac_box)."""
    import time as _t
    kq = []
    bat_dau = _t.time()
    for b in cac_box:
        if _t.time() - bat_dau > GIOI_HAN_GIAY:  # ảnh quá nhiều dòng / quá khó: không treo máy chủ
            kq.append({"loai": "khac", "van_ban": "", "phuong_trinh": "", "box": b,
                       "ly_do": f"Bỏ qua: đã đọc quá {GIOI_HAN_GIAY} giây cho ảnh này"})
            continue
        try:
            kq.append(doc_vung(anh_thang, b, cach_sac, ngon_ngu, loai_anh=loai_anh))
        except ValueError as e:
            kq.append({"loai": "khac", "van_ban": "", "ly_do": str(e), "phuong_trinh": "", "box": b})
    ghep_dong_noi_tiep(kq, cac_box, anh_thang.shape[1])
    # Nếu tự tách vùng bỏ sót hoặc cắt cụt làm không ra PTHH trên ảnh ngắn / 1-2 dòng -> tự đọc cả ảnh giống lúc khoanh tay
    h_img, w_img = anh_thang.shape[:2]
    co_pthh = any(r.get("loai") == "PTHH" for r in kq)
    if not co_pthh and (len(cac_box) == 0 or (len(cac_box) <= 2 and h_img <= 450)) and _t.time() - bat_dau < GIOI_HAN_GIAY:
        try:
            r_full = doc_vung(anh_thang, [0, 0, w_img - 1, h_img - 1], cach_sac, ngon_ngu, loai_anh=loai_anh)
            co_ro_cu = any(r.get("loai") == "pthh_chua_ro" for r in kq)
            if r_full.get("loai") == "PTHH" or (r_full.get("loai") == "pthh_chua_ro" and not co_ro_cu):
                return [r_full]
        except ValueError:
            pass
    return kq


def xu_ly_toan_bo(anh_bgr, cach_sac="unsharp", ngon_ngu="eng"):
    """Ảnh -> nắn thẳng (A) -> xoay chữ (A) -> tìm dòng (B) -> đọc & xác thực từng dòng -> ghép dòng tràn."""
    anh_thang, goc, cac_buoc = xu_ly_A(anh_bgr)
    box, buoc_b = phat_hien_vung(anh_thang, cach_sac)
    cac_buoc.update(buoc_b)
    cac_dong = []
    for r in doc_tat_ca(anh_thang, box, cach_sac, ngon_ngu):
        for k in ("crop", "nhi_phan", "_nhi_phan", "_xam"):
            r.pop(k, None)
        con = r.pop("dong_con", [])
        if con:  # vùng chứa nhiều PTHH: tách ra từng dòng
            r["van_ban"] = r["van_ban"].split("\n")[0]
        if r.get("van_ban", "").strip():
            cac_dong.append(r)
        cac_dong += con
    ket_qua = {
        "cac_dong": cac_dong,
        "cac_pthh": [d for d in cac_dong if d["loai"] == "PTHH"],
        "goc_nghieng": round(float(goc), 2),
        "so_dong": len(cac_dong),
    }
    return ket_qua, cac_buoc


def anh_hien_thi(anh, rong_max=900, jpeg=False):
    """Ảnh numpy -> data URI (thu nhỏ cho nhẹ), nhét thẳng vào <img src=...> trên Web."""
    h, w = anh.shape[:2]
    if rong_max and w > rong_max:
        anh = cv2.resize(anh, (rong_max, int(h * rong_max / w)), interpolation=cv2.INTER_AREA)
    if jpeg:
        ok, buf = cv2.imencode(".jpg", anh, [cv2.IMWRITE_JPEG_QUALITY, 90])
        return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
    return "data:image/png;base64," + anh_sang_base64(anh)



if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Cách dùng: python xu_ly_anh.py duong_dan_anh.png")
        sys.exit(1)
    img = cv2.imread(sys.argv[1])
    kq, buoc = xu_ly_toan_bo(img)
    for i, (ten, a) in enumerate(buoc.items()):
        cv2.imwrite(f"buoc_{i:02d}.png", a)
    for d in kq["cac_dong"]:
        dong = f"[{d['loai']}] {d['van_ban']}"
        if d["loai"] == "PTHH":
            dong += f"   ({d['trang_thai']})"
            if d["dieu_kien"]:
                dong += f"   điều kiện: {d['dieu_kien']}"
            if not d["can_bang"] and d["pt_can_bang"]:
                dong += f"   -> {d['pt_can_bang']}"
        print(dong)
