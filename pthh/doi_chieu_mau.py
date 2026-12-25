"""
Nhận dạng ký tự bằng ĐỐI CHIẾU MẪU (template matching) — không dùng mạng nơ-ron / AI.

Ý tưởng (giáo trình: so khớp mẫu bằng tương quan chuẩn hoá):
  1) Bộ mẫu: vẽ sẵn ảnh từng ký tự (A–Z, a–z, 0–9, ( ) [ ], +, °) bằng các font có sẵn
     (DejaVu đứng/nghiêng = font của ảnh render matplotlib, STIX, Computer Modern, Arial/Times nếu máy có).
     Với mỗi mẫu lưu: ảnh chuẩn hoá 32x32, chiều cao và vị trí so với đường chân chữ (tính theo chiều cao chữ hoa).
  2) Ký tự trong ảnh (một thành phần liên thông, hoặc vài thành phần chồng nhau theo phương ngang như chữ i)
     cũng được chuẩn hoá 32x32 như mẫu.
  3) Điểm = tương quan chuẩn hoá (Pearson) giữa hai ảnh 32x32
           - phạt lệch chiều cao/vị trí so với chân chữ (phân biệt o/O, c/C, s/S, p/P…)
           - phạt lệch tỉ lệ rộng/cao.
     Mẫu điểm cao nhất thắng.

Chạy riêng file này để xuất ảnh bộ mẫu (dùng cho báo cáo):  python doi_chieu.py
"""
import math
import os
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

N = 32  # kích thước ảnh chuẩn hoá

CHU_HOA = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
CHU_THUONG = "abcdefghiklmnoprstuyz"  # các chữ thường xuất hiện trong ký hiệu nguyên tố (+ vài chữ hay gặp)
CHU_SO = "0123456789"
NGOAC = "()[]"
KHAC = "+°"


def _cac_font():
    """Danh sách (tên, đường dẫn) font dùng làm mẫu."""
    ra = []
    try:
        import matplotlib
        d = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
        for ten in ["DejaVuSans.ttf", "DejaVuSans-Oblique.ttf", "DejaVuSerif.ttf", "DejaVuSerif-Italic.ttf",
                    "STIXGeneral.ttf", "STIXGeneralItalic.ttf", "DejaVuSans-Bold.ttf"]:
            if os.path.exists(os.path.join(d, ten)):
                ra.append((ten[:-4], os.path.join(d, ten)))
    except Exception:  # noqa: BLE001
        pass
    for d in ["C:/Windows/Fonts", "/usr/share/fonts/truetype/liberation", "/usr/share/fonts/truetype/msttcorefonts",
              "/Library/Fonts", "/System/Library/Fonts/Supplemental"]:
        for ten in ["arial.ttf", "ariali.ttf", "times.ttf", "timesi.ttf", "calibri.ttf", "calibrii.ttf",
                    "LiberationSans-Regular.ttf", "LiberationSans-Italic.ttf", "LiberationSerif-Regular.ttf",
                    "LiberationSerif-Italic.ttf", "Arial.ttf", "Times New Roman.ttf"]:
            fp = os.path.join(d, ten)
            if os.path.exists(fp):
                ra.append((os.path.splitext(ten)[0], fp))
    return ra


def chuan_hoa(mask):
    """Mặt nạ nét chữ (bool / 0-255) -> vector đặc trưng: ảnh 32x32 (giữ tỉ lệ, đặt giữa), làm mờ, trừ trung bình,
    chuẩn hoá độ dài = 1 -> tích vô hướng của hai vector chính là hệ số tương quan Pearson."""
    m = (np.asarray(mask) > 0).astype(np.uint8) * 255
    ys, xs = np.nonzero(m)
    if len(ys) == 0:
        return np.zeros(N * N, np.float32)
    m = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = m.shape
    c = max(h, w)
    vuong = np.zeros((c, c), np.uint8)
    vuong[(c - h) // 2:(c - h) // 2 + h, (c - w) // 2:(c - w) // 2 + w] = m
    a = cv2.resize(vuong, (N - 4, N - 4), interpolation=cv2.INTER_AREA)
    a = cv2.copyMakeBorder(a, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=0)
    a = cv2.GaussianBlur(a.astype(np.float32), (0, 0), 1.0).ravel()
    a -= a.mean()
    n = np.linalg.norm(a)
    return a / n if n > 0 else a


# ---------------------------------------------------------------------------
# MẪU CHỮ VIẾT TAY (tuỳ chọn): thư mục mau_chu_viet_tay/ do cong_cu/cat_mau_viet_tay.py tạo từ ảnh chụp phiếu mẫu
# ---------------------------------------------------------------------------
THU_MUC_MAU_TAY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mau_chu_viet_tay")
# PTHH_MAU = "tu_dong" (mặc định: đọc mỗi dòng bằng cả 'in' và 'ca_hai', chọn kết quả đúng hoá học hơn),
#            "in" (chỉ font in), "ca_hai" (font in + viết tay), "tay" (chỉ viết tay)
CHE_DO_MAU = os.environ.get("PTHH_MAU", "tu_dong")
SO_MAU_TAY = None   # số mẫu viết tay tối đa mỗi ký tự (None = tất cả) — dùng cho đường cong học
SO_BIEN_THE = 6     # mỗi mẫu viết tay sinh thêm bấy nhiêu biến thể (nhân mẫu)
# PTHH_O_MAU="0-4": chỉ dùng mẫu ở các ô 0–4 của phiếu (để chấm trên ảnh ghép từ ô 5–9, tách bạch mẫu và bài thi)
O_MAU = os.environ.get("PTHH_O_MAU", "")


def bien_the(mask, k, so_luong=SO_BIEN_THE):
    """Nhân mẫu bằng biến đổi hình học + hình thái học (không AI): xoay ±4°, nghiêng chữ (shear),
    co giãn chiều ngang, làm nét dày (dilate) / mảnh (erode). k = số thứ tự mẫu (để kết quả cố định)."""
    rng = np.random.default_rng(1000 + k)
    m = (np.asarray(mask) > 0).astype(np.uint8) * 255
    m = cv2.copyMakeBorder(m, 6, 6, 6, 6, cv2.BORDER_CONSTANT, value=0)
    h, w = m.shape
    ra = []
    for j in range(so_luong):
        goc = rng.uniform(-4, 4)
        nghieng = rng.uniform(-0.15, 0.15)
        gian = rng.uniform(0.85, 1.15)
        A = cv2.getRotationMatrix2D((w / 2, h / 2), goc, 1.0)
        A = np.vstack([A, [0, 0, 1]]) @ np.array([[gian, nghieng, -nghieng * h / 2 + (1 - gian) * w / 2], [0, 1, 0], [0, 0, 1]])
        b = cv2.warpAffine(m, A[:2], (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
        day = max(m.shape) // 24  # độ dày nét thay đổi theo cỡ mẫu
        if day >= 1 and j % 3 == 1:
            b = cv2.dilate(b, np.ones((day + 1, day + 1), np.uint8))
        elif day >= 1 and j % 3 == 2:
            b = cv2.erode(b, np.ones((2, 2), np.uint8))
        if (b > 127).sum() >= 10:
            ra.append(b > 127)
    return ra


def _mau_viet_tay():
    """Đọc mau_chu_viet_tay/mau.json -> list (ký tự, mặt nạ, tren, duoi) gồm mẫu gốc + biến thể."""
    import json
    p = os.path.join(THU_MUC_MAU_TAY, "mau.json")
    if not os.path.exists(p):
        return []
    with open(p, encoding="utf-8") as f:
        ds = json.load(f)["mau"]
    dem, ra = {}, []
    for k, d in enumerate(ds):
        khoa = (d["ky_tu"], d["kieu"])
        if O_MAU:
            import re
            a, b = (int(v) for v in O_MAU.split("-"))
            mo = re.search(r"_o(\d)\.png$", d["file"])
            if mo and not (a <= int(mo.group(1)) <= b):
                continue
        if SO_MAU_TAY is not None and dem.get(khoa, 0) >= SO_MAU_TAY:
            continue
        anh = cv2.imdecode(np.fromfile(os.path.join(THU_MUC_MAU_TAY, d["file"]), np.uint8), cv2.IMREAD_GRAYSCALE)
        if anh is None:
            continue
        dem[khoa] = dem.get(khoa, 0) + 1
        for m in [anh > 127] + bien_the(anh, k):
            ra.append((d["ky_tu"], m, d["tren"], d["duoi"]))
    return ra


def bo_mau():
    """Bộ mẫu theo cấu hình hiện tại. Lưu riêng từng cấu hình (đổi qua lại 'in' / 'ca_hai' không phải dựng lại)."""
    che_do = "ca_hai" if CHE_DO_MAU == "tu_dong" else CHE_DO_MAU
    return _bo_mau(che_do, SO_MAU_TAY, O_MAU)


bo_mau.cache_clear = lambda: _bo_mau.cache_clear()


@lru_cache(maxsize=4)
def _bo_mau(che_do, so_mau_tay, o_mau):
    """-> dict: ma_tran (K x N*N), ky_tu (K), tren (K), duoi (K), ti_le (K), font (K).
    tren = phần nhô trên chân chữ / chiều cao chữ hoa; duoi = phần thò xuống dưới chân chữ / chiều cao chữ hoa.
    Gồm mẫu vẽ từ font in (trừ khi PTHH_MAU=tay) và mẫu viết tay trong mau_chu_viet_tay/ (trừ khi PTHH_MAU=in)."""
    co = 96
    ds_vec, ds_ch, ds_tren, ds_duoi, ds_tl, ds_font = [], [], [], [], [], []
    for ten, fp in (_cac_font() if che_do != "tay" else []):
        try:
            f = ImageFont.truetype(fp, co)
        except Exception:  # noqa: BLE001
            continue

        def ve(ch):
            anh = Image.new("L", (co * 3, co * 3), 0)
            ImageDraw.Draw(anh).text((co, 2 * co), ch, fill=255, font=f, anchor="ls")  # gốc = chân chữ
            return np.array(anh)

        H = ve("H")
        ys = np.nonzero(H)[0]
        if len(ys) == 0:
            continue
        cao_hoa = 2 * co - ys.min()
        for ch in CHU_HOA + CHU_THUONG + CHU_SO + NGOAC + KHAC:
            a = ve(ch)
            ys, xs = np.nonzero(a > 100)
            if len(ys) < 5:
                continue
            ds_vec.append(chuan_hoa(a > 100))
            ds_ch.append(ch)
            ds_tren.append((2 * co - ys.min()) / cao_hoa)
            ds_duoi.append((ys.max() - 2 * co) / cao_hoa)
            ds_tl.append((xs.max() - xs.min() + 1) / (ys.max() - ys.min() + 1))
            ds_font.append(ten)
    if che_do != "in":
        for ch, m, tren, duoi in _mau_viet_tay():
            ys, xs = np.nonzero(m)
            ds_vec.append(chuan_hoa(m))
            ds_ch.append(ch)
            ds_tren.append(tren)
            ds_duoi.append(duoi)
            ds_tl.append((xs.max() - xs.min() + 1) / (ys.max() - ys.min() + 1))
            ds_font.append("viet_tay")
    return {"ma_tran": np.array(ds_vec, np.float32).reshape(-1, N * N), "ky_tu": np.array(ds_ch),
            "tren": np.array(ds_tren, np.float32), "duoi": np.array(ds_duoi, np.float32),
            "ti_le": np.array(ds_tl, np.float32), "font": np.array(ds_font)}


PHAT_VI_TRI = 0.9   # phạt lệch độ cao / độ thò xuống so với chân chữ (đơn vị: chiều cao chữ hoa)
PHAT_TI_LE = 0.25   # phạt lệch tỉ lệ rộng/cao (theo log)


_TAP_CON = {}


def _tap_con(ma_bo, cho_phep):
    """Phần bộ mẫu ứng với tập ký tự cho phép, lưu đệm theo (bộ mẫu, tập ký tự)."""
    khoa = (ma_bo, cho_phep)
    B = bo_mau()
    if khoa not in _TAP_CON or _TAP_CON[khoa][0] is not B:  # bộ mẫu đổi (chọn Bộ mẫu khác) -> cắt lại
        chon = np.isin(B["ky_tu"], list(cho_phep))
        if len(_TAP_CON) > 64:
            _TAP_CON.clear()
        if not chon.any():
            _TAP_CON[khoa] = (B, None)
        else:
            idx = np.nonzero(chon)[0]
            idx = idx[np.argsort(B["ky_tu"][idx], kind="stable")]  # gom các mẫu cùng ký tự liền nhau
            ky = B["ky_tu"][idx]
            dau = np.r_[0, np.nonzero(ky[1:] != ky[:-1])[0] + 1]
            _TAP_CON[khoa] = (B, {
                "ma_tran": np.ascontiguousarray(B["ma_tran"][idx]), "ti_le": B["ti_le"][idx],
                "tren": B["tren"][idx], "duoi": B["duoi"][idx], "ky_tu": ky,
                "dau": dau, "nhom": np.repeat(np.arange(len(dau)), np.diff(np.r_[dau, len(ky)]))})
    return _TAP_CON[khoa][1]


def doi_chieu(mask, tap="chu_so_ngoac", tren=None, duoi=None, top=5):
    """Đối chiếu một ký tự với bộ mẫu.

    mask  : mặt nạ nét chữ của ký tự (đã cắt sát)
    tap   : 'chu_so_ngoac' (chữ + số + ngoặc), 'so' (chỉ số — dùng cho chỉ số dưới), hoặc chuỗi ký tự cho phép
    tren, duoi: vị trí ký tự so với chân chữ (chia cho chiều cao chữ hoa); None = không xét vị trí (chỉ số dưới)
    -> list [(ký tự, điểm, tương quan)] giảm dần, mỗi ký tự lấy mẫu tốt nhất trong các font.
    """
    B = bo_mau()
    m = (np.asarray(mask) > 0)
    ys, xs = np.nonzero(m)
    if len(ys) == 0 or len(B["ky_tu"]) == 0:
        return []
    cho_phep = {"chu_so_ngoac": CHU_HOA + CHU_THUONG + CHU_SO + NGOAC, "so": CHU_SO}.get(tap, tap)
    T = _tap_con(id(B), cho_phep)  # ma trận mẫu của tập ký tự này (cắt sẵn 1 lần, không sao chép mỗi lần gọi)
    if T is None:
        return []
    v = chuan_hoa(m)
    tuong_quan = T["ma_tran"] @ v
    diem = tuong_quan.copy()
    tl = (xs.max() - xs.min() + 1) / (ys.max() - ys.min() + 1)
    diem -= PHAT_TI_LE * np.abs(np.log(tl / T["ti_le"]))
    if tren is not None and duoi is not None:
        diem -= PHAT_VI_TRI * (np.abs(tren - T["tren"]) + np.abs(duoi - T["duoi"]))
    # điểm cao nhất của từng ký tự (tính gộp bằng numpy, không lặp Python qua hàng nghìn mẫu)
    lon = np.maximum.reduceat(diem, T["dau"])
    la_max = diem >= lon[T["nhom"]]
    vt = np.minimum.reduceat(np.where(la_max, np.arange(len(diem)), len(diem)), T["dau"])
    thu_tu = np.argsort(-lon, kind="stable")[:top]
    return [(str(T["ky_tu"][vt[g]]), float(lon[g]), float(tuong_quan[vt[g]])) for g in thu_tu]


def anh_bo_mau(duong_dan="mau_ky_tu.png", font_chon=("DejaVuSans", "DejaVuSans-Oblique", "STIXGeneralItalic")):
    """Xuất ảnh bộ mẫu (mỗi hàng một font) để đưa vào báo cáo."""
    B = bo_mau()
    hang = []
    for ft in font_chon:
        o = [((B["ma_tran"][i].reshape(N, N) > 0.0).astype(np.uint8) * 255) for i in np.where(B["font"] == ft)[0]]
        if o:
            o = [cv2.copyMakeBorder(255 - x, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=180) for x in o]
            hang.append(np.hstack(o))
    if not hang:
        return None
    W = max(h.shape[1] for h in hang)
    anh = np.vstack([cv2.copyMakeBorder(h, 0, 6, 0, W - h.shape[1], cv2.BORDER_CONSTANT, value=255) for h in hang])
    cv2.imwrite(duong_dan, anh)
    return duong_dan


if __name__ == "__main__":
    B = bo_mau()
    print(f"{len(B['ky_tu'])} mẫu từ {len(set(B['font']))} font: {sorted(set(B['font']))}")
    print("Đã lưu", anh_bo_mau())
