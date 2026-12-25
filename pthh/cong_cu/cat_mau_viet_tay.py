"""
CẮT MẪU CHỮ VIẾT TAY từ ảnh chụp phiếu mẫu (phieu_mau_viet_tay.pdf) — chỉ dùng xử lý ảnh, không AI.

Cách dùng:
  1) In phiếu, viết vào các ô, chụp thẳng từng trang (thấy đủ 4 ô đen ở 4 góc), chép ảnh vào thư mục anh_phieu/
  2) Chạy:  python cat_mau_viet_tay.py anh_phieu
     (Thonny: View -> Program arguments, gõ  anh_phieu  rồi bấm Run)
  3) Kết quả:
       mau_chu_viet_tay/<ký tự>/*.png   – từng mẫu đã cắt (chữ trắng trên nền đen)
       mau_chu_viet_tay/mau.json        – thông tin vị trí mỗi mẫu (dùng cho đối chiếu)
       mau_chu_viet_tay/kiem_tra_mau.png – ảnh tổng hợp mọi mẫu để kiểm tra bằng mắt
     Chạy lại chay_giao_dien.py: doi_chieu.py tự nạp thư mục mau_chu_viet_tay/.

Các bước xử lý (mỗi ảnh):
  1. Tìm 4 dấu căn: Otsu -> đường viền (findContours) -> giữ hình vuông đặc -> chọn hình gần mỗi góc ảnh nhất.
  2. Nắn phối cảnh (getPerspectiveTransform / warpPerspective) về tờ A4 chuẩn 8 px/mm   [giáo trình Ch.8]
  3. Đọc mã trang: độ tối ở giữa 4 ô mã (ô tô đen = bit 1).
  4. Tách nét mực: đóng (closing) -> black-hat -> Otsu, giống tien_xu_ly của dự án   [Ch.6]
  5. Với mỗi ô: cắt lùi vào trong viền, lấy các thành phần liên thông đủ lớn = ký tự; ghi vị trí so với
     đường chân chữ in sẵn trong ô.
"""
import os as _os, sys as _sys  # thư mục dự án (cha của cong_cu/) để import xu_ly_anh, doi_chieu_mau, cham_diem
DU_AN = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.dirname(_os.path.abspath(__file__)), DU_AN]
import json
import os
import re
import sys

import cv2
import numpy as np

import bo_cuc_phieu as P

PX = 8.0  # px / mm sau khi nắn
THU_MUC_RA = os.path.join(DU_AN, "mau_chu_viet_tay")
KIEU_ANH = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def _doc_anh(duong_dan):
    """cv2.imread không đọc được đường dẫn có dấu tiếng Việt trên Windows -> đọc bytes rồi giải mã."""
    du_lieu = np.fromfile(duong_dan, dtype=np.uint8)
    return cv2.imdecode(du_lieu, cv2.IMREAD_COLOR)


def _ghi_anh(duong_dan, anh):
    ok, buf = cv2.imencode(".png", anh)
    if ok:
        buf.tofile(duong_dan)


# ---------------------------------------------------------------------------
# 1–2. Tìm 4 dấu căn và nắn phối cảnh
# ---------------------------------------------------------------------------
def tim_dau_can(xam):
    """-> mảng 4x2 tâm 4 dấu căn (trên-trái, trên-phải, dưới-phải, dưới-trái) hoặc None."""
    h, w = xam.shape
    mo = cv2.GaussianBlur(xam, (5, 5), 0)
    _, nb = cv2.threshold(mo, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    cts, _ = cv2.findContours(nb, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)  # LIST: dấu căn nằm trong "lỗ" tờ giấy giữa nền bàn tối
    canh = min(h, w)
    ung = []
    for c in cts:
        x, y, cw, ch = cv2.boundingRect(c)
        a = cv2.contourArea(c)
        if not (0.012 * canh <= max(cw, ch) <= 0.09 * canh):
            continue
        if not (0.6 <= cw / max(ch, 1) <= 1.6):
            continue
        hull = cv2.contourArea(cv2.convexHull(c))
        if hull <= 0 or a / hull < 0.9 or a / (cw * ch) < 0.7:  # hình vuông ĐẶC (chữ, ô trống bị loại)
            continue
        m = cv2.moments(c)
        ung.append((m["m10"] / m["m00"], m["m01"] / m["m00"], a))
    if len(ung) < 4:
        return None
    goc_anh = [(0, 0), (w, 0), (w, h), (0, h)]
    ra = []
    for gx, gy in goc_anh:
        # gần góc ảnh nhất, ưu tiên hình lớn (dấu căn 8 mm lớn hơn ô mã trang 5 mm)
        tot = min(ung, key=lambda u: np.hypot(u[0] - gx, u[1] - gy) / np.sqrt(u[2]))
        ra.append(tot[:2])
    ra = np.array(ra, np.float32)
    if len({tuple(np.round(p)) for p in ra}) < 4:
        return None
    return ra


def nan_phieu(anh):
    xam = cv2.cvtColor(anh, cv2.COLOR_BGR2GRAY)
    dau = tim_dau_can(xam)
    if dau is None:
        return None
    dich = np.array([(x * PX, y * PX) for x, y in P.TAM_DAU], np.float32)
    H = cv2.getPerspectiveTransform(dau, dich)
    return cv2.warpPerspective(anh, H, (int(P.TRANG_RONG * PX), int(P.TRANG_CAO * PX)),
                               flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


# ---------------------------------------------------------------------------
# 3. Mã trang
# ---------------------------------------------------------------------------
def doc_ma_trang(xam_nan):
    nen = float(np.median(xam_nan))
    so = 0
    r = int(P.CANH_MA * PX * 0.25)
    for x in P.X_MA:
        cx, cy = int(x * PX), int(P.Y_MA * PX)
        bit = float(xam_nan[cy - r:cy + r, cx - r:cx + r].mean()) < 0.55 * nen
        so = so * 2 + int(bit)
    return so


# ---------------------------------------------------------------------------
# 4–5. Tách mực và cắt từng ô
# ---------------------------------------------------------------------------
def tach_muc(xam_nan):
    """Ảnh nhị phân: nét mực = 255. Đóng -> black-hat -> Otsu (bỏ bóng, bỏ đường kẻ xanh nhạt)."""
    K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    nen = cv2.morphologyEx(xam_nan, cv2.MORPH_CLOSE, K)
    bh = cv2.subtract(nen, xam_nan)
    t, nb = cv2.threshold(bh, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if t < 25:  # trang gần như trống: Otsu chọn ngưỡng quá thấp, giữ cả đường kẻ nhạt
        _, nb = cv2.threshold(bh, 25, 255, cv2.THRESH_BINARY)
    return nb


def _chi_lay_ben_phai(tk, giu):
    """Ô chỉ số: người viết có thể chép cả 'H₂' như nhãn mẫu. Nét cao (>= 60% nét cao nhất) là chữ H;
    chữ số nhỏ = các nét thấp nằm bên phải tâm nét cao bên phải cùng. Chữ số dính liền chữ H -> [] (bỏ ô).
    Ô chỉ viết mỗi chữ số (không có H): giữ nguyên."""
    cao = max(tk[k][3] for k in giu)
    net_cao = [k for k in giu if tk[k][3] >= 0.6 * cao]
    x_phai = max(tk[k][0] + tk[k][2] / 2 for k in net_cao)
    so = [k for k in giu if k not in net_cao and tk[k][0] + tk[k][2] / 2 > x_phai]
    if so and max(tk[k][1] + tk[k][3] for k in so) - min(tk[k][1] for k in so) > 0.8 * cao:
        return []  # "chữ số" cao gần bằng chữ H -> dính với nét H, không dùng
    return so  # rỗng = chữ số dính liền chữ H -> bỏ ô (chỉ số dưới vẫn đối chiếu được với mẫu chữ số cỡ thường)


def cat_o(nb, i_hang, cot, le_mm=1.0, chi_so=False):
    """-> (mặt nạ ký tự đã cắt sát, (đỉnh, đáy) theo px so với đường chân chữ) hoặc None nếu ô trống."""
    x0, y0, x1, y1 = P.khung_o(i_hang, cot)
    X0, Y0 = int((x0 + le_mm) * PX), int((y0 + le_mm) * PX)
    X1, Y1 = int((x1 - le_mm) * PX), int((y1 - le_mm) * PX)
    o = nb[Y0:Y1, X0:X1]
    n, nhan, tk, _ = cv2.connectedComponentsWithStats(o, connectivity=8)
    h, w = o.shape
    giu = []
    for k in range(1, n):
        x, y, cw, ch, a = tk[k]
        if a < 10:
            continue
        cham_vien = x <= 0 or y <= 0 or x + cw >= w or y + ch >= h
        det = ch <= 3 and cw >= 4 * ch  # mẩu đường kẻ / viền ô còn sót
        if det or (cham_vien and a < 40):
            continue
        giu.append(k)
    if not giu:
        return None
    if chi_so:
        giu = _chi_lay_ben_phai(tk, giu)
        if not giu:
            return None
    m = np.isin(nhan, giu)
    ys, xs = np.nonzero(m)
    if len(ys) < 15:
        return None
    m = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    chan = (y0 + P.CHAN_CHU) * PX - Y0  # đường chân chữ trong toạ độ của ô đã cắt
    return (m.astype(np.uint8) * 255), (float(chan - ys.min()), float(ys.max() + 1 - chan))


def xu_ly_mot_anh(duong_dan, ds_mau, so_trang_theo_ten=None):
    anh = _doc_anh(duong_dan)
    if anh is None:
        print("  Không đọc được ảnh:", duong_dan)
        return
    nan = nan_phieu(anh)
    if nan is None:
        print("  KHÔNG thấy đủ 4 ô đen ở 4 góc -> chụp lại cho thấy rõ cả 4 góc:", os.path.basename(duong_dan))
        return
    xam = cv2.cvtColor(nan, cv2.COLOR_BGR2GRAY)
    trang = doc_ma_trang(xam)
    if not (1 <= trang <= P.SO_TRANG):
        if so_trang_theo_ten:
            trang = so_trang_theo_ten
        else:
            print(f"  Không đọc được mã trang ({trang}) -> đặt tên ảnh có số trang, vd trang2.jpg:", duong_dan)
            return
    nb = tach_muc(xam)
    so = 0
    ten_anh = os.path.splitext(os.path.basename(duong_dan))[0]
    for i, h in enumerate(P.hang_cua_trang(trang)):
        ky_tu, kieu, _ = P.HANG[h]
        thu_muc = os.path.join(THU_MUC_RA, P.ten_thu_muc(ky_tu, kieu))
        os.makedirs(thu_muc, exist_ok=True)
        if kieu == "chi_so":
            continue  # chỉ số dưới đối chiếu bằng mẫu chữ số cỡ thường (ảnh chuẩn hoá 32x32 nên cỡ chữ không quan trọng);
            #           ô chỉ số hay bị viết kèm chữ 'H' dính liền -> cắt dễ lẫn nét H, không dùng
        for cot in range(P.SO_O):
            kq = cat_o(nb, i, cot, chi_so=(kieu == "chi_so"))
            if kq is None:
                continue
            m, (tren_px, duoi_px) = kq
            ten = f"{ten_anh}_h{i:02d}_o{cot}.png"
            _ghi_anh(os.path.join(thu_muc, ten), m)
            ds_mau.append({"ky_tu": ky_tu, "kieu": kieu, "file": f"{P.ten_thu_muc(ky_tu, kieu)}/{ten}",
                           "tren_px": tren_px, "duoi_px": duoi_px, "cao": m.shape[0], "rong": m.shape[1]})
            so += 1
    _ghi_anh(os.path.join(THU_MUC_RA, f"_nan_{ten_anh}.png"), cv2.resize(nan, None, fx=0.4, fy=0.4))
    print(f"  {os.path.basename(duong_dan)}: trang {trang}, cắt được {so} mẫu")


def anh_kiem_tra(ds_mau, ra):
    """Ảnh tổng hợp: mỗi hàng một ký tự, các mẫu xếp ngang (để soát ô viết nhầm)."""
    nhom = {}
    for d in ds_mau:
        nhom.setdefault((d["kieu"], d["ky_tu"]), []).append(d)
    o = 48
    toi_da = max((len(v) for v in nhom.values()), default=1)
    anh = np.full((o * len(nhom) + 4, o * (toi_da + 1)), 255, np.uint8)
    thu_tu = {(kieu, kt): i for i, (kt, kieu, _) in enumerate(P.HANG)}
    for r, ((kieu, kt), ds) in enumerate(sorted(nhom.items(), key=lambda kv: thu_tu.get(kv[0], 999))):
        cv2.putText(anh, kt + ("_" if kieu == "chi_so" else ""), (6, r * o + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 0, 2)
        for c, d in enumerate(ds):
            m = cv2.imdecode(np.fromfile(os.path.join(THU_MUC_RA, d["file"]), np.uint8), cv2.IMREAD_GRAYSCALE)
            s = (o - 8) / max(m.shape)
            m = cv2.resize(m, (max(1, int(m.shape[1] * s)), max(1, int(m.shape[0] * s))), interpolation=cv2.INTER_AREA)
            y, x = r * o + 4, (c + 1) * o + 4
            anh[y:y + m.shape[0], x:x + m.shape[1]] = 255 - m
    _ghi_anh(ra, anh)


def main(thu_muc_anh):
    os.makedirs(THU_MUC_RA, exist_ok=True)
    ds = sorted(e.path for e in os.scandir(thu_muc_anh) if e.name.lower().endswith(KIEU_ANH))
    if not ds:
        print("Không có ảnh trong", thu_muc_anh)
        return
    ds_mau = []
    for p in ds:
        m = re.search(r"(\d+)", os.path.basename(p))
        xu_ly_mot_anh(p, ds_mau, int(m.group(1)) if m else None)
    if not ds_mau:
        print("Không cắt được mẫu nào.")
        return
    # Chiều cao chữ hoa của người viết = trung vị chiều cao các mẫu chữ hoa
    cao_hoa = [d["cao"] for d in ds_mau if d["kieu"] == "hoa"]
    cao_hoa = float(np.median(cao_hoa)) if cao_hoa else (P.CHAN_CHU - P.DINH_CHU) * PX
    for d in ds_mau:
        d["tren"] = round(d.pop("tren_px") / cao_hoa, 3)   # phần nhô trên chân chữ / chiều cao chữ hoa
        d["duoi"] = round(d.pop("duoi_px") / cao_hoa, 3)   # phần thò dưới chân chữ / chiều cao chữ hoa
    with open(os.path.join(THU_MUC_RA, "mau.json"), "w", encoding="utf-8") as f:
        json.dump({"cao_hoa_px": cao_hoa, "mau": ds_mau}, f, ensure_ascii=False, indent=1)
    anh_kiem_tra(ds_mau, os.path.join(THU_MUC_RA, "kiem_tra_mau.png"))
    dem = {}
    for d in ds_mau:
        dem[(d["kieu"], d["ky_tu"])] = dem.get((d["kieu"], d["ky_tu"]), 0) + 1
    thieu = [f"{kt}({kieu})" for kt, kieu, _ in P.HANG if kieu != "chi_so" and dem.get((kieu, kt), 0) < 3]
    so_cs = sum(v for (kieu, _), v in dem.items() if kieu == "chi_so")
    print(f"Chỉ số nhỏ: {so_cs} mẫu tách được (ô có chữ số dính chữ H bị bỏ qua — không sao: chỉ số dưới "
          f"được đối chiếu với cả mẫu chữ số cỡ thường)")
    print(f"\nTổng: {len(ds_mau)} mẫu, {len(dem)} ký tự. Đã ghi {THU_MUC_RA}/mau.json và kiem_tra_mau.png")
    if thieu:
        print("Ký tự có ít hơn 3 mẫu (nên viết / chụp thêm):", ", ".join(thieu))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else _os.path.join(DU_AN, "du_lieu", "anh_phieu_mau"))
