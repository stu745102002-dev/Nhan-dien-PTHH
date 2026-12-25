"""
TẠO ẢNH PTHH VIẾT TAY TỪ MẪU CHỮ CỦA BẠN (mau_chu_viet_tay/) — ghép ảnh bằng xử lý ảnh, không AI.

    python tao_anh_viet_tay.py  [số ảnh]  [thư mục ra]  [o_mau]
    vd: python tao_anh_viet_tay.py 1000 anh_pthh_tay_1000 5-9

  o_mau = các ô (cột 0–9 trên phiếu) được lấy làm nét chữ, vd "5-9". Để CHẤM ĐIỂM trung thực, ảnh dùng ô 5–9
          còn bộ đối chiếu chỉ dùng ô 0–4 (biến môi trường PTHH_O_MAU=0-4 khi chạy cham_diem.py).
Kết quả: <thư mục ra>/tay_0000.jpg ...  +  nhan.csv (ten_anh,PTHH — đúng định dạng cham_diem.py / giao diện web)
         + khung_ky_tu.jsonl (khung từng ký tự, để huấn luyện YOLO nếu cần)

Mỗi ảnh: một PTHH (hoặc chuỗi phản ứng), ký tự lấy ngẫu nhiên từ mẫu của bạn; chữ hoa cao hc, chữ thường/chỉ số
theo tỉ lệ đo được trên phiếu; xê dịch nhỏ (cỡ ±8 %, chân chữ ±5 %, nghiêng ±4°, khoảng cách); mũi tên vẽ bằng
nét bút; nền giấy trắng / kẻ dòng / ô li, bóng đổ, nhiễu, nghiêng nhẹ, nén JPEG như ảnh chụp.
~20 % ảnh bỏ hệ số (PTHH "chưa cân bằng") — đáp án ghi đúng như trên ảnh.
"""
import os as _os, sys as _sys  # thư mục dự án (cha của cong_cu/) để import xu_ly_anh, doi_chieu_mau, cham_diem
DU_AN = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.dirname(_os.path.abspath(__file__)), DU_AN]
import csv
import glob
import json
import os
import re
import sys

import cv2
import numpy as np

THU_MUC = DU_AN
sys.path.insert(0, THU_MUC)

# Phản ứng bổ sung (đều được kiểm tra tự động: là PTHH hợp lệ, cân bằng, chỉ dùng ký tự có mẫu)
PHAN_UNG_THEM = """
2Na + 2H2O -> 2NaOH + H2 | 2K + 2H2O -> 2KOH + H2 | Ca + 2H2O -> Ca(OH)2 + H2 | Ba + 2H2O -> Ba(OH)2 + H2
2Mg + O2 -> 2MgO | 2Cu + O2 -> 2CuO | S + O2 -> SO2 | C + O2 -> CO2 | 4P + 5O2 -> 2P2O5 | 2Zn + O2 -> 2ZnO
3Fe + 2O2 -> Fe3O4 | 4Fe + 3O2 -> 2Fe2O3 | 2Ca + O2 -> 2CaO | H2 + Cl2 -> 2HCl | 2Na + Cl2 -> 2NaCl
2Fe + 3Cl2 -> 2FeCl3 | Cu + Cl2 -> CuCl2 | 2Al + 3Cl2 -> 2AlCl3 | Mg + Cl2 -> MgCl2 | Zn + Cl2 -> ZnCl2
CaO + H2O -> Ca(OH)2 | Na2O + H2O -> 2NaOH | K2O + H2O -> 2KOH | BaO + H2O -> Ba(OH)2 | SO3 + H2O -> H2SO4
SO2 + H2O -> H2SO3 | P2O5 + 3H2O -> 2H3PO4 | CO2 + H2O -> H2CO3 | CuO + 2HCl -> CuCl2 + H2O
MgO + 2HCl -> MgCl2 + H2O | ZnO + 2HCl -> ZnCl2 + H2O | Fe2O3 + 6HCl -> 2FeCl3 + 3H2O | Al2O3 + 6HCl -> 2AlCl3 + 3H2O
CuO + H2SO4 -> CuSO4 + H2O | MgO + H2SO4 -> MgSO4 + H2O | Zn + H2SO4 -> ZnSO4 + H2 | Fe + H2SO4 -> FeSO4 + H2
Mg + H2SO4 -> MgSO4 + H2 | 2Al + 3H2SO4 -> Al2(SO4)3 + 3H2 | 2Al + 6HCl -> 2AlCl3 + 3H2 | NaOH + HCl -> NaCl + H2O
KOH + HCl -> KCl + H2O | Ba(OH)2 + 2HCl -> BaCl2 + 2H2O | 2KOH + H2SO4 -> K2SO4 + 2H2O | Ba(OH)2 + H2SO4 -> BaSO4 + 2H2O
NaOH + HNO3 -> NaNO3 + H2O | 3NaOH + H3PO4 -> Na3PO4 + 3H2O | CaCO3 + 2HCl -> CaCl2 + CO2 + H2O
Na2CO3 + 2HCl -> 2NaCl + CO2 + H2O | K2CO3 + 2HCl -> 2KCl + CO2 + H2O | NaHCO3 + HCl -> NaCl + CO2 + H2O
Na2CO3 + H2SO4 -> Na2SO4 + CO2 + H2O | CuSO4 + 2NaOH -> Cu(OH)2 + Na2SO4 | FeCl3 + 3NaOH -> Fe(OH)3 + 3NaCl
FeCl2 + 2NaOH -> Fe(OH)2 + 2NaCl | MgCl2 + 2NaOH -> Mg(OH)2 + 2NaCl | AlCl3 + 3NaOH -> Al(OH)3 + 3NaCl
ZnCl2 + 2NaOH -> Zn(OH)2 + 2NaCl | BaCl2 + H2SO4 -> BaSO4 + 2HCl | AgNO3 + HCl -> AgCl + HNO3
Na2SO4 + Ba(NO3)2 -> BaSO4 + 2NaNO3 | Fe + CuSO4 -> FeSO4 + Cu | Zn + CuSO4 -> ZnSO4 + Cu | Cu + 2AgNO3 -> Cu(NO3)2 + 2Ag
Mg + CuSO4 -> MgSO4 + Cu | Cu(OH)2 -> CuO + H2O | 2Fe(OH)3 -> Fe2O3 + 3H2O | Mg(OH)2 -> MgO + H2O
2NaHCO3 -> Na2CO3 + CO2 + H2O | MgCO3 -> MgO + CO2 | BaCO3 -> BaO + CO2 | 2H2O2 -> 2H2O + O2 | 2HgO -> 2Hg + O2
NH3 + HCl -> NH4Cl | NH4Cl -> NH3 + HCl | 2NH3 + H2SO4 -> (NH4)2SO4 | N2 + O2 -> 2NO | 2NO + O2 -> 2NO2
4NO2 + O2 + 2H2O -> 4HNO3 | 2SO2 + O2 -> 2SO3 | CO2 + Ca(OH)2 -> CaCO3 + H2O | SO2 + 2NaOH -> Na2SO3 + H2O
CO2 + 2NaOH -> Na2CO3 + H2O | CaCO3 + CO2 + H2O -> Ca(HCO3)2 | Ca(HCO3)2 -> CaCO3 + CO2 + H2O
Fe2O3 + 3H2 -> 2Fe + 3H2O | Fe3O4 + 4CO -> 3Fe + 4CO2 | ZnO + C -> Zn + CO | PbO + H2 -> Pb + H2O
2KMnO4 + 16HCl -> 2KCl + 2MnCl2 + 5Cl2 + 8H2O | MnO2 + 4HCl -> MnCl2 + Cl2 + 2H2O | Cl2 + 2NaOH -> NaCl + NaClO + H2O
2NaCl + 2H2O -> 2NaOH + H2 + Cl2 | 2Al + Fe2O3 -> Al2O3 + 2Fe | Al2O3 + 2NaOH -> 2NaAlO2 + H2O
Al(OH)3 + NaOH -> NaAlO2 + 2H2O | 2Al + 2NaOH + 2H2O -> 2NaAlO2 + 3H2 | Si + O2 -> SiO2 | SiO2 + 2NaOH -> Na2SiO3 + H2O
"""


def ds_pthh():
    """Các PTHH thật trong file đáp án của dự án + phản ứng bổ sung, chỉ giữ cái ghép được từ mẫu."""
    import cham_diem as K
    import xu_ly_anh as X
    pts = set()
    for f in glob.glob(os.path.join(THU_MUC, "du_lieu", "*", "dap_an.csv")):
        if os.path.exists(f):
            for v in K.doc_csv(f).values():
                pts.update(v)
    for p in re.split(r"[|\n]", PHAN_UNG_THEM):
        p = p.strip()
        q = p.replace("->", "→")
        if p and X.la_pthh(q)[0] and X.kiem_tra_can_bang(q):
            pts.add(K.chuan(p))
        elif p:
            print("Bỏ phản ứng không hợp lệ:", p)
    return sorted(pts)


def tach_token(pt):
    """'2H2+O2->2H2O' -> [('he_so','2'),('chu','H'),('chi_so','2'),('cong',''),...,('mui_ten','')]"""
    ra = []
    for ve_i, ve in enumerate(pt.split("->")):
        if ve_i:
            ra.append(("mui_ten", ""))
        for j, chat in enumerate(ve.split("+")):
            if j:
                ra.append(("cong", ""))
            m = re.match(r"(\d*)(.*)", chat)
            for ch in m.group(1):
                ra.append(("he_so", ch))
            truoc = ""
            for ch in m.group(2):
                ra.append(("chi_so" if ch.isdigit() and truoc and (truoc.isalpha() or truoc in ")]" or truoc.isdigit()) else "chu", ch))
                truoc = ch
        ra.append(("het_chat", ""))
    return ra


class BoMau:
    def __init__(self, cac_o):
        with open(os.path.join(THU_MUC, "mau_chu_viet_tay", "mau.json"), encoding="utf-8") as f:
            ds = json.load(f)["mau"]
        self.mau = {}
        for d in ds:
            o = int(re.search(r"_o(\d)\.png$", d["file"]).group(1))
            if o not in cac_o:
                continue
            anh = cv2.imdecode(np.fromfile(os.path.join(THU_MUC, "mau_chu_viet_tay", d["file"]), np.uint8), cv2.IMREAD_GRAYSCALE)
            if anh is not None:
                self.mau.setdefault((d["kieu"], d["ky_tu"]), []).append((anh, d["tren"], d["duoi"]))

    def lay(self, kieu, ch, rng):
        for k in ([kieu] if kieu else []) + ["hoa", "thuong", "so", "dau"]:
            if (k, ch) in self.mau:
                ds = self.mau[(k, ch)]
                return ds[rng.integers(len(ds))]
        return None


def kieu_cua(loai, ch):
    if ch.isdigit():
        return "so"
    if ch in "()+":
        return "dau"
    return "hoa" if ch.isupper() else "thuong"


def giu_net_but(m, but):
    """Thu nhỏ mẫu làm nét mảnh đi (chỉ số nhỏ gần như mất nét). Bút thật có nét dày như nhau dù chữ to hay nhỏ:
    ước lượng độ dày nét = 2 x diện tích / chu vi, rồi giãn nở (dilate) cho đủ độ dày nét bút."""
    nb = (m > 100).astype(np.uint8)
    if nb.sum() < 3:
        return m
    cts, _ = cv2.findContours(nb, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    chu_vi = sum(cv2.arcLength(c, True) for c in cts)
    day = 2.0 * nb.sum() / max(1.0, chu_vi)
    them = int(round(but - day))
    if them >= 1:
        m = cv2.copyMakeBorder(m, them, them, them, them, cv2.BORDER_CONSTANT, value=0)
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (them + 1, them + 1)))
    return m


def ve_dong(pt, bo, rng):
    """-> (ảnh mực 0..255 nền đen, list khung ký tự) cho một PTHH."""
    hc = rng.uniform(40, 60)  # chiều cao chữ hoa (px)
    rong = int(hc * 2.2 * (len(pt) + 4))
    cao = int(hc * 3.2)
    muc = np.zeros((cao, rong), np.float32)
    chan = int(hc * 1.9)
    x = int(hc * 0.6)
    khung = []
    goc_nghieng = rng.uniform(-4, 4)
    but = hc * rng.uniform(0.045, 0.065)  # độ dày nét bút (px) — như nhau cho chữ to và chỉ số nhỏ

    def dan(m, x0, y_day, ch):
        h, w = m.shape
        y0 = int(y_day - h)
        if x0 + w >= rong or y0 < 0 or y0 + h >= cao:
            return x0
        muc[y0:y0 + h, x0:x0 + w] = np.maximum(muc[y0:y0 + h, x0:x0 + w], m)
        khung.append({"kt": ch, "x": int(x0), "y": int(y0), "w": int(w), "h": int(h)})
        return x0 + w

    def mot_ky_tu(loai, ch):
        nonlocal x
        k = kieu_cua(loai, ch)
        g = bo.lay(k, ch, rng) or (bo.lay("so", ch, rng) if loai == "chi_so" else None)
        if g is None:
            return
        anh, tren, duoi = g
        if loai == "chi_so":  # chỉ số = mẫu chữ số cỡ thường thu nhỏ
            cao_ky_tu = hc * rng.uniform(0.5, 0.62)
            y_day = chan + hc * rng.uniform(0.15, 0.3)
        else:
            cao_ky_tu = max(0.25, tren + duoi) * hc * rng.uniform(0.92, 1.08)
            y_day = chan + duoi * hc + hc * rng.uniform(-0.05, 0.05)
        s = cao_ky_tu / anh.shape[0]
        m = cv2.resize(anh, (max(1, int(anh.shape[1] * s)), max(2, int(cao_ky_tu))), interpolation=cv2.INTER_AREA)
        m = giu_net_but(m, but)
        M = cv2.getRotationMatrix2D((m.shape[1] / 2, m.shape[0] / 2), goc_nghieng + rng.uniform(-2, 2), 1)
        m = cv2.warpAffine(m, M, (m.shape[1], m.shape[0]))
        x = dan(m.astype(np.float32), x, y_day, ch)
        x += int(hc * rng.uniform(0.06, 0.2))

    def mui_ten():
        nonlocal x
        x += int(hc * rng.uniform(0.35, 0.7))
        L = int(hc * rng.uniform(1.1, 1.8))
        y = int(chan - hc * rng.uniform(0.4, 0.55))
        day = max(2, int(hc * rng.uniform(0.05, 0.08)))
        m = np.zeros((cao, rong), np.uint8)
        dy = rng.uniform(-0.06, 0.06) * L
        cv2.line(m, (x, y), (x + L, int(y + dy)), 255, day, cv2.LINE_AA)
        dau = hc * rng.uniform(0.25, 0.4)
        cv2.polylines(m, [np.array([[x + L - dau, y + dy - dau * 0.8], [x + L, y + dy], [x + L - dau, y + dy + dau * 0.8]], np.int32)],
                      False, 255, day, cv2.LINE_AA)
        np.maximum(muc, m.astype(np.float32), out=muc)
        khung.append({"kt": "->", "x": int(x), "y": int(y - dau), "w": int(L), "h": int(2 * dau)})
        x += L + int(hc * rng.uniform(0.35, 0.7))

    for loai, ch in tach_token(pt):
        if loai == "mui_ten":
            mui_ten()
        elif loai == "cong":
            x += int(hc * rng.uniform(0.3, 0.6))
            mot_ky_tu("chu", "+")
            x += int(hc * rng.uniform(0.2, 0.5))
        elif loai == "het_chat":
            continue
        else:
            mot_ky_tu(loai, ch)
    x_cuoi = min(rong, x + int(hc * 0.8))
    return muc[:, :x_cuoi], khung, hc


def len_giay(muc, rng):
    """Mực -> ảnh chụp giấy: nền trắng / kẻ dòng / ô li, màu mực, bóng, nhiễu, nghiêng nhẹ, JPEG."""
    h, w = muc.shape
    giay = np.full((h, w, 3), rng.uniform(225, 250), np.float32) + rng.normal(0, 3, (1, 1, 3))
    kieu = rng.choice(["trang", "ke", "o_li"], p=[0.5, 0.3, 0.2])
    mau_ke = np.array([rng.uniform(170, 215), rng.uniform(170, 210), rng.uniform(150, 200)], np.float32)
    if kieu != "trang":
        buoc = int(rng.uniform(0.45, 0.6) * h) if kieu == "ke" else int(rng.uniform(18, 26))
        lech = int(rng.integers(0, buoc))
        for y in range(lech, h, buoc):
            cv2.line(giay, (0, y), (w, y + int(rng.uniform(-3, 3))), mau_ke.tolist(), 1)
        if kieu == "o_li":
            for xx in range(int(rng.integers(0, buoc)), w, buoc):
                cv2.line(giay, (xx, 0), (xx, h), (mau_ke * 1.05).tolist(), 1)
    mau_muc = np.array([rng.uniform(20, 70), rng.uniform(20, 50), rng.uniform(20, 60)], np.float32)
    if rng.random() < 0.4:
        mau_muc = np.array([rng.uniform(90, 140), rng.uniform(30, 60), rng.uniform(10, 40)], np.float32)  # mực xanh (BGR)
    a = (muc / 255.0)[..., None] * rng.uniform(0.8, 1.0)
    anh = giay * (1 - a) + mau_muc * a
    yy, xx = np.mgrid[0:h, 0:w]
    hx, hy = rng.uniform(-1, 1, 2)
    bong = 1 - rng.uniform(0, 0.25) * np.clip((hx * (xx / w - 0.5) + hy * (yy / h - 0.5)) + 0.5, 0, 1)
    anh = anh * bong[..., None] + rng.normal(0, rng.uniform(2, 6), anh.shape)
    anh = np.clip(anh, 0, 255).astype(np.uint8)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-2, 2), 1)
    anh = cv2.warpAffine(anh, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    if rng.random() < 0.5:
        anh = cv2.GaussianBlur(anh, (3, 3), 0)
    return anh, M


def bo_he_so(pt, rng):
    """~20 % ảnh: bỏ hệ số của vài chất -> PTHH chưa cân bằng (ghi đúng như viết)."""
    if rng.random() >= 0.2 or not re.search(r"(^|\+|->)\d", pt):
        return pt
    return re.sub(r"(^|\+|->)\d+", r"\1", pt)


def main(so_anh=1000, ra="anh_pthh_tay_1000", o_mau="0-9", hat=2026):
    a, b = (int(v) for v in o_mau.split("-"))
    bo = BoMau(set(range(a, b + 1)))
    pts = ds_pthh()
    print(f"{len(pts)} PTHH khác nhau, mẫu từ ô {a}-{b} ({sum(len(v) for v in bo.mau.values())} mẫu)")
    os.makedirs(ra, exist_ok=True)
    rng = np.random.default_rng(hat)
    with open(os.path.join(ra, "nhan.csv"), "w", newline="", encoding="utf-8") as f, \
            open(os.path.join(ra, "khung_ky_tu.jsonl"), "w", encoding="utf-8") as fk:
        w = csv.writer(f)
        w.writerow(["ten_anh", "pthh"])
        for i in range(so_anh):
            pt = bo_he_so(pts[i % len(pts)] if i < len(pts) else pts[rng.integers(len(pts))], rng)
            muc, khung, hc = ve_dong(pt, bo, rng)
            anh, M = len_giay(muc, rng)
            ten = f"tay_{i:04d}.jpg"
            cv2.imencode(".jpg", anh, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(70, 95))])[1].tofile(os.path.join(ra, ten))
            w.writerow([ten, re.sub(r"\+", " + ", pt).replace("->", " -> ")])
            fk.write(json.dumps({"anh": ten, "rong": anh.shape[1], "cao": anh.shape[0], "hc": round(hc, 1),
                                 "ky_tu": khung, "ghi_chu": "khung trước khi xoay nhẹ"}, ensure_ascii=False) + "\n")
            if (i + 1) % 200 == 0:
                print(f"  {i + 1}/{so_anh}")
    print("Xong:", ra)


if __name__ == "__main__":
    so = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    main(so, sys.argv[2] if len(sys.argv) > 2 else "anh_pthh_tay_1000", sys.argv[3] if len(sys.argv) > 3 else "0-9")
