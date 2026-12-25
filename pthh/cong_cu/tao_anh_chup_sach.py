"""
TẠO ẢNH "CHỤP TRANG SÁCH" CÓ PTHH TỪ PDF (giống ảnh chụp điện thoại một trang tài liệu in).

    python tao_anh_chup_sach.py <thư mục PDF> <chi_tiet.csv của cat_pthh_tu_pdf.py> <thư mục ra> [số ảnh] [rộng px]

Mỗi ảnh: một vùng trang quanh một PTHH (thêm 1–4 dòng chữ trên / dưới, rộng hơn PTHH), rồi giả lập chụp:
  * xoay ±7°, méo phối cảnh, cong nhẹ gáy sách; cắt khung bên trong nên chữ bị cụt ở mép như ảnh thật;
  * IN THẤU mặt sau: một vùng trang khác, lật ngang, rất nhạt và nhoè, nhân vào ảnh;
  * giấy ngả màu, sáng không đều (gradient + tối góc), nhiễu, nhoè nhẹ (lấy nét), nén JPEG.
Đáp án = mọi PTHH nằm TRỌN trong ảnh sau biến đổi. Ảnh bị BỎ nếu có PTHH cụt ở mép, hoặc có dòng mũi tên chưa
gán nhãn lọt vào khung — để đáp án luôn đầy đủ. Ra: anh/*.jpg, nhan.csv, nhan_bo_trang_thai.csv, chi_tiet.csv (khung 4 góc của từng PTHH).
"""
import os as _os, sys as _sys  # thư mục dự án (cha của cong_cu/) để import xu_ly_anh, doi_chieu_mau, cham_diem
DU_AN = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.dirname(_os.path.abspath(__file__)), DU_AN]
import csv
import os
import sys
from collections import defaultdict

import cv2
import numpy as np
import pymupdf as fitz

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cat_pthh_tu_pdf as C  # noqa: E402


def dong_mui_ten(trang):
    """Khung mọi dòng có mũi tên dạng ký tự trên trang (kể cả dòng không cắt được thành PTHH)."""
    ra = []
    for d in C.ghep_dong(C.cac_span(trang)):
        if any(a in s["t"] for s in d["ds"] for a in C.MUI_TEN):
            ra.append((min(s["x0"] for s in d["ds"]), d["y0"], max(s["x1"] for s in d["ds"]), d["y1"]))
    return ra


def doc_pixmap(trang, rect, dpi):
    pix = trang.get_pixmap(clip=rect, dpi=dpi, colorspace=fitz.csRGB)
    a = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3]
    return cv2.cvtColor(a, cv2.COLOR_RGB2BGR)


def tao_mot_anh(doc, trang_so, chinh, cung_trang, doc_khac, rng, rong_ra, dpi=220):
    trang = doc[trang_so - 1]
    x0, y0, x1, y1 = chinh["khung"]
    co = max(8.0, (y1 - y0) / 1.6)  # ~ cỡ chữ (pt)
    # vùng lấy: rộng hơn PTHH, thêm vài dòng trên / dưới, lệch ngẫu nhiên
    rong = max(x1 - x0, 1) * rng.uniform(1.15, 1.9) + rng.uniform(20, 120)
    cx = (x0 + x1) / 2 + rng.uniform(-0.2, 0.2) * (x1 - x0)
    tren = co * rng.uniform(1.5, 5.5)
    duoi = co * rng.uniform(1.5, 5.5)
    R = fitz.Rect(cx - rong / 2, y0 - tren, cx + rong / 2, y1 + duoi) & trang.rect
    anh = doc_pixmap(trang, R, dpi)
    s = dpi / 72.0
    h, w = anh.shape[:2]

    # in thấu: vùng trang khác, lật ngang, nhạt + nhoè
    tk = doc_khac[int(rng.integers(len(doc_khac)))]
    Rk = fitz.Rect(R)
    if Rk.y1 > tk.rect.y1:
        Rk.y0, Rk.y1 = max(0, tk.rect.y1 - R.height), tk.rect.y1
    sau = doc_pixmap(tk, Rk & tk.rect, dpi)
    sau = cv2.resize(cv2.flip(sau, 1), (w, h))
    sau = cv2.GaussianBlur(cv2.cvtColor(sau, cv2.COLOR_BGR2GRAY), (0, 0), rng.uniform(0.8, 2.0)).astype(np.float32) / 255
    a = rng.uniform(0.08, 0.28)
    anh = anh.astype(np.float32) * (1 - a * (1 - sau))[..., None]

    # giấy ngả màu
    anh *= np.array([rng.uniform(0.86, 0.95), rng.uniform(0.90, 0.97), rng.uniform(0.93, 1.0)], np.float32)

    # phối cảnh + xoay: ảnh đích lớn hơn, sau đó cắt khung bên trong
    goc = np.radians(rng.uniform(-7, 7))
    cg, sg = np.cos(goc), np.sin(goc)
    tam = np.array([w / 2, h / 2])
    goc4 = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    lech = rng.uniform(-0.06, 0.06, (4, 2)) * np.array([w, h])
    dich = []
    for (px, py), (lx, ly) in zip(goc4, lech):
        vx, vy = px - tam[0], py - tam[1]
        dich.append([tam[0] + cg * vx - sg * vy + lx, tam[1] + sg * vx + cg * vy + ly])
    dich = np.array(dich, np.float32)
    dich -= dich.min(axis=0)
    W2, H2 = int(dich[:, 0].max()) + 1, int(dich[:, 1].max()) + 1
    M = cv2.getPerspectiveTransform(goc4, dich)
    nen = np.array([rng.uniform(60, 120)] * 3, np.float32)
    anh = cv2.warpPerspective(anh, M, (W2, H2), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=nen.tolist())
    # cong gáy sách: dịch dọc theo hình sin
    A = rng.uniform(0, 0.012) * H2
    yy, xx = np.mgrid[0:H2, 0:W2].astype(np.float32)
    anh = cv2.remap(anh, xx, yy + A * np.sin(np.pi * xx / W2), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    # cắt khung bên trong (bỏ viền nền) + cắt thêm ngẫu nhiên để chữ cụt ở mép
    trong_x0 = max(dich[0, 0], dich[3, 0]); trong_x1 = min(dich[1, 0], dich[2, 0])
    trong_y0 = max(dich[0, 1], dich[1, 1]) + A; trong_y1 = min(dich[2, 1], dich[3, 1]) - A
    cx0 = int(trong_x0 + rng.uniform(0, 0.08) * (trong_x1 - trong_x0))
    cx1 = int(trong_x1 - rng.uniform(0, 0.08) * (trong_x1 - trong_x0))
    cy0 = int(trong_y0 + rng.uniform(0, 0.06) * (trong_y1 - trong_y0))
    cy1 = int(trong_y1 - rng.uniform(0, 0.06) * (trong_y1 - trong_y0))
    if cx1 - cx0 < 50 or cy1 - cy0 < 30:
        return None
    anh = anh[cy0:cy1, cx0:cx1]
    H3, W3 = anh.shape[:2]

    # sáng không đều + tối góc + nhiễu + nhoè
    yy, xx = np.mgrid[0:H3, 0:W3].astype(np.float32)
    hx, hy = rng.uniform(-1, 1, 2)
    sang = 1 - rng.uniform(0.05, 0.3) * np.clip(hx * (xx / W3 - 0.5) + hy * (yy / H3 - 0.5) + 0.5, 0, 1)
    sang *= 1 - rng.uniform(0, 0.18) * (((xx / W3 - 0.5) ** 2 + (yy / H3 - 0.5) ** 2) * 2)
    anh = anh * sang[..., None] + rng.normal(0, rng.uniform(1.5, 5), anh.shape)
    anh = np.clip(anh, 0, 255).astype(np.uint8)
    anh = cv2.GaussianBlur(anh, (0, 0), rng.uniform(0.3, 1.2))
    k = rong_ra / W3
    anh = cv2.resize(anh, (rong_ra, max(20, int(H3 * k))), interpolation=cv2.INTER_AREA)

    # PTHH nào nằm TRỌN trong ảnh (biến đổi khung 4 góc qua đúng các phép trên)
    trong, cat = [], []
    for p in cung_trang:
        a0, b0, a1, b1 = p["khung"]
        q = np.array([[(a0 - R.x0) * s, (b0 - R.y0) * s], [(a1 - R.x0) * s, (b0 - R.y0) * s],
                      [(a1 - R.x0) * s, (b1 - R.y0) * s], [(a0 - R.x0) * s, (b1 - R.y0) * s]], np.float32)
        q = cv2.perspectiveTransform(q[None], M)[0]
        q[:, 1] += A * np.sin(np.pi * q[:, 0] / W2)
        q -= [cx0, cy0]
        q *= k
        hh, ww = anh.shape[:2]
        if (q[:, 0] >= 1).all() and (q[:, 0] <= ww - 2).all() and (q[:, 1] >= 1).all() and (q[:, 1] <= hh - 2).all():
            trong.append((p, q))
        elif (q[:, 0].max() > 0 and q[:, 0].min() < ww and q[:, 1].max() > 0 and q[:, 1].min() < hh):
            cat.append(p)
    if not any(p is chinh for p, _ in trong) or cat:  # có PTHH bị cụt ở mép -> bỏ (đáp án không rõ ràng)
        return None
    # dòng có mũi tên KHÔNG thuộc PTHH đã gán nhãn mà lọt vào ảnh (dù một phần) -> bỏ ảnh (đáp án sẽ thiếu)
    def trung(b, p):
        a0, b0, a1, b1 = p["khung"]
        ix = max(0, min(b[2], a1) - max(b[0], a0)); iy = max(0, min(b[3], b1) - max(b[1], b0))
        return ix * iy >= 0.3 * (b[2] - b[0]) * (b[3] - b[1])
    hh, ww = anh.shape[:2]
    for b in dong_mui_ten(trang):
        if any(trung(b, p) for p in cung_trang):
            continue
        q = np.array([[(b[0] - R.x0) * s, (b[1] - R.y0) * s], [(b[2] - R.x0) * s, (b[1] - R.y0) * s],
                      [(b[2] - R.x0) * s, (b[3] - R.y0) * s], [(b[0] - R.x0) * s, (b[3] - R.y0) * s]], np.float32)
        q = cv2.perspectiveTransform(q[None], M)[0]
        q -= [cx0, cy0]
        q *= k
        if q[:, 0].max() > 0 and q[:, 0].min() < ww and q[:, 1].max() > 0 and q[:, 1].min() < hh:
            return None
    return anh, trong, cat


def main(thu_muc_pdf, chi_tiet, ra, so_anh=None, rong_ra=1400, hat=2026):
    rng = np.random.default_rng(hat)
    rows = list(csv.DictReader(open(chi_tiet, encoding="utf-8")))
    theo_trang = defaultdict(list)
    for r in rows:
        r["khung"] = tuple(float(r[k]) for k in ("x0", "y0", "x1", "y1"))
        theo_trang[(r["tai_lieu"], int(r["trang"]))].append(r)
    duong = {f: os.path.join(g, f) for g, _, fs in os.walk(thu_muc_pdf) for f in fs if f.lower().endswith(".pdf")}
    os.makedirs(os.path.join(ra, "anh"), exist_ok=True)
    chon = list(range(len(rows)))
    if so_anh and so_anh < len(rows):
        chon = sorted(int(v) for v in rng.choice(len(rows), so_anh, replace=False))
    mo = {}
    f1 = open(os.path.join(ra, "nhan.csv"), "w", newline="", encoding="utf-8")
    f2 = open(os.path.join(ra, "nhan_bo_trang_thai.csv"), "w", newline="", encoding="utf-8")
    f3 = open(os.path.join(ra, "chi_tiet.csv"), "w", newline="", encoding="utf-8")
    g1, g2, g3 = csv.writer(f1), csv.writer(f2), csv.writer(f3)
    g1.writerow(["ten_anh", "pthh"]); g2.writerow(["ten_anh", "pthh"])
    g3.writerow(["ten_anh", "tai_lieu", "trang", "so_pthh", "pthh", "khung_4_goc_px", "pthh_bi_cat", "anh_cat_sat_goc"])
    so = 0
    for i in chon:
        r = rows[i]
        if r["tai_lieu"] not in mo:
            d = fitz.open(duong[r["tai_lieu"]])
            mo[r["tai_lieu"]] = (d, [d[int(j)] for j in rng.choice(len(d), min(30, len(d)), replace=False)])
        d, khac = mo[r["tai_lieu"]]
        kq = None
        for _ in range(4):  # khung ngẫu nhiên có thể làm cụt PTHH bên cạnh -> thử lại với khung / góc khác
            kq = tao_mot_anh(d, int(r["trang"]), r, theo_trang[(r["tai_lieu"], int(r["trang"]))], khac, rng, rong_ra)
            if kq is not None:
                break
        if kq is None:
            continue
        anh, trong, cat = kq
        trong.sort(key=lambda t: t[1][:, 1].mean())
        so += 1
        ten = f"chup_{so:04d}.jpg"
        cv2.imencode(".jpg", anh, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(72, 90))])[1].tofile(os.path.join(ra, "anh", ten))
        g1.writerow([ten, "||".join(p["nhan"] for p, _ in trong)])
        g2.writerow([ten, "||".join(p["pthh_kiem_tra"].replace(" → ", " -> ") for p, _ in trong)])
        g3.writerow([ten, r["tai_lieu"], r["trang"], len(trong), "||".join(p["nhan"] for p, _ in trong),
                     ";".join(" ".join(f"{v:.0f}" for v in q.ravel()) for _, q in trong),
                     "||".join(p["nhan"] for p in cat), r["ten_anh"]])
        if so % 100 == 0:
            print(f"  {so} ảnh", flush=True)
    for f in (f1, f2, f3):
        f.close()
    print("Xong:", so, "ảnh ->", ra)


if __name__ == "__main__":
    a = sys.argv
    main(a[1], a[2], a[3], int(a[4]) if len(a) > 4 else None, int(a[5]) if len(a) > 5 else 1400)
