"""
TẠO BỘ ẢNH NHOÈ (để thử bước khử nhoè khu_nhoe.py) từ một thư mục ảnh có đáp án.

    python tao_anh_nhoe.py  <thư mục ảnh>  <file đáp án .csv>  <thư mục ra>  [số ảnh tối đa]
    vd: python tao_anh_nhoe.py ../du_lieu/anh_render ../du_lieu/anh_render/dap_an.csv anh_nhoe_render
        python tao_anh_nhoe.py anh_pthh_tay_1000 anh_pthh_tay_1000/nhan.csv anh_nhoe_viet_tay 200

Tạo 6 thư mục con, mỗi thư mục một mức nhoè, kèm nhan.csv (chép từ đáp án gốc):
  nhoe_nhe        lọc Gaussian σ = 1            (lấy nét hơi sai)
  nhoe_vua        lọc Gaussian σ = 2
  nhoe_nang       lọc Gaussian σ = 3
  rung_9          rung tay ngang, vệt dài 9 px  (nhân chập với đoạn thẳng)
  rung_15         rung tay ngang, vệt dài 15 px
  rung_ngau_nhien rung tay hướng ngẫu nhiên 0–180°, vệt 7–15 px, thêm nhiễu (σ nhiễu = 5) như ảnh chụp thật
Chấm:  python cham_diem.py bang anh_nhoe_render/nhoe_vua anh_nhoe_render/nhoe_vua/nhan.csv doi_chieu
       (đặt PTHH_KHU_NHOE=0 để chấm khi TẮT khử nhoè, so sánh trước / sau)
"""
import os as _os, sys as _sys  # thư mục dự án (cha của cong_cu/) để import xu_ly_anh, doi_chieu_mau, cham_diem
DU_AN = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.dirname(_os.path.abspath(__file__)), DU_AN]
import csv
import os
import shutil
import sys

import cv2
import numpy as np

KIEU_ANH = (".jpg", ".jpeg", ".png", ".bmp")


def vet_rung(L, goc):
    co = L + 2 + (L + 1) % 2
    k = np.zeros((co, co), np.float32)
    c = co // 2
    dx, dy = (L - 1) / 2 * np.cos(np.radians(goc)), (L - 1) / 2 * np.sin(np.radians(goc))
    cv2.line(k, (int(round(c - dx)), int(round(c - dy))), (int(round(c + dx)), int(round(c + dy))), 1.0, 1, cv2.LINE_AA)
    return k / k.sum()


def cac_muc(rng):
    return {
        "nhoe_nhe": lambda a: cv2.GaussianBlur(a, (0, 0), 1),
        "nhoe_vua": lambda a: cv2.GaussianBlur(a, (0, 0), 2),
        "nhoe_nang": lambda a: cv2.GaussianBlur(a, (0, 0), 3),
        "rung_9": lambda a: cv2.filter2D(a, -1, vet_rung(9, 0)),
        "rung_15": lambda a: cv2.filter2D(a, -1, vet_rung(15, 0)),
        "rung_ngau_nhien": lambda a: np.clip(
            cv2.filter2D(a, -1, vet_rung(int(rng.integers(7, 16)), float(rng.uniform(0, 180)))).astype(np.float32)
            + rng.normal(0, 5, a.shape), 0, 255).astype(np.uint8),
    }


def main(vao, dap_an, ra, toi_da=None):
    rng = np.random.default_rng(2026)
    with open(dap_an, encoding="utf-8-sig") as f:
        dong = list(csv.reader(f))
    dau, dong = dong[0], [d for d in dong[1:] if d and os.path.exists(os.path.join(vao, d[0]))]
    if toi_da:
        dong = dong[:toi_da]
    for ten_muc, lam in cac_muc(rng).items():
        d = os.path.join(ra, ten_muc)
        os.makedirs(d, exist_ok=True)
        for r in dong:
            a = cv2.imdecode(np.fromfile(os.path.join(vao, r[0]), np.uint8), cv2.IMREAD_COLOR)
            if a is None:
                continue
            ok, buf = cv2.imencode(os.path.splitext(r[0])[1] or ".png", lam(a))
            buf.tofile(os.path.join(d, r[0]))
        with open(os.path.join(d, "nhan.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(dau)
            w.writerows(dong)
        print(f"  {ten_muc}: {len(dong)} ảnh")
    print("Xong:", ra)


if __name__ == "__main__":
    if len(sys.argv) < 4:
        print(__doc__)
    else:
        main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else None)
