"""
ĐƯỜNG CONG HỌC: độ chính xác thay đổi thế nào khi tăng số mẫu viết tay mỗi ký tự (chế độ đối chiếu mẫu, không AI).

Cách dùng:
    python ve_duong_cong_hoc.py  <thư mục ảnh PTHH viết tay>  <file đáp án .csv>
    vd:  python ve_duong_cong_hoc.py ../du_lieu/anh_chep_tay ../du_lieu/anh_chep_tay/dap_an.csv
    (Thonny: View -> Program arguments, gõ  ../du_lieu/anh_chep_tay ../du_lieu/anh_chep_tay/dap_an.csv  rồi bấm Run)

Ảnh dùng để chấm PHẢI khác ảnh phiếu mẫu (chép PTHH trong phieu_pthh_de_chep.pdf), nếu không con số sẽ đẹp giả.
In ra bảng và lưu biểu đồ duong_cong_hoc.png:
  * PTHH đúng hoàn toàn (giống cham_diem.py: so sau khi bỏ khoảng trắng, đổi mũi tên về '->')
  * % ký tự đúng = 1 - (số ký tự sai / tổng ký tự đáp án), tính bằng khoảng cách Levenshtein:
    nhạy hơn, thấy được tiến bộ ngay cả khi PTHH chưa đúng trọn.
"""
import os as _os, sys as _sys  # thư mục dự án (cha của cong_cu/) để import xu_ly_anh, doi_chieu_mau, cham_diem
DU_AN = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.dirname(_os.path.abspath(__file__)), DU_AN]
import os
import sys
import time

os.environ["PTHH_CHE_DO"] = "doi_chieu"  # đo riêng phần đối chiếu mẫu (không AI)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import doi_chieu_mau as D  # noqa: E402
import cham_diem as K  # noqa: E402
import xu_ly_anh as X  # noqa: E402

CAC_MUC = [0, 1, 2, 3, 5, 10, None]  # 0 = chỉ mẫu font in; None = mọi mẫu viết tay


def levenshtein(a, b):
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        truoc, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            truoc, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, truoc + (ca != cb))
    return d[-1]


def cham(ket_qua, nhan):
    """ket_qua, nhan: dict tên ảnh -> list PTHH đã chuẩn hoá. -> (đúng, tổng PTHH, % ký tự đúng)."""
    dung = tong = sai_kt = tong_kt = 0
    for ten, ds_dung in nhan.items():
        doc = list(ket_qua.get(ten, []))
        con_lai = []
        for pt in ds_dung:  # lượt 1: ghép các PTHH đọc đúng hoàn toàn
            tong += 1
            tong_kt += len(pt)
            if pt in doc:
                dung += 1
                doc.remove(pt)
            else:
                con_lai.append(pt)
        for pt in con_lai:  # lượt 2: PTHH sai -> ghép với kết quả đọc gần nhất còn lại, đếm số ký tự sai
            if doc:
                k = min(range(len(doc)), key=lambda i: levenshtein(doc[i], pt))
                sai_kt += min(len(pt), levenshtein(doc[k], pt))
                doc.pop(k)
            else:
                sai_kt += len(pt)
    return dung, tong, 100.0 * (1 - sai_kt / max(1, tong_kt))


def chay(thu_muc, nhan_csv):
    nhan = K.doc_csv(nhan_csv)
    anh = {}
    for ten in nhan:
        p = os.path.join(thu_muc, ten)
        if os.path.exists(p):
            anh[ten] = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
        else:
            print("Thiếu ảnh:", p)
    nhan = {k: v for k, v in nhan.items() if k in anh}
    if not nhan:
        print("Không có ảnh nào khớp với file đáp án.")
        return
    co_tay = os.path.exists(os.path.join(D.THU_MUC_MAU_TAY, "mau.json"))
    if not co_tay:
        print("Chưa có mau_chu_viet_tay/mau.json -> chạy cat_mau_viet_tay.py trước. Chỉ đo được mức 0 (font in).")
    hang = []
    for muc in CAC_MUC:
        if muc != 0 and not co_tay:
            break
        D.CHE_DO_MAU = "in" if muc == 0 else "ca_hai"
        D.SO_MAU_TAY = muc
        D.bo_mau.cache_clear()
        X.nhi_phan_trang.__globals__["_BO_NHO_TRANG"].clear()
        t0 = time.time()
        kq = {}
        for ten, a in anh.items():
            r, _ = X.xu_ly_toan_bo(a)
            # PTHH hợp lệ + dòng "đọc chưa chắc" (khung cam trên giao diện): dòng chưa chắc không bao giờ khớp
            # đáp án trọn vẹn, nhưng vẫn được tính số ký tự đúng
            kq[ten] = [K.chuan(d["phuong_trinh"].replace("→", "->")) for d in r["cac_dong"]
                       if d.get("loai") in ("PTHH", "pthh_chua_ro") and d.get("phuong_trinh")]
        dung, tong, pt_kt = cham(kq, nhan)
        nhan_muc = "chỉ font in" if muc == 0 else ("tất cả" if muc is None else f"{muc} mẫu/ký tự")
        hang.append((nhan_muc, dung, tong, pt_kt, time.time() - t0))
        print(f"{nhan_muc:>14}: PTHH đúng {dung}/{tong} ({100 * dung / tong:.1f}%), ký tự đúng {pt_kt:.1f}%  "
              f"[{time.time() - t0:.0f} s]")
    print("\n| Mẫu viết tay | PTHH đúng | % PTHH đúng | % ký tự đúng |\n|---|---|---|---|")
    for nm, d, t, kt, _ in hang:
        print(f"| {nm} | {d}/{t} | {100 * d / t:.1f}% | {kt:.1f}% |")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=120)
        xs = range(len(hang))
        ax.plot(xs, [100 * d / t for _, d, t, _, _ in hang], "o-", color="#2a6fdb", label="% PTHH đúng hoàn toàn")
        ax.plot(xs, [kt for *_, kt, _ in hang], "s--", color="#e08a00", label="% ký tự đúng")
        ax.set_xticks(list(xs), [h[0] for h in hang], rotation=20)
        ax.set_ylim(0, 100)
        ax.set_ylabel("%")
        ax.set_title("Độ chính xác theo số mẫu viết tay (đối chiếu mẫu)")
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right", fontsize=8)
        fig.tight_layout()
        fig.savefig("duong_cong_hoc.png")
        print("\nĐã lưu biểu đồ duong_cong_hoc.png")
    except Exception as e:  # noqa: BLE001
        print("Không vẽ được biểu đồ:", e)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(__doc__)
    else:
        chay(sys.argv[1], sys.argv[2])
