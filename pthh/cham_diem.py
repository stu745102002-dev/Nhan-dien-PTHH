"""
Kiểm thử hàng loạt (giống runTest.py + compareTestResults.py của bài biển số)

1) Chạy nhận diện cho cả thư mục ảnh, ghi ra CSV:
       python cham_diem.py chay  <thu_muc_anh>  ket_qua.csv
   Mỗi dòng CSV:  ten_anh,PTHH_1||PTHH_2||...   (PTHH viết chữ thuần, vd 2H2 + O2 -> 2H2O)

2) So với file nhãn (cùng định dạng, tự gõ tay đáp án đúng):
       python cham_diem.py so_sanh  nhan.csv  ket_qua.csv
   In ra: độ chính xác theo ẢNH (đúng hết mọi PTHH) và theo TỪNG PTHH (precision / recall).

3) Bảng so sánh các CÁCH ĐỌC (đối chiếu mẫu / OCR / kết hợp) trên cùng bộ ảnh — dán thẳng vào báo cáo:
       python cham_diem.py bang  du_lieu/anh_render  du_lieu/anh_render/dap_an.csv
       python cham_diem.py bang  du_lieu/anh_vo_viet_tay  du_lieu/anh_vo_viet_tay/dap_an.csv  doi_chieu ket_hop
"""
import csv
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # để import xu_ly_anh từ mọi thư mục

KIEU_ANH = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")


def chuan(pt):
    """Chuẩn hoá để so sánh: bỏ khoảng trắng, mọi kiểu mũi tên -> '->'."""
    pt = re.sub(r"\s+", "", pt)
    return re.sub(r"→|⟶|=+>?|-+>|⇌|<->|<=>", "->", pt)


def chay(thu_muc, ra):
    import cv2
    from xu_ly_anh import xu_ly_toan_bo

    ds = sorted((e for e in os.scandir(thu_muc) if e.is_file() and e.name.lower().endswith(KIEU_ANH)), key=lambda e: e.name)
    with open(ra, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["ten_anh", "pthh"])
        for e in ds:
            anh = cv2.imread(e.path)
            if anh is None:
                print("Bỏ qua (không đọc được):", e.name)
                continue
            kq, _ = xu_ly_toan_bo(anh)
            cac = [d["phuong_trinh"].replace("→", "->") for d in kq["cac_pthh"]]
            w.writerow([e.name, "||".join(cac)])
            print(f"{e.name}: {' || '.join(cac) or '(không có PTHH)'}")


def doc_csv(duong_dan):
    du_lieu = {}
    with open(duong_dan, encoding="utf-8") as f:
        r = csv.reader(f)
        next(r, None)
        for dong in r:
            if dong:
                du_lieu[dong[0].strip()] = sorted(chuan(x) for x in (dong[1] if len(dong) > 1 else "").split("||") if x.strip())
    return du_lieu


def so_sanh(nhan_csv, ket_qua_csv, in_chi_tiet=True):
    """So kết quả với đáp án. Trả về dict các chỉ số (và in ra nếu in_chi_tiet)."""
    nhan, kq = doc_csv(nhan_csv), doc_csv(ket_qua_csv)
    dung_anh = tp = fp = fn = 0
    for ten, dung in nhan.items():
        doan = kq.get(ten, [])
        if dung == doan:
            dung_anh += 1
        elif in_chi_tiet:
            print(f"✘ {ten}\n    đúng: {dung}\n    đọc : {doan}")
        con = list(doan)
        for x in dung:
            if x in con:
                tp += 1
                con.remove(x)
            else:
                fn += 1
        fp += len(con)
    n = len(nhan)
    # thước đo phụ: đúng các chất, bỏ qua hệ số
    bo_hs = lambda pt: "->".join("+".join(sorted(re.sub(r"^\d+", "", x) for x in ve.split("+"))) for ve in pt.split("->"))
    tp2 = tong = 0
    for ten, dung in nhan.items():
        con = [bo_hs(x) for x in kq.get(ten, [])]
        for x in dung:
            tong += 1
            if bo_hs(x) in con:
                tp2 += 1
                con.remove(bo_hs(x))
    cs = {"anh_dung": dung_anh, "so_anh": n, "pthh_dung": tp, "so_pthh": tp + fn, "bao_sai": fp,
          "precision": tp / max(1, tp + fp), "recall": tp / max(1, tp + fn), "dung_chat": tp2 / max(1, tong)}
    if in_chi_tiet:
        print(f"\nĐúng toàn bộ ảnh: {dung_anh}/{n} = {dung_anh / max(1, n) * 100:.2f}%")
        print(f"Từng PTHH (đúng cả hệ số): precision {cs['precision'] * 100:.2f}%  |  recall {cs['recall'] * 100:.2f}%")
        print(f"Từng PTHH (đúng các chất, bỏ qua hệ số): {tp2}/{tong} = {cs['dung_chat'] * 100:.2f}%")
    return cs


def bang(thu_muc, nhan_csv, cac_che_do=("doi_chieu", "ocr", "ket_hop")):
    """Bảng so sánh các CÁCH ĐỌC trên cùng một bộ ảnh (để đưa vào báo cáo)."""
    import tempfile
    import time
    import xu_ly_anh as X
    dong = []
    for che_do in cac_che_do:
        X.dat_che_do(che_do)
        ra = os.path.join(tempfile.gettempdir(), f"cham_diem_{che_do}.csv")
        t0 = time.time()
        chay(thu_muc, ra)
        giay = time.time() - t0
        cs = so_sanh(nhan_csv, ra, in_chi_tiet=False)
        dong.append((che_do, cs, giay))
    ten = {"doi_chieu": "Chỉ đối chiếu mẫu (không AI)", "ocr": "Chỉ OCR có sẵn", "ket_hop": "Kết hợp + kiểm tra hoá học"}
    print(f"\nBộ ảnh: {thu_muc}  ({dong[0][1]['so_anh']} ảnh, {dong[0][1]['so_pthh']} PTHH)\n")
    print("| Cách đọc | Ảnh đúng hết | PTHH đúng | Precision | Recall | Đúng chất (bỏ hệ số) | Thời gian |")
    print("|---|---|---|---|---|---|---|")
    for che_do, cs, giay in dong:
        print(f"| {ten.get(che_do, che_do)} | {cs['anh_dung']}/{cs['so_anh']} | {cs['pthh_dung']}/{cs['so_pthh']} | "
              f"{cs['precision'] * 100:.1f}% | {cs['recall'] * 100:.1f}% | {cs['dung_chat'] * 100:.1f}% | {giay:.0f} s |")
    return dong


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "chay":
        chay(sys.argv[2], sys.argv[3])
    elif len(sys.argv) == 4 and sys.argv[1] == "so_sanh":
        so_sanh(sys.argv[2], sys.argv[3])
    elif len(sys.argv) >= 4 and sys.argv[1] == "bang":
        bang(sys.argv[2], sys.argv[3], tuple(sys.argv[4:]) or ("doi_chieu", "ocr", "ket_hop"))
    else:
        print(__doc__)
