"""
CẮT TỪNG PHƯƠNG TRÌNH HOÁ HỌC TỪ TÀI LIỆU PDF (có lớp chữ) -> ảnh PNG + đáp án.

    python cat_pthh_tu_pdf.py <thư mục PDF> <thư mục ra> [dpi]
    (đặt file này cạnh chay_giao_dien.py / xu_ly_anh.py của dự án; cần: pip install pymupdf)

Cách làm (không AI):
  1. PyMuPDF đọc từng đoạn chữ (span): nội dung, khung, cỡ chữ, đường chân chữ.
  2. Ghép span thành DÒNG theo toạ độ dọc (chỉ số dưới / trên nhỏ và lệch dọc vẫn vào cùng dòng).
  3. Dòng là PTHH khi:
       a) có mũi tên dạng ký tự (→ ⟶ ⇌ ...), hoặc
       b) có một KHOẢNG TRỐNG RỘNG giữa hai cụm chữ và trong khoảng trống có HÌNH VẼ nằm ngang (mũi tên vẽ bằng
          đường/ảnh, như giáo trình Langara, Cao đẳng) — chèn '→' vào chỗ đó;
     và chuỗi (bỏ trạng thái (s)(aq)(g)(l), bỏ điện tích) qua được kiểm tra hoá học la_pthh / la_chuoi của dự án.
  4. Bỏ số thứ tự đầu dòng ('9.', 'a)') và ghi chú cuối ('(unbalanced)'); cắt đúng vùng PTHH, kể cả điều kiện
     phản ứng ghi trên/dưới mũi tên; xuất ảnh dpi chọn (mặc định 200).
Ra:  <ra>/<mã tài liệu>/<mã>_p<trang>_<k>.png,  <ra>/nhan.csv (ten_anh,pthh — dùng được cho cham_diem.py và giao diện),
     <ra>/chi_tiet.csv (tài liệu, trang, khung, chuỗi gốc, có trạng thái/ion, hợp lệ, cân bằng, giấy phép).
"""
import os as _os, sys as _sys  # thư mục dự án (cha của cong_cu/) để import xu_ly_anh, doi_chieu_mau, cham_diem
DU_AN = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.dirname(_os.path.abspath(__file__)), DU_AN]
import csv
import os
import re
import sys

import pymupdf as fitz

sys.path.insert(0, os.environ.get("PTHH_DU_AN", DU_AN))  # thư mục chứa xu_ly_anh.py
import xu_ly_anh as X  # noqa: E402

MUI_TEN = "→⟶⇌⇄⇀⟷↔⟹⇒⇆⥂⥄\uf0e0\uf0e8\uf0ae\uf0de\uf0f0\uf0ab"  # + mũi tên font Wingdings/Symbol (vùng mã riêng)
TRANG_THAI = re.compile(r"\((?:s|l|g|aq|ℓ|r|k|dd|đặc|loãng|đặc nóng|đ|t°?)\)", re.I)
SO_THU_TU = re.compile(r"^(?:\(?[0-9]{1,3}[.)]|\(?[a-hA-H][.)]|[•\-–])$")
GIAY_PHEP = {
    "01": "CC BY-NC-SA (BCcampus)", "06": "CC BY-NC-SA (Langara)", "05": "OpenStax — xem hạn chế dùng cho AI",
    "10": "OpenStax — xem hạn chế dùng cho AI", "09": "Quyền dùng chưa xác minh (CPD)", "08": "Quyền dùng chưa xác minh (HaUI)",
    "11": "CC BY (BJOC)", "12": "CC BY (BJOC)",
}


def cac_span(trang):
    ra = []
    for b in trang.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            for s in l["spans"]:
                t = s["text"]
                if t.strip():
                    x0, y0, x1, y1 = s["bbox"]
                    ra.append({"t": t, "x0": x0, "y0": y0, "x1": x1, "y1": y1, "co": s["size"], "chan": s["origin"][1]})
    return ra


def ghep_dong(spans):
    """Gộp span thành dòng theo ĐƯỜNG CHÂN CHỮ (khung chữ của hai dòng sát nhau hay chồng lên nhau):
    span cùng dòng nếu chân chữ lệch <= 0.6 cỡ chữ chính của dòng (chỉ số dưới thấp ~0.3, chỉ số trên cao ~0.4)."""
    spans = sorted(spans, key=lambda s: (-s["co"], s["chan"]))  # span chữ lớn tạo dòng trước
    dong = []
    for s in spans:
        tot = None
        for d in dong:
            if abs(s["chan"] - d["chan"]) <= 0.6 * d["co"] and s["co"] <= d["co"] * 1.05:
                if tot is None or abs(s["chan"] - d["chan"]) < abs(s["chan"] - tot["chan"]):
                    tot = d
        if tot is None:
            dong.append({"ds": [s], "chan": s["chan"], "co": s["co"], "y0": s["y0"], "y1": s["y1"]})
        else:
            tot["ds"].append(s)
    for d in dong:
        d["ds"].sort(key=lambda s: s["x0"])
        d["y0"], d["y1"] = min(s["y0"] for s in d["ds"]), max(s["y1"] for s in d["ds"])
    return sorted(dong, key=lambda d: d["chan"])


def tach_tu(dong):
    """Span -> danh sách 'mảnh' có đánh dấu chỉ số dưới (_) / trên (^) theo cỡ chữ và đường chân chữ."""
    co_chinh = max(s["co"] for s in dong["ds"])
    chan_chinh = max((s for s in dong["ds"] if s["co"] >= 0.9 * co_chinh), key=lambda s: s["x1"] - s["x0"])["chan"]
    ra = []
    for s in dong["ds"]:
        kieu = ""
        if s["co"] < 0.85 * co_chinh:
            kieu = "_" if s["chan"] > chan_chinh - 0.05 * co_chinh else "^"
        ra.append(dict(s, kieu=kieu))
    return ra, co_chinh


def chuoi_dong(manh, co):
    """Ghép mảnh thành chuỗi: chỉ số dưới dính liền chữ trước; khoảng cách lớn -> dấu cách."""
    out, truoc = "", None
    for m in manh:
        t = m["t"]
        if m["kieu"] == "_":
            out = out.rstrip() + t.strip()
        elif m["kieu"] == "^":
            out = out.rstrip() + "^" + t.strip().replace(" ", "")
        else:
            if truoc is not None and m["x0"] - truoc["x1"] > 0.15 * co and not out.endswith(" "):
                out += " "
            out += t
        truoc = m
    return re.sub(r"\s+", " ", out).strip()


def hinh_ngang(trang):
    """Các khung hình vẽ nằm ngang (đường thẳng / mũi tên vẽ) và ảnh nhỏ dẹt trên trang."""
    ra = []
    for d in trang.get_drawings():
        r = d["rect"]
        if r.width >= 8 and r.height <= max(6, 0.35 * r.width):
            ra.append(r)
    for im in trang.get_image_info():
        r = fitz.Rect(im["bbox"])
        if 8 <= r.width <= 120 and r.height <= 0.6 * r.width:
            ra.append(r)
    return ra


def chuan_nhan(s):
    """Chuỗi PTHH gốc -> dạng nhãn của dự án: 'A + B -> C + D' (giữ trạng thái/ion trong bản gốc ở chi_tiet.csv)."""
    s = s.replace("−", "-").replace("–", "-")
    for a in MUI_TEN:
        s = s.replace(a, " -> ")
    s = re.sub(r"\s*->\s*", " -> ", s)
    s = re.sub(r"\s*\+\s*(?![^()]*\))", " + ", s)
    s = re.sub(r"\s+", " ", s).strip()
    # bỏ dấu cách bên trong một chất ('CH3 OH' -> 'CH3OH', '2 NaHCO3' -> '2NaHCO3')
    return " -> ".join(" + ".join(c.replace(" ", "") for c in v.split(" + ")) for v in s.split(" -> "))


def kiem_tra(nhan):
    """Bỏ trạng thái, điện tích, dấu cách trong chất -> chạy la_pthh / la_chuoi / cân bằng của dự án."""
    s = TRANG_THAI.sub("", nhan)
    co_ion = "^" in s
    s = re.sub(r"\^\(?[0-9n]*\^?[+\-]\)?", "", s)
    ve = [v.strip() for v in s.split("->")]
    if len(ve) < 2 or not all(ve):
        return False, False, co_ion, s
    chat = [re.sub(r"\s+", "", c) for v in ve for c in v.split(" + ")]
    if not all(chat):
        return False, False, co_ion, s
    pt = " → ".join(" + ".join(re.sub(r"\s+", "", c) for c in v.split(" + ")) for v in ve)
    hop = X.la_pthh(pt)[0] if len(ve) == 2 else X.la_chuoi(pt)
    cb = bool(len(ve) == 2 and hop and X.kiem_tra_can_bang(pt))
    return bool(hop), cb, co_ion, pt


def cat_tai_lieu(duong, ma, ra, dpi, ghi, ghi_ct):
    doc = fitz.open(duong)
    so = 0
    for ip, trang in enumerate(doc):
        spans = cac_span(trang)
        if not spans:
            continue
        hinh = None
        cac_dong = ghep_dong(spans)
        for dong in cac_dong:
            manh, co = tach_tu(dong)
            # bỏ số thứ tự đầu dòng
            while manh and SO_THU_TU.match(manh[0]["t"].strip()):
                manh = manh[1:]
            # bỏ ghi chú cuối dòng: chữ thường dài, trong ngoặc như "(unbalanced)"
            while manh and re.fullmatch(r"\(?[a-zA-Zà-ỹ ]{4,}\)?[.,;:]?", manh[-1]["t"].strip()) \
                    and not TRANG_THAI.fullmatch(manh[-1]["t"].strip()):
                manh = manh[:-1]
            # bỏ phần nhiệt hoá học / ghi chú phía sau: "ΔH = ...", "DX−Y = ...", "K = ..."
            for k, m in enumerate(manh):
                if re.match(r"^\s*(Δ|∆|D[A-Z]|K\s*=|E°)", m["t"]):
                    manh = manh[:k]
                    break
            # bỏ chữ thường đứng trước công thức ("sublimation of", "• Bond energy ...:")
            while manh and (re.fullmatch(r"[•·]?\s*[a-zà-ỹ][a-zà-ỹ,\- ]*[:,]?\s*", manh[0]["t"])
                            or re.fullmatch(r"\s*[A-ZĐ][a-zà-ỹ]*( [a-zà-ỹ]+)*\s*:\s*", manh[0]["t"])):  # "Ví dụ:", "Example:"
                manh = manh[1:]
            if manh and re.match(r"\s*[A-ZĐ][a-zà-ỹ]*( [a-zà-ỹ]+)*\s*:\s*\S", manh[0]["t"]):  # "Ví dụ: ZnCl2" chung 1 span
                m0 = manh[0]
                bo, con = m0["t"].split(":", 1)
                con_tr = con.lstrip()
                ti = (len(m0["t"]) - len(con_tr)) / max(1, len(m0["t"]))  # dời mép trái theo tỉ lệ số ký tự đã bỏ
                manh = [dict(m0, t=con_tr, x0=m0["x0"] + ti * (m0["x1"] - m0["x0"]) - 0.5 * m0["co"])] + manh[1:]
            if len(manh) < 2:
                continue
            chuoi = chuoi_dong(manh, co)
            if "?" in chuoi or ";" in chuoi or len(chuoi) > 160 or re.search(r"\s\([a-h]\)\s", chuoi):
                continue  # câu hỏi bỏ trống / nhiều PTHH trên một dòng (đáp án bài tập)
            khung_mt = None
            if not any(a in chuoi for a in MUI_TEN):
                # mũi tên vẽ: khoảng trống rộng nhất giữa hai mảnh liền nhau + hình ngang nằm trong đó
                if not re.search(r"[A-Z][a-z]?\d", chuoi):
                    continue
                kc = [(manh[k + 1]["x0"] - manh[k]["x1"], k) for k in range(len(manh) - 1)]
                g, k = max(kc)
                if g < 1.2 * co:
                    continue
                if hinh is None:
                    hinh = hinh_ngang(trang)
                yd = (dong["y0"] + dong["y1"]) / 2
                trong = [r for r in hinh if r.x0 >= manh[k]["x1"] - 2 and r.x1 <= manh[k + 1]["x0"] + 2
                         and r.y0 - 0.9 * co <= yd <= r.y1 + 0.9 * co]
                if not trong:
                    continue
                khung_mt = trong[0]
                for r in trong[1:]:
                    khung_mt |= r
                chuoi = chuoi_dong(manh[:k + 1], co) + " → " + chuoi_dong(manh[k + 1:], co)
            nhan = chuan_nhan(chuoi)
            hop, cb, co_ion, pt = kiem_tra(nhan)
            if not hop:
                continue
            r = fitz.Rect(min(m["x0"] for m in manh), min(m["y0"] for m in manh),
                          max(m["x1"] for m in manh), max(m["y1"] for m in manh))
            if khung_mt is not None:
                r |= khung_mt
            # điều kiện phản ứng in nhỏ ngay trên/dưới mũi tên (dòng khác): gộp vào nếu nằm trong bề ngang vùng PTHH
            # điều kiện phản ứng (chữ nhỏ ngay trên/dưới MŨI TÊN, không rộng hơn mũi tên nhiều)
            mt = khung_mt
            if mt is None:
                for m in manh:
                    if any(a in m["t"] for a in MUI_TEN):
                        mt = fitz.Rect(m["x0"], m["y0"], m["x1"], m["y1"])
                        break
            if mt is not None:
                for d2 in cac_dong:  # chữ nhỏ (dòng toàn chữ nhỏ) nằm ngay trên / dưới MŨI TÊN
                    if d2 is dong or d2["co"] >= 0.85 * co:
                        continue
                    for z in d2["ds"]:
                        cx = (z["x0"] + z["x1"]) / 2
                        if mt.x0 - 0.3 * co <= cx <= mt.x1 + 0.3 * co and z["x1"] - z["x0"] <= 1.6 * mt.width + co and \
                                (r.y0 - 0.9 * co <= z["y1"] <= r.y0 + 0.4 * co or r.y1 - 0.4 * co <= z["y0"] <= r.y1 + 0.9 * co):
                            r |= fitz.Rect(z["x0"], z["y0"], z["x1"], z["y1"])
            r = fitz.Rect(r.x0 - 3, r.y0 - 1.5, r.x1 + 3, r.y1 + 1.5) & trang.rect
            # không lấn sang dòng chữ lớn bên cạnh (vệt chữ dòng trên / dưới ở mép ảnh)
            for d2 in cac_dong:
                if d2 is dong or d2["co"] < 0.85 * co:
                    continue
                x0, x1 = min(z["x0"] for z in d2["ds"]), max(z["x1"] for z in d2["ds"])
                if x1 < r.x0 or x0 > r.x1:
                    continue
                if d2["chan"] < dong["chan"] and d2["y1"] > r.y0:
                    r.y0 = min(max(r.y0, (d2["y1"] + dong["y0"]) / 2 if d2["y1"] > dong["y0"] else d2["y1"]), dong["y0"] + 0.15 * co)
                elif d2["chan"] > dong["chan"] and d2["y0"] < r.y1:
                    r.y1 = max(min(r.y1, (d2["y0"] + dong["y1"]) / 2 if d2["y0"] < dong["y1"] else d2["y0"]), dong["y1"] - 0.15 * co)
            so += 1
            ten = f"{ma}_p{ip + 1:04d}_{so:04d}.png"
            trang.get_pixmap(clip=r, dpi=dpi).save(os.path.join(ra, ma, ten))
            ghi.writerow([f"{ma}/{ten}", nhan])
            ghi_ct.writerow([f"{ma}/{ten}", os.path.basename(duong), ip + 1, *[round(v, 1) for v in r],
                             chuoi, nhan, pt, int(bool(TRANG_THAI.search(nhan))), int(co_ion), int(hop), int(cb),
                             "mui_ten_ve" if khung_mt is not None else "mui_ten_chu", GIAY_PHEP.get(ma[:2], "")])
    return so


def main(vao, ra, dpi=200):
    os.makedirs(ra, exist_ok=True)
    pdfs = sorted(os.path.join(g, f) for g, _, fs in os.walk(vao) for f in fs if f.lower().endswith(".pdf"))
    with open(os.path.join(ra, "nhan.csv"), "w", newline="", encoding="utf-8") as f1, \
            open(os.path.join(ra, "chi_tiet.csv"), "w", newline="", encoding="utf-8") as f2:
        g1, g2 = csv.writer(f1), csv.writer(f2)
        g1.writerow(["ten_anh", "pthh"])
        g2.writerow(["ten_anh", "tai_lieu", "trang", "x0", "y0", "x1", "y1", "chuoi_goc", "nhan", "pthh_kiem_tra",
                     "co_trang_thai", "co_ion", "hop_le", "can_bang", "kieu_mui_ten", "giay_phep"])
        for p in pdfs:
            ma = os.path.basename(p)[:2] + "_" + re.sub(r"[^A-Za-z0-9]+", "_", os.path.splitext(os.path.basename(p))[0][3:])[:28]
            os.makedirs(os.path.join(ra, ma), exist_ok=True)
            n = cat_tai_lieu(p, ma, ra, dpi, g1, g2)
            f1.flush()
            print(f"{os.path.basename(p)}: {n} PTHH", flush=True)
            if n == 0:
                os.rmdir(os.path.join(ra, ma))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 200)
