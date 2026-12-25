import base64
import csv
import importlib.util
import os
import threading
import time
import uuid
from collections import OrderedDict

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request

import xu_ly_anh as X
from xu_ly_anh import (
    anh_hien_thi,
    chi_lay_pthh,
    dinh_dang,
    doc_tat_ca,
    doc_vung,
    hinh_doi_chieu,
    nhi_phan_trang,
    phan_loai_loai_anh,
    phat_hien_vung,
    xu_ly_A,
)

app = Flask(__name__, template_folder="giao_dien")
app.config["MAX_CONTENT_LENGTH"] = 40 * 1024 * 1024

PHIEN = OrderedDict()
PHIEN_TOI_DA = 30
_khoa = threading.Lock()
_khoa_phien = threading.Lock()

THU_MUC_BO_SUNG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "du_lieu_bo_sung")
CSV_BO_SUNG = os.path.join(THU_MUC_BO_SUNG, "nhan.csv")


def _co_goi(ten):
    return importlib.util.find_spec(ten) is not None


def _luu_phien(anh, buoc_a=None):
    with _khoa_phien:
        ma = uuid.uuid4().hex
        PHIEN[ma] = (anh, buoc_a or {}, time.time())
        while len(PHIEN) > PHIEN_TOI_DA:
            PHIEN.popitem(last=False)
        return ma


def _lay_phien_day_du(ma):
    with _khoa_phien:
        if ma in PHIEN:
            PHIEN.move_to_end(ma)
            val = PHIEN[ma]
            if len(val) == 3:
                return val[0], val[1]
            return val[0], {}
    return None, {}


def _lay_phien(ma):
    anh, _ = _lay_phien_day_du(ma)
    return anh


def _decode_data_url(data_url):
    encoded = data_url.split(",", 1)[-1]
    arr = np.frombuffer(base64.b64decode(encoded), np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def _json_dong(kq):
    """Kết quả một dòng (dict của xu_ly_anh) -> JSON gửi cho index.html."""
    g = kq.get
    pt_cb = g("pt_can_bang")
    return {
        "loai": g("loai", "khac"),
        "text": g("van_ban", ""),
        "raw_text": g("van_ban_tho", ""),
        "fixed_text": g("phuong_trinh", "") if g("loai") in ("PTHH", "pthh_chua_ro") else "",
        "pretty_text": g("phuong_trinh_dep", ""),
        "html": g("phuong_trinh_html", ""),
        "latex": g("latex", ""),
        "condition": g("dieu_kien", ""),
        "balanced": g("can_bang"),
        "status": g("trang_thai", ""),
        "balanced_eq": pt_cb,
        "balanced_eq_pretty": dinh_dang(pt_cb) if pt_cb else "",
        "unclear": g("khong_ro", []),
        "corrected": g("da_sua", []),
        "reason": g("ly_do", ""),
        "confidence": g("do_tin_cay", 0),
        "method": g("cach_doc", ""),
        "continued_from": g("noi_tiep_cua"),
        "continues_to": g("noi_tiep"),
        "box": g("box"),
        "method_candidates": [{"cach": c, "pt": p, "diem": list(d)} for c, p, d in g("ung_vien", [])],
    }


def _dat_che_do(data):
    """Áp dụng chế độ đọc riêng cho luồng request hiện tại (an toàn khi xử lý song song)."""
    d = data or {}
    c = d.get("che_do")
    if c in X.CAC_CHE_DO:
        X.dat_che_do_luong(c)
    else:
        X.xoa_che_do_luong()
    return X.che_do_hien_tai()


def _box_sang_xyxy(b):
    return [b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"]]


def _xyxy_sang_box(b):
    return {"x": int(b[0]), "y": int(b[1]), "w": int(b[2] - b[0]), "h": int(b[3] - b[1])}


@app.route("/thong_tin")
def thong_tin():
    """Số liệu hệ thống cho thanh trạng thái trên giao diện."""
    return jsonify({
        "phien_ban": X.PHIEN_BAN,
        "so_nguyen_to": len(getattr(X, "NGUYEN_TO", [])),
        "so_chat": len(getattr(X, "CHAT_PHO_BIEN", [])),
        "ocr_san_sang": bool(_co_goi("rapidocr_onnxruntime")),
        "latex_ocr_san_sang": bool(_co_goi("rapid_latex_ocr")),
        "trocr_san_sang": bool(_co_goi("transformers")),
        "vlm_san_sang": bool(X._glm_co_san() or X._vlm_san_sang(lam_moi=True)),
        "vlm_model": "GLM-OCR" if X._glm_co_san() else X._ten_vlm_hien_tai(),
        "che_do": X.CHE_DO_DOC,
    })


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/read_crop", methods=["POST"])
def api_read_crop():
    """Đọc một vùng: lọc sạch -> nhận diện theo chế độ -> xác thực PTHH."""
    try:
        data = request.get_json(force=True)
        anh_thang = _lay_phien(data.get("image_id"))
        try:
            _dat_che_do(data)
            if anh_thang is not None and "box" in data:
                kq = doc_vung(anh_thang, _box_sang_xyxy(data["box"]))
            elif data.get("image"):
                crop = _decode_data_url(data["image"])
                if crop is None:
                    return jsonify({"error": "Không đọc được ảnh vùng cắt"}), 400
                h, w = crop.shape[:2]
                kq = doc_vung(crop, [0, 0, w, h], trang=False)
            else:
                return jsonify({"error": "Phiên làm việc đã hết hạn, hãy tải lại ảnh."}), 410
        finally:
            X.xoa_che_do_luong()
        out = _json_dong(kq)
        out["binary_crop"] = anh_hien_thi(kq["nhi_phan"], rong_max=900)
        return jsonify(out)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/nhan_dien", methods=["POST"])
def api_nhan_dien():
    """Một ảnh -> nắn thẳng -> tìm dòng -> đọc & phân loại -> trả khung các dòng là PTHH."""
    try:
        data = request.get_json(force=True)
        anh_bgr = _decode_data_url(data["image"])
        if anh_bgr is None:
            return jsonify({"error": "Không đọc được ảnh đầu vào"}), 400
        try:
            che_do = _dat_che_do(data)
            anh_thang, goc_nghieng, buoc_a = xu_ly_A(anh_bgr)
            raw_boxes, buoc_b = phat_hien_vung(anh_thang)
            loai_anh = phan_loai_loai_anh(anh_thang, raw_boxes) if che_do == "ket_hop" else ""
            ds = doc_tat_ca(anh_thang, raw_boxes, loai_anh=loai_anh or None)
        finally:
            X.xoa_che_do_luong()
        ma = _luu_phien(anh_thang, buoc_a)
        pthh, khac = chi_lay_pthh(ds)
        ra_pthh = []
        for r in pthh:
            j = _json_dong(r)
            j["box"] = _xyxy_sang_box(r["box"])
            ra_pthh.append(j)
        ra_pthh.sort(key=lambda j: (j["box"]["y"], j["box"]["x"]))
        ra_khac = [
            {
                "box": _xyxy_sang_box(r["box"]),
                "loai": r.get("loai", "khac"),
                "text": r.get("van_ban", ""),
                "reason": r.get("ly_do", ""),
            }
            for r in khac
            if r.get("box")
        ]
        canh_bao = ""
        if X._OCR_LOI:
            canh_bao = (
                "Không chạy được OCR (" + X._OCR_LOI + "). "
                "Vui lòng kiểm tra cài đặt thư viện trong requirements.txt."
            )
        kq = {
            "image_id": ma,
            "che_do": che_do,
            "loai_anh": loai_anh,
            "aligned_image": anh_hien_thi(anh_thang, rong_max=0, jpeg=True),
            "goc_nghieng": round(float(goc_nghieng), 2),
            "pthh": ra_pthh,
            "khac": ra_khac,
            "canh_bao": canh_bao,
        }
        if data.get("steps"):
            buoc = {**buoc_a, **buoc_b}
            kq["steps"] = [{"name": k, "image": anh_hien_thi(v, rong_max=700, jpeg=True)} for k, v in buoc.items()]
        return jsonify(kq)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/buoc_xu_ly", methods=["POST"])
def api_buoc_xu_ly():
    """Trả về ảnh các bước xử lý ảnh theo yêu cầu (không cần tải lại ảnh hay chạy OCR lại)."""
    try:
        data = request.get_json(force=True)
        anh_thang, buoc_a = _lay_phien_day_du(data.get("image_id"))
        if anh_thang is None:
            return jsonify({"error": "Phiên làm việc đã hết hạn, hãy tải lại ảnh."}), 410
        _, buoc_b = phat_hien_vung(anh_thang)
        buoc = {**(buoc_a or {}), **buoc_b}
        steps = [{"name": k, "image": anh_hien_thi(v, rong_max=700, jpeg=True)} for k, v in buoc.items()]
        return jsonify({"steps": steps})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/anh_vung", methods=["POST"])
def api_anh_vung():
    """Ảnh trắng đen (đã xoá bóng & dòng kẻ) của một vùng."""
    try:
        data = request.get_json(force=True)
        anh_thang = _lay_phien(data.get("image_id"))
        if anh_thang is None:
            return jsonify({"error": "Phiên làm việc đã hết hạn, hãy tải lại ảnh."}), 410
        x0, y0, x1, y1 = [int(v) for v in _box_sang_xyxy(data["box"])]
        nb = nhi_phan_trang(anh_thang)[0]
        h, w = nb.shape
        cat = nb[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]
        if cat.size == 0:
            return jsonify({"error": "Vùng rỗng"}), 400
        dc = hinh_doi_chieu(cat)
        return jsonify({
            "binary_crop": anh_hien_thi(cat, rong_max=900),
            "doi_chieu_img": anh_hien_thi(dc, rong_max=1100),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/luu_mau", methods=["POST"])
def api_luu_mau():
    """Lưu vùng ảnh + PTHH người dùng đã sửa vào du_lieu_bo_sung/ để bổ sung dữ liệu huấn luyện."""
    try:
        data = request.get_json(force=True)
        eq = (data.get("equation") or "").strip()
        if not eq:
            return jsonify({"error": "Chưa có phương trình để lưu."}), 400

        anh_thang = _lay_phien(data.get("image_id"))
        if anh_thang is not None and "box" in data and data["box"]:
            h, w = anh_thang.shape[:2]
            x0, y0, x1, y1 = [int(round(v)) for v in _box_sang_xyxy(data["box"])]
            x0, x1 = sorted((max(0, x0), min(w, x1)))
            y0, y1 = sorted((max(0, y0), min(h, y1)))
            if x1 - x0 < 8 or y1 - y0 < 8:
                return jsonify({"error": "Vùng ảnh quá nhỏ."}), 400
            crop = anh_thang[y0:y1, x0:x1]
        elif data.get("image"):
            crop = _decode_data_url(data["image"])
            if crop is None:
                return jsonify({"error": "Không đọc được ảnh mẫu."}), 400
        else:
            return jsonify({"error": "Không tìm thấy ảnh vùng cắt để lưu."}), 400

        os.makedirs(THU_MUC_BO_SUNG, exist_ok=True)
        ten_file = f"mau_{int(time.time() * 1000)}_{uuid.uuid4().hex[:6]}.png"
        duong_dan = os.path.join(THU_MUC_BO_SUNG, ten_file)
        cv2.imwrite(duong_dan, crop)

        co_header = os.path.isfile(CSV_BO_SUNG) and os.path.getsize(CSV_BO_SUNG) > 0
        with _khoa:
            with open(CSV_BO_SUNG, "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if not co_header:
                    w.writerow(["ten_anh", "pthh"])
                w.writerow([ten_file, eq])
            with open(CSV_BO_SUNG, encoding="utf-8") as f:
                tong = max(0, sum(1 for _ in f) - 1)
        return jsonify({"ok": True, "file": ten_file, "total": tong})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print("Cách đọc mặc định:", X.CHE_DO_DOC, "| phiên bản:", X.PHIEN_BAN)
    print(
        "Mô hình sẵn có:",
        "RapidOCR=" + ("OK" if _co_goi("rapidocr_onnxruntime") else "thiếu"),
        "| Rapid-LaTeX-OCR=" + ("OK" if _co_goi("rapid_latex_ocr") else "thiếu"),
        "| TrOCR=" + ("OK" if _co_goi("transformers") else "thiếu"),
        f"| VLM (GLM-OCR)=" + ("OK" if X._glm_co_san() else "chưa tải"),
    )
    print("Sẵn sàng! Mở trình duyệt tại: http://127.0.0.1:5000")
    app.run(debug=False, port=5000, threaded=True)
