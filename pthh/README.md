# Nhận diện phương trình hoá học từ ảnh (PTHH)

Ứng dụng web Flask chạy **100% offline**, hỗ trợ nhận diện, phân tích và cân bằng phương trình hoá học từ ảnh chụp sách, tài liệu in và vở viết tay.

## Cài đặt & chạy (môi trường ảo đã tạo sẵn tại `E:\pthh\.venv`)

```powershell
# Chạy giao diện web (http://127.0.0.1:5000)
cd E:\pthh\pthh
E:\pthh\.venv\Scripts\python.exe chay_giao_dien.py
```

Nếu cài lại trên máy khác:

```powershell
python -m venv .venv
.venv\Scripts\pip.exe install -r requirements.txt
```

## Chế độ nhận diện

| Chế độ | Mô tả |
|---|---|
| `ket_hop` *(mặc định)* | RapidOCR (DBNet phát hiện dòng nhiều dòng + `text_rec` đọc trực tiếp) kết hợp đối chiếu mẫu và kiểm tra bảo toàn nguyên tố / cân bằng hoá học |
| `ocr` | Chỉ dùng RapidOCR (offline, nhẹ trên CPU, không cần `torch`/`easyocr`) |
| `doi_chieu` | Chỉ xử lý ảnh cổ điển + đối chiếu mẫu ký tự (`doi_chieu_mau.py`), không dùng mạng nơ-ron |

## Các tối ưu chính đã thực hiện

- Sửa lỗi tương thích `rapidocr_onnxruntime 1.4.4` (`text_rec` / `text_det` thay cho `text_recognizer`).
- Tích hợp phát hiện dòng DBNet cho ảnh nhiều dòng (`_phat_hien_vung_rapid`) kèm gộp khung lồng nhau và đệm ngang để tránh mất chữ/chỉ số cuối dòng; ảnh 1 dòng tiếp tục dùng `tach_dong` nhanh và không cắt mép.
- Sửa các điểm crash khi thiếu `easyocr` / `torch` (`_tim_dau_cong_bang_ocr`, `_co_easyocr`, `_co_torch`, `_hoan_thien`).
- Mở rộng phân tích & cân bằng hoá học: đủ **118 nguyên tố**, **phương trình ion** (bảo toàn điện tích, vd `Fe2+ + MnO4- + H+ → Fe3+ + Mn2+ + H2O`, `Fe^3+ + e- → Fe^2+`), **muối ngậm nước** (`CuSO4·5H2O`), **mũi tên thuận nghịch** (`⇌`), **kết tủa/bay hơi** (`↓`/`↑`), **liên kết hữu cơ thu gọn** (`CH2=CH2`, `CH3-COOH`).
- Mặc định tắt khử nhoè Wiener (`PTHH_KHU_NHOE=0`), thêm nút bật trên giao diện web khi ảnh mờ.
- Gỡ bỏ hoàn toàn Gemini AI (`/read_crop_ai`) và các route Flask thừa (`/detect_boxes`, `/read_all`, `/recognize`).
- Thêm nút **Chụp từ camera** và **Lưu làm mẫu học** (`POST /luu_mau` → lưu ảnh vùng cắt + đáp án vào `du_lieu_bo_sung/`).

## Chạy đánh giá (`cham_diem.py`)

```powershell
cd E:\pthh\pthh
E:\pthh\.venv\Scripts\python.exe cham_diem.py bang du_lieu-20261220T112837Z-1-001\du_lieu\anh_render du_lieu-20261220T112837Z-1-001\du_lieu\anh_render\dap_an.csv doi_chieu ket_hop
```

## Kết quả kiểm chứng thực tế (BEFORE vs AFTER)

| Bộ ảnh | Chế độ | BEFORE | AFTER |
|---|---|---|---|
| `anh_render` (74 ảnh) | `doi_chieu` | 73/74 (98.6%) · 12.4s | 73/74 (98.6%) · 5.7s |
| `anh_render` (74 ảnh) | `ket_hop` | 73/74 (98.6%) *(lỗi `easyocr`, fallback)* | **74/74 (100.0%)** · P=100.0% · R=100.0% · 5.9s |
| `pthh_anh_chup_tai_lieu` (30 ảnh đầu) | `ket_hop` | 16/30 (53.3%) · P=79.4% · R=62.8% · đúng chất 67.4% | **25/30 (83.3%)** · P=88.1% · R=86.0% · đúng chất **93.0%** |
| `anh_pthh_tay_1000` (30 ảnh đầu) | `ket_hop` | 28/30 (93.3%) *(fallback đối chiếu mẫu)* | 27/30 (90.0%) · P=90.0% · R=90.0% · đúng chất 93.3% · 5.0s |
