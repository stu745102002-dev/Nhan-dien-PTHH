# Huấn luyện YOLO nhận ký tự hoá học (`ky_tu_pthh.pt`)

Mô hình này phát hiện **từng ký tự** trong một dòng PTHH, giống `ocr.pt` của bài biển số xe.
Code đã có sẵn chỗ để dùng nó (`_yolo_ky_tu`, `_doc_bang_yolo` trong `xu_ly_anh.py`).
Chỉ cần đặt file `ky_tu_pthh.pt` cạnh `chay_giao_dien.py`.

## Các file

| File | Việc |
|---|---|
| `huan_luyen_yolo_colab_fixed.ipynb` | Notebook Google Colab, **toàn bộ code nằm trong từng cell, có chú thích từng dòng**: sinh dữ liệu (dùng `X.tien_xu_ly` của app) → huấn luyện → chấm điểm trên ảnh thật → tải mô hình |
| `fonts/` | 25 font viết tay Google Fonts (giấy phép SIL OFL, xem `GIAY_PHEP.txt`) |

## Cách chạy

1. Vào https://colab.research.google.com → *File → Upload notebook* → chọn `huan_luyen_yolo_colab_fixed.ipynb`.
2. Chọn *Runtime → Change runtime type → T4 GPU*.
3. Chạy ô 1, rồi tải lên file `nhan_dien_pthh_5_yolo.zip`.
4. Chạy lần lượt các ô còn lại. Kết quả được lưu trên Google Drive, trong thư mục `pthh_yolo/ky_tu/weights/best.pt`.
5. Đổi tên `best.pt` thành `ky_tu_pthh.pt` và chép vào cạnh `chay_giao_dien.py`. Cài thêm `ultralytics` trên máy,
   rồi chọn cách đọc **Kết hợp**.

## Lớp (56 lớp)

`0`–`9`, `A`–`Z`, `a b c d e g i l n o r s t u` (các chữ thường có trong ký hiệu nguyên tố), `(`, `)`, `+`,
`arrow`, `up`, `down`.

Chỉ số dưới cũng dùng lớp chữ số như số thường. App tự hiểu số đứng sau ký hiệu nguyên tố là chỉ số.
Điều kiện phản ứng (t°, xt) trên mũi tên được vẽ trong ảnh nhưng **không gắn nhãn**, nên mô hình học cách bỏ qua chúng.

## Hạn chế

* Dữ liệu học hoàn toàn là ảnh tự sinh. Các trang viết tay thật không có khung từng ký tự nên chưa dùng để học được.
  Hãy xem điểm ở cell 12–13 của notebook (ảnh render và 21 trang viết tay), đừng chỉ nhìn mAP.
* Muốn tăng độ chính xác trên chữ viết tay của bạn: dùng công cụ gán nhãn (vd Roboflow, CVAT, LabelImg)
  khoanh từng ký tự trên vài trăm dòng thật, rồi thêm vào `du_lieu_yolo/images/train` và `du_lieu_yolo/labels/train`.
  Thứ tự lớp xem trong `du_lieu_yolo/data.yaml`.
