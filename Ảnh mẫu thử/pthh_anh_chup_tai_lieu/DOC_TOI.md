# Ảnh "chụp trang sách" có PTHH — 706 ảnh

Mỗi ảnh là một vùng trang tài liệu quanh PTHH (kèm vài dòng chữ trên/dưới), giả lập chụp bằng điện thoại:
nghiêng ±7°, méo phối cảnh, cong gáy sách, chữ cụt ở mép, IN THẤU chữ mặt sau, giấy ngả màu, sáng không đều,
tối góc, nhiễu, hơi nhoè, nén JPEG. Rộng 1280 px.

| Tài liệu nguồn | Số ảnh |
|---|---|
| 01_Introductory_Chemistry_BCcampus.pdf | 216 |
| 05_Chemistry_OpenStax.pdf | 336 |
| 06_CHEM1114_Langara.pdf | 87 |
| 09_Giao_trinh_Hoa_hoc_Cao_dang.pdf | 60 |
| 10_Organic_Chemistry_OpenStax.pdf | 7 |

Số PTHH trong một ảnh: 1 PTHH: 535 ảnh, 2 PTHH: 130 ảnh, 3 PTHH: 33 ảnh, 4 PTHH: 8 ảnh.

| File | Nội dung |
|---|---|
| `anh/chup_XXXX.jpg` | Ảnh |
| `nhan.csv` | Đáp án giữ trạng thái chất và ion (nhiều PTHH ngăn bằng `||`, xếp từ trên xuống) |
| `nhan_bo_trang_thai.csv` | Đáp án bỏ (s)(aq)(g)(l) và điện tích — dùng để chấm chương trình nhận diện |
| `chi_tiet.csv` | Tài liệu, trang, số PTHH, khung 4 góc (px) của từng PTHH trong ảnh, ảnh cắt sát gốc |
| `tao_anh_chup_tai_lieu.py`, `cat_pthh_pdf.py` | Script tạo lại (cần pymupdf; đặt cạnh xu_ly_anh_B.py) |

Đáp án luôn ĐẦY ĐỦ: ảnh bị bỏ nếu có PTHH cụt ở mép hoặc có dòng mũi tên chưa gán nhãn lọt vào khung
(vì vậy 706/1276 PTHH gốc cho ra ảnh). Chép `nhan_bo_trang_thai.csv` vào thư mục `anh/` (đổi tên thành
`nhan.csv`) để giao diện tự chấm.
Giấy phép: như bộ PDF gốc (BCcampus/Langara CC BY-NC-SA; OpenStax có hạn chế dùng cho AI; giáo trình Cao đẳng chưa xác minh).
