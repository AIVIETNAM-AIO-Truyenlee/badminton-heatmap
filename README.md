# Heatmap vùng hoạt động của vận động viên cầu lông

Bài tập cuối kỳ. Từ một video cầu lông quay bằng camera cố định, chương trình tìm vị trí bàn chân của
hai vận động viên, đổi sang tọa độ thật trên sân (13,4 × 6,1 m) và vẽ heatmap trong 10 phút.

Video dùng trong bài: trận Asuka Takahashi – Nguyễn Thùy Linh, phát trên ON Plus (VTVcab).
Video nặng 750 MB nên không để trên GitHub. Hai model trong `models/` là mạng CNN nhỏ, train từ đầu trên ảnh cắt
từ video này, không dùng model hay thư viện nhận diện người/tư thế có sẵn.

| Thùy Linh | Takahashi |
|---|---|
| ![](ket_qua/heatmap_thuy_linh.png) | ![](ket_qua/heatmap_takahashi.png) |

Kết quả trên 45 ảnh test (90 người): tìm đúng 90/90, vị trí trên sân lệch trung bình 4 cm
(nếu chỉ lấy điểm giữa cạnh dưới của khung thì lệch 38 cm). Video demo: `ket_qua/video_demo.mp4`.

## Cài đặt

Cần Python 3.11 và ffmpeg (chỉ dùng để xuất video demo).

```
pip install -r requirements.txt
```

Để video ở thư mục ngoài, hoặc sửa dòng `VIDEO = ...` trong `cau_hinh.py`.

## Chạy nhanh (dùng model đã train sẵn)

```
python 7_chay_video.py 4     # đọc 10 phút video -> ket_qua/toa_do.csv (4 = chia 4 đoạn chạy cùng lúc)
python 8_ve_heatmap.py       # vẽ heatmap -> ket_qua/*.png
python 9_lam_demo.py         # làm video demo -> ket_qua/video_demo.mp4
python danh_gia.py           # chấm điểm trên tập test
```

## Làm lại từ đầu với video khác

| Bước | File | Việc làm |
|---|---|---|
| 1 | `1_chon_goc_san.py` | tạo ảnh sân trống, click 4 góc sân |
| 2 | `2_cat_anh.py` | cứ 2 giây cắt 1 ảnh |
| 3 | `3_gan_nhan.py` | tạo nhãn nháp: khung người và 2 bàn chân (xóa hoặc đổi tên `data/nhan.json` trước) |
| 4 | `4_sua_nhan.py` | xem lại từng ảnh, dùng chuột kéo cho đúng |
| 5 | `5_train_nguoi.py` | train mạng tìm người |
| 6 | `6_train_chan.py` | train mạng tìm bàn chân |
| 7–9 | như trên | |

Với video khác cần xem lại vài con số ghi cứng: `Y_BANG_QC` trong `tru_nen.py`, các đoạn chia
train/val/test trong `cau_hinh.py` và cách phân biệt màu áo trong `nhan_dien.py`.

## Các file còn lại

- `cau_hinh.py`: thông số chung, đổi tọa độ pixel sang mét
- `tru_nen.py`, `goi_y_chan.py`: tạo nhãn nháp bằng cách trừ ảnh sân trống
- `mang_nguoi.py`, `mang_chan.py`: hai mạng CNN
- `nhan_dien.py`: ghép hai mạng lại, lọc người ngoài sân, phân biệt hai người theo màu áo (so trong 20 giây xung quanh)
- `danh_gia.py`: chấm điểm trên tập test
- `data/`: 312 ảnh, nhãn (`nhan.json`), 4 góc sân, ảnh sân trống
- `ket_qua/toa_do.csv`: tọa độ của hai người trong 10 phút, 5 lần mỗi giây
