# Kiểm toán nguồn gốc dữ liệu — trạng thái tại lúc đóng gói (18/11/2026)

**Hai tầng kiểm chứng:**

- Tầng 1 **đã kiểm tra trực tiếp**: 6 file CSV trong dự án, thống kê số dòng, tên cột, thiếu dữ liệu, target 0/1, các ràng buộc.
- Tầng 2 **đối chiếu nguồn công khai**: đã xác minh mô tả chính thức các tập gốc. Để xác nhận từng dòng, lệnh lượt 1 tải lại CSV gốc và xuất `PUBLIC_DATASET_AUDIT.json`. Nếu mạng không tải được, nó để trạng thái `ORIGINAL_NOT_RETRIEVED` và **không đánh dấu đã khớp dữ liệu**.

| Dataset | Bản local | Nguồn công khai | Kết luận cấp cấu trúc |
| --- | --- | --- | --- |
| Performance | 887 train + 157 test = 1044 dòng; 25 cột | UCI 320: math 395 + Portuguese 649 = 1044; G3 nhãn gốc | ĐÚNG tổng dòng ghép; CSV đã bỏ 8 đặc trưng gốc, mã hóa sex, health và target; **chưa thể gọi là raw** |
| OULAD | 26760+4722=31482 dòng; 7 cột | OU studentInfo 32593 dòng; imd_band có missing | Phù hợp phép dropna imd_band (1111 dòng); các biến mục tiêu và nhạy cảm đã chuyển mã |
| Dropout | 3760+664=4424 dòng; 35 cột | UCI 697: 4424 dòng; 36 features + Target 3 lớp | Giữ đúng số dòng; bỏ 2 feature gốc và chuyển nhiều mã + nhãn nhị phân |

## Phát hiện cần ghi rõ về lớp dương của Dropout

Số lượng local `Probability=1` là **2209**, trùng số lượng mẫu `Graduate` được công bố rộng rãi đối với public. Điều này **gợi ý** rằng positive class là *Graduate*, không phải *Dropout*. Do `Probability` chỉ là tên cột đặt lại, không phải xác suất, tuyệt đối không tự gọi F1 là “F1 dự báo bỏ học” cho đến khi audit gốc xác minh mapping.

## Kiểm tra label-leakage của Performance

Đầu vào hiện có `G1` và `G2`, trong khi UCI gốc ghi nhận G3 tương quan rất mạnh với hai cột này. Tỷ lệ baseline F1 cao có thể xuất phát từ việc dùng điểm hai kỳ đầu để dự đoán điểm cuối kỳ; không có bằng chứng rằng dữ liệu bị rò rỉ test, nhưng cần mô tả rõ mốc thời gian dự đoán, không diễn giải như dự báo từ lúc nhập học.

## Điểm cần xác minh thêm với dữ liệu nguồn

1. Phép biến đổi `sex`, `health` và nhãn `G3→Probability` ở Performance.
2. Phép `final_result→Probability` và mã hóa `gender`, `disability` ở OULAD.
3. Mã hóa danh mục, các cột bị loại và mapping `Target→Probability` ở Dropout.
4. Rủi ro **cùng học sinh xuất hiện cả hai môn học** của Performance; dữ liệu đầu vào đã loại ID, nên không thể loại trừ bằng một split train/test thông thường.
5. Luôn ghi: nghiên cứu trên *bộ dữ liệu tiền xử lý*, không phải raw 100% nguồn.

Các kiểm tra exact row được tự động thử trong `public_dataset_audit.py` và chỉ kết luận dựa trên số dòng khớp đầy đủ, không ép fit mapping tùy tiện từ kết quả.
