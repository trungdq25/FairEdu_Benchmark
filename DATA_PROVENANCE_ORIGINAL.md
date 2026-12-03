# Data provenance và đạo đức sử dụng

Gói này đính kèm **6 CSV đã tiền xử lý** do người nghiên cứu cung cấp; không phải bản UCI/OULAD/raw nguyên thủy. Tập test tuyệt đối không được dùng để fit generator, tạo prompt hay học ngưỡng hậu xử lý. Các trường dạng danh mục được hiểu theo giá trị đã mã hóa trong file này.

| Dataset | Train | Test | Số cột (gồm nhãn) | Nhóm chính |
|---|---:|---:|---:|---|
| student_performance | 887 | 157 | 25 | sex × parent_edu_group |
| student_oulad | 26760 | 4722 | 7 | gender × imd_band |
| student_dropout | 3760 | 664 | 35 | Gender × Scholarship holder |

- `Probability` trong các CSV là nhãn nhị phân 0/1. Tên này **không có nghĩa là xác suất dự báo**. Quy tắc tạo nhãn không thể được xác minh chỉ từ CSV đã chuyển đổi; cần cung cấp file mô tả tiền xử lý gốc cho biên tập viên.
- `health` của Performance hiện là 0/1 dù thang đo gốc có thể khác; **không tự gán** `health=0/1` thành sức khỏe tốt/xấu nếu thiếu codebook.
- `parent_edu_group` = low nếu Medu+Fedu <=3; mid nếu 4–6; high nếu >=7. `age_group` = <=16, 17, >=18. Cả hai chỉ được tính trong bước đánh giá, không được generator sinh trực tiếp.
- Mọi mã tên nhóm (sex, gender, IMD, scholarship holder) đều theo dữ liệu đã ẩn danh, không hàm ý so sánh nguyên nhân/đạo đức giữa nhóm.
- Không kết luận quyền riêng tư chỉ từ duplicate rate; phải kiểm thử rủi ro riêng tư độc lập nếu nêu claim.
- Trùng tổ hợp thuộc tính giữa train/test không chứng minh hai người cùng danh tính, đặc biệt trên OULAD có rất ít cột.
- `run_manifest.json` và `dataset_meta.csv` sau chạy ghi SHA-256 của từng CSV đầu vào để tái lập và đối chiếu.
