# FAIREDU BENCHMARK v5.2 — FIX MIXED CHECKPOINT REUSE + TABFAIRGAN

> **Bản vá quan trọng so với v5.1:** RUN_1_FREE.ps1 hiện có thể chạy Gaussian Copula mới đồng thời tái sử dụng raw được kiểm toán của CTGAN/COPULA_GAN/TVAE. Dữ liệu dùng lại được đánh dấu `from_checkpoint=True` chính xác. Smoke test của v5.2 lưu vào `outputs_internal_seed_smoke_v52` để không xung đột code-hash của lần thử v5.1. Đọc `CHANGELOG_V5_2.md`.

Nếu đang có `.venv` trong thư mục v5.1 và screenshot lỗi `Gaussian Copula must be regenerated ... omit it from --reuse_raw_from run`, hãy dùng gói vá nhỏ `FairEdu_v5_2_PATCH_ONLY.zip` theo hướng dẫn `PATCH_V52.md`; **không cần cài lại thư viện hay xóa checkpoint**.

---

## Bản sửa v5.1 về TabFairGAN (tiếp tục giữ nguyên)

**Lỗi đã sửa:** TabFairGAN 0.1.0 nhận cột `int` là dữ liệu liên tục, nên có thể sinh `sex` ngoài tập `{0,1}`. Trước khi huấn luyện, v5.1 chuyển các cột mã danh mục nguyên và nhãn 0/1 thành `object` string để thư viện sử dụng OneHotEncoder. Sau khi sinh, chương trình vẫn xác minh từng giá trị theo miền train rồi khôi phục kiểu số gốc. **Không sửa tùy tiện giá trị giới tính hay nhãn để che lỗi.**

**Để không chạy lại CTGAN/CopulaGAN/TVAE:** Giải nén v5.2 **ngang hàng** với thư mục `FairEdu_Benchmark_2Runs_Integrated_v5` đang có. Giữ nguyên thư mục `outputs_1_free` cũ. Lệnh `RUN_1_FREE.ps1` tự kiểm tra và tái sử dụng **raw CSV đã lưu với SHA-256 và cấu hình khớp** của CTGAN/CopulaGAN/TVAE. Seed nào chưa có raw sẽ tự sinh mới. Gaussian Copula sẽ sinh lại (nhanh), còn TabFairGAN **phải fit lại** vì mã đầu vào trước đó sai. Mã mới xuất kết quả ở thư mục riêng; không ghi đè output v5.

**Lưu ý về nghiên cứu:** `runtime_detail.csv` có `from_checkpoint=True` cho dữ liệu dùng lại. Khi đó thời gian chạy lại chỉ là thời gian đánh giá, **không được diễn giải là thời gian huấn luyện generator**. Trình bày nguồn dữ liệu synthetic, seed, checkpoint trong phụ lục.

**Hai lệnh chạy chính vẫn là:**
```powershell
powershell -ExecutionPolicy Bypass -File .\RUN_1_FREE.ps1
powershell -ExecutionPolicy Bypass -File .\RUN_2_LLM_PAID.ps1
```

---

# FAIREDU BENCHMARK v5.2 — HAI LƯỢT CHẠY, KẾT QUẢ GỘP TỰ ĐỘNG

## Tải ZIP, giải nén và mở trong VS Code

Mở thư mục `FairEdu_Benchmark_2Runs_Integrated_v5_2` (chứa 6 CSV tại `data/`). Dùng PowerShell ở đúng thư mục này.

### CÀI ĐẶT (một lần, KHÔNG phải lượt thí nghiệm)

Máy Windows 64-bit, khuyên dùng **Python 3.11**. Để kiểm tra: `python --version`.

```powershell
powershell -ExecutionPolicy Bypass -File .\SETUP_ONCE.ps1
```

Không cần `py`, không cần activate `.venv`. Setup cài SDV 1.39.0, TabFairGAN 0.1.0, OpenAI SDK. **Cài SDK không tốn phí OpenAI.** Nếu cài package không thành công, cần giải quyết trước khi chạy.

### LẦN 1: Miễn phí — đúng một lệnh

```powershell
powershell -ExecutionPolicy Bypass -File .\RUN_1_FREE.ps1
```

Tự thực hiện: kiểm tra 6 CSV bằng SHA-256; bộ kiểm thử; xác thực dữ liệu và nhóm nhạy cảm; kiểm tra lấy mẫu SDV với ba seed; chạy `GAUSSIAN_COPULA`, `CTGAN`, `COPULA_GAN`, `TVAE`, `TABFAIRGAN` (không bật fairness constraint), 3 datasets × 3 seeds (42, 2024, 7), mốc `REAL_BASELINE`; kiểm toán ràng buộc, fidelity, fairness và các phép đo dự báo. **Không gọi OpenAI.** Kết quả ở `outputs_1_free/` và thư mục gộp `outputs_REPORT_FINAL/`.

Với giả định chạy đủ 5 bộ sinh, có 45 lượt synthetic + 9 lượt mốc real baseline. Kích thước synthetic theo dataset: Performance 887, OULAD 6000, Dropout 3760. `max_gan_train_rows=0` nghĩa SDV dùng toàn bộ tập train. Các GAN sử dụng 100 epochs. Thực thi trên máy cá nhân có thể mất nhiều giờ.

### LẦN 2: LLM có tính phí — đúng một lệnh

**Chỉ chạy sau khi lượt miễn phí thành công và đã đọc kiểm toán.** Cần tài khoản OpenAI API còn hạn mức. Trên PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File .\RUN_2_LLM_PAID.ps1
```

Gõ `PAY`, nhập API key trong lời nhắc ẩn. Mã chạy `LLM_EXT` và `LLM_EXT_FAIR`, cùng 3 dataset × 3 seeds, dùng OpenAI chính thức, model `gpt-4o-mini`, Structured Outputs (JSON Schema). Cấu hình batch riêng: Performance 12, Dropout 8, OULAD 40; song song 2 request; retry 3. Trong quá trình chạy, checkpoint được ghi sau từng batch. **Khi Windows update hoặc bị dừng, mở lại và chạy CHÍNH lệnh cũ để resume. Không xóa output.**

LƯU Ý: API có phí thực, tùy token, giới hạn và retry; không có ngân sách cứng trong code. Theo dõi usage/budget trong dashboard OpenAI, hoặc dừng ngay nếu cần giới hạn chi phí. Không gửi API key qua chat, ảnh hay file log.

### SAU MỖI LẦN CHẠY — CHỈ MỘT THƯ MỤC ĐỂ LẤY SỐ LIỆU

```text
outputs_REPORT_FINAL/
    BENCHMARK_RESULTS_MASTER.csv       # DUY NHẤT: 1 hàng/dataset/method/seed
    RQ1_utility_summary.csv
    RQ2_fairness_summary.csv
    RQ3_tradeoff_summary.csv
    RQ4_stability_summary.csv
    fidelity_summary.csv
    fairness_group_detail.csv
    constraint_audit.csv
    seed_diversity.csv
    completeness.csv
    STAGE_STATUS.json
    PUBLICATION_CHECK.json
    README_REPORT.md
```

- Sau lượt miễn phí: `STAGE_STATUS.json` ghi `FREE_ONLY`; file master gồm Real + 5 bộ sinh miễn phí.
- Sau lượt trả phí: thư mục NÀY được cập nhật tự động thành `FULL_FREE_PLUS_LLM`, gồm Real + 5 phương pháp miễn phí + 2 LLM. **Không tự ghép bảng, không chạy lệnh thứ ba.**
- Bên trong vẫn có `outputs_1_free/` và `outputs_2_llm_paid/` để lưu nguyên kết quả của từng giai đoạn; không xóa 2 thư mục này khi nộp code/kiểm toán.

## NGUYÊN TẮC ĐÁNH GIÁ KHÔNG ĐƯỢC SAI KHI VIẾT BÀI

1. Dữ liệu là các CSV đã qua tiền xử lý, **không phải raw public**. `INPUT_DATA_CHECK.json` xác thực đúng tệp đã đóng băng; không chứng minh đã khớp từng dòng với nguồn public.
2. `student_performance` được sinh trên 25 cột gốc; `age_group` và `parent_edu_group` luôn tính lại từ `age`, `Medu`, `Fedu` ở giai đoạn đánh giá. Fairness chính là `sex × parent_edu_group`.
3. OULAD dùng `gender × imd_band`, Dropout dùng `Gender × Scholarship holder`.
4. Nhãn `Probability=1` của Dropout rất có khả năng là `Graduate`, KHÔNG nên gọi là `Dropout` nếu chưa xác minh upstream từ nguồn. Giữ nhãn 0/1 nguyên vẹn, không thay đổi giữa các lượt.
5. Các cột kinh tế `GDP`, `Inflation rate`, `Unemployment rate` giữ giá trị float, có lựa chọn ràng buộc joint tuple. Báo cáo hậu xử lý theo từng cột; kết quả là **raw generator + repair**, không chứng minh generator tự học được ràng buộc.
6. WGD đo max TPR - min TPR giữa các nhóm giao nhau, trùng ý nghĩa Equal Opportunity Difference theo TPR; không tuyên bố hai phép đo độc lập. Báo cáo đầy đủ DP, EOdds và bảng TPR/FPR từng nhóm.
7. Hash synthetic giữa ba seed, `from_checkpoint`, tỷ lệ chỉnh sửa, tỷ lệ trùng train, nhóm ít mẫu phải được đánh giá trước khi viết kết luận. Tỷ lệ trùng bản ghi không tự chứng minh rò rỉ quyền riêng tư.
8. Three seeds chỉ hỗ trợ phân tích độ dao động mang tính mô tả. Không dùng kết quả smoke test trong bài.
9. `PUBLICATION_CHECK.json` là bộ kiểm tra kỹ thuật, KHÔNG thay thế phản biện khoa học. Nếu `BLOCKED`, phải sửa lỗi và chạy lại hoặc đánh giá lại.

## Khi xảy ra lỗi

- Đọc **traceback lỗi đầu tiên**, không chỉ dòng cuối. Không sửa các tệp CSV hoặc benchmark.py ở giữa lần chạy, vì checkpoint có kiểm tra chữ ký mã và dữ liệu.
- Có thể chạy lại chính launcher `RUN_1_FREE.ps1` hoặc `RUN_2_LLM_PAID.ps1` sau khi dừng: checkpoint hợp lệ được nạp lại. Nếu nâng cấp code/dependencies giữa chừng, dùng thư mục output mới, KHÔNG đổi chữ ký checkpoint.
- Nếu `TABFAIRGAN` không cài/chạy được: không ghi phương pháp này thành hoàn thành. Tập kết quả thiếu phải được nêu rõ, không thay bằng số giả.
- Nếu thiếu RAM/GPU: giảm thông số chỉ bằng phiên bản nghiên cứu MỚI, ghi lại toàn bộ cấu hình, không trộn các lượt với cấu hình cũ.

## Tài liệu đi kèm

- `PROTOCOL_FOR_PAPER.md`: mô tả phương pháp, fairness, TSTR, chỉ số, giới hạn.
- `DATA_PROVENANCE_ORIGINAL.md`: nguồn và giới hạn chứng minh nhãn.
- `DATASET_PUBLIC_REVIEW.md`: các bằng chứng đối chiếu public từ bản trước.
- `DATA_FINGERPRINTS.json`: hash đúng sáu CSV đã đóng băng.
- `verify_inputs.py`: kiểm tra hash trước khi chạy, không tải thêm dữ liệu.
- `tests/`: kiểm thử cơ bản không cần API.

## Phiên bản được chọn

- Khuyên dùng Python 3.11; SDV 1.39.0; TabFairGAN 0.1.0; gpt-4o-mini (OpenAI API chính thức).
- Không có bảo đảm mã chạy được với mọi bản Windows, CPU/GPU hay mọi phiên bản thư viện; cần smoke-test SDV/TabFairGAN thực tế trên môi trường của người nghiên cứu.
