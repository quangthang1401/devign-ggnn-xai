# Hướng dẫn chuẩn bị máy i5-14400F (Windows 11) & chạy trích xuất Joern 100% BigVul

Cấu hình tối ưu mặc định trong script: **`5` worker song song × `-J-Xmx2500m`** (~10–12.5 GB RAM đỉnh, thoải mái với 15–20 GB RAM trống + NVMe SSD).

---

## Phần 1: Cài đặt trên máy mới (chưa có gì — mất ~10 phút)

### Bước 1: Cài Java 21 (bắt buộc để chạy Joern)
- Tải **Eclipse Temurin JDK 21 (Windows x64 MSI)** tại: https://adoptium.net/temurin/releases/?version=21
- Cài đặt bình thường (tick chọn **Add to PATH** và **Set JAVA_HOME**).
- Kiểm tra trong PowerShell mới:
  ```powershell
  java -version
  ```

### Bước 2: Tải & giải nén Joern CLI
- Tải file `joern-cli.zip` bản mới nhất tại: https://github.com/joernio/joern/releases/latest
- Giải nén vào ổ NVMe, ví dụ: `C:\tools\joern-cli\` (bên trong có sẵn `joern-parse.bat` và `joern.bat`).
- Kiểm tra nhanh:
  ```powershell
  C:\tools\joern-cli\joern-parse.bat --help
  ```

### Bước 3: Cài Python 3.11+ và 4 thư viện nhẹ
- Tải Python 3.11 hoặc 3.12 (tick **Add Python to PATH**): https://www.python.org/downloads/
- Cài thư viện cần thiết:
  ```powershell
  pip install pandas numpy scikit-learn tree-sitter tree-sitter-c
  ```

### Bước 4: Chuẩn bị dữ liệu & thư mục script (đặt trên ổ NVMe SSD)
1. Tải file gốc **`MSR_data_cleaned.csv`** (từ Kaggle `khoatrandinh/linevd` → `external/external/MSR_data_cleaned/MSR_data_cleaned.csv` hoặc từ BigVul GitHub) đặt vào ví dụ: `D:\bigvul_joern\MSR_data_cleaned.csv`.
2. Copy 2 file script từ máy này sang cùng thư mục `D:\bigvul_joern\`:
   - `extract_bigvul_joern_cpg.py`
   - `export_line_cpg.sc`

---

## Phần 2: Chạy thử 200 hàm (kiểm tra 30 giây) → Chạy full 188,636 hàm

### 1. Chạy test nhanh 200 hàm (xác nhận Joern + Java + đường dẫn chạy chuẩn 100%)
```powershell
python D:\bigvul_joern\extract_bigvul_joern_cpg.py `
  --csv D:\bigvul_joern\MSR_data_cleaned.csv `
  --out-dir D:\bigvul_joern\test_200 `
  --joern-bin-dir C:\tools\joern-cli `
  --workers 2 --batch-size 100 --max-rows 200
```
- Nếu thấy log `joern_ok=.../100` và in ra `=== JOERN EXTRACTION AUDIT REPORT ===` là thành công!

### 2. Chạy FULL 100% BigVul (`188,636` hàm — 5 workers, hỗ trợ Resume)
```powershell
python D:\bigvul_joern\extract_bigvul_joern_cpg.py `
  --csv D:\bigvul_joern\MSR_data_cleaned.csv `
  --out-dir D:\bigvul_joern\full_out `
  --joern-bin-dir C:\tools\joern-cli `
  --workers 5 --batch-size 1000 --xmx 2500m
```
- **Hỗ trợ tạm dừng & chạy tiếp (Resume):** mỗi lô `1,000` hàm xong sẽ lưu ngay vào `full_out\batches\batch_XXXX.jsonl.gz`. Nếu tắt máy giữa chừng, chỉ cần chạy lại đúng lệnh trên, các lô đã xong sẽ tự động `skipped`.
- **Kết quả đầu ra cuối cùng:**
  - `D:\bigvul_joern\full_out\bigvul_joern_line_cpg.jsonl.gz` *(1 file nén duy nhất ~300–600 MB — upload thẳng lên Kaggle Dataset cho v5.6)*
  - `D:\bigvul_joern\full_out\audit_report.json` *(báo cáo kiểm toán chứng minh 0% shortcut)*
