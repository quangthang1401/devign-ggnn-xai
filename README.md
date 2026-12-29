# Official BigVul Joern Line-CPG + Weighted R-GCN Backbone (`v5.6a`)

Quy trình huấn luyện chuẩn hóa, không rò rỉ dữ liệu (**Strict Commit-Level Split**) cho bài toán **Phát hiện lỗ hổng C/C++ mức hàm bằng GNN**, thiết kế sẵn để tích hợp trực tiếp **4 phương pháp GraphXAI** (**Grad-CAM, DeepLIFT, GNNExplainer, PGExplainer**).

- **Nhánh này chỉ chứa trọn bộ pipeline đã chốt (`v5.6a v3`):** trích xuất đồ thị Joern Line-CPG → đóng gói đặc trưng 2-Chunk Frozen UniXcoder → huấn luyện Weighted R-GCN → kết quả, biểu đồ và checkpoint `rgcn_joern_backbone.pt`.

---

## 1. Kiến trúc tổng thể (End-to-End Pipeline)

```text
Official BigVul (MSR_data_cleaned.csv — 188,636 C/C++ functions)
   │
   ├─► [Stage 1: Local Joern Extractor] (joern_extractor/)
   │     • Line-preserving C/C++ macro normalization + auto .c / .cpp detection
   │     • Batched Joern c2cpg + ossdataflow -> Line-Level CPG collapse (LineVD standard)
   │     • 4 directed edge types: AST (0), CFG (1), CDG (2), DDG/REACHING_DEF (3)
   │     • Symmetric fallback for ~6% unparseable snippets (0 dropped funcs, 1.28% class gap)
   │     • Output: bigvul_joern_line_cpg.jsonl.gz (110.9 MB, 93.82% Joern coverage)
   │
   ├─► [Stage 2: Zero-Leakage Split & Node Features] (backbone/train_bigvul_joern_rgcn.py)
   │     • Strict Commit-Level Stratified Split (80/10/10) + SHA-256 deduplication (-687 leaks)
   │     • 2-Chunk Sliding Window Contextual Pooling (100% Frozen microsoft/unixcoder-base)
   │       on intact raw func_before -> 768D contextual embedding per line node (84.9% coverage)
   │     • Concatenate: 768D UniXcoder + 15D statement type + 9D structural (rel_pos + degrees) = 792D
   │
   └─► [Stage 3: Weighted R-GCN Backbone + Imbalance Handling]
         • 3-Layer Weighted R-GCN (basis decomposition B=4, Residual + LayerNorm + GELU)
           with continuous `edge_weight` support for GNNExplainer / PGExplainer
         • Triple Readout: Mean + Max + Gated Attention Pooling (3 × 256D)
         • Train-only Imbalance Handling (NO Focal Loss):
             - Same-Class Graph Manifold Mixup (Beta(2,2) on vul=1)
             - Dynamic Rotating Benign Sampling (100% benign pool rotated at 2.5:1)
             - Symmetric DropEdge(0.15) / Feature Mask(0.15) / Noise(0.03) + EMA(0.995)
```

---

## 2. Cấu trúc thư mục

```text
.
├── README.md
├── requirements.txt
├── joern_extractor/
│   ├── export_line_cpg.sc                 # Joern Scala script gộp node theo lineNumber (AST/CFG/CDG/DDG)
│   ├── extract_bigvul_joern_cpg.py        # Script trích xuất song song nhiều worker + tự động kiểm toán
│   └── SETUP_AND_RUN.md                   # Hướng dẫn cài Java 21 + Joern CLI và chạy local
├── backbone/
│   ├── train_bigvul_joern_rgcn.py         # Script huấn luyện & đánh giá đầy đủ (v5.6a v3)
│   ├── bigvul_joern_rgcn_readable.ipynb   # Notebook mã nguồn tường minh theo từng cell (không mã hóa base64)
│   └── kernel-metadata.json               # Cấu hình chạy Kaggle GPU T4 x2
└── results_v56a_rgcn/
    ├── audit_report.json                  # Báo cáo kiểm toán chất lượng đồ thị Joern (0% shortcut)
    ├── dataset_stats.json                 # Thống kê chia tập Commit-Split & phân bố cạnh
    ├── metrics.json                       # Toàn bộ chỉ số Valid & Test (@0.5 và @opt)
    ├── training_history.json              # Lịch sử 40 epoch
    ├── training_curves.png                # Biểu đồ hội tụ Train/Valid
    ├── roc_pr_curves.png                  # Đường cong ROC & PR trên tập Test
    └── rgcn_joern_backbone.pt             # Checkpoint Weighted R-GCN (5.7 MB, sẵn sàng chạy GraphXAI)
```

---

## 3. Dữ liệu & Kiểm toán chất lượng đồ thị Joern (`results_v56a_rgcn/audit_report.json`)

- **Nguồn gốc:** Official BigVul `MSR_data_cleaned.csv` (*Fan et al., MSR 2020*).
- **Kiểm toán đồ thị Joern (trước khi huấn luyện):**
  - Tổng số hàm: **`188,636`** (`177,736` benign / `10,900` vul) — **0 hàm bị rớt**.
  - Tỷ lệ parse Joern thành công: **`93.82%`** (`benign_0 = 93.75%`, `vul_1 = 95.03%`, độ lệch lớp chỉ **`1.28%`** → không bị bias mất hàm theo lớp).
  - Chất lượng toàn vẹn đồ thị: **`0.00%` self-loops**, **`0.00%` duplicate edges**, **`0.00%` dangling edges**.
  - Sẵn sàng cho định vị dòng lỗi GraphXAI: **`87.23%`** dòng lỗi `flaw_lines` được bảo toàn trong tập node; **`90.32%`** số dòng lỗi giữ lại có cạnh `CDG`/`DDG` gắn trực tiếp.
- **Thống kê sau Strict Commit-Level Split & SHA-256 Deduplication (`186,090` hàm duy nhất sau khử trùng lặp):**

| Tập dữ liệu | Tổng hàm | Hàm lỗi (`vul=1`) | Tỷ lệ lỗi | Ghi chú |
|---|---:|---:|---:|---|
| **Train** | 147,640 | 8,155 | 5.52% | Loại bỏ 687 hàm trùng SHA-256 với Val/Test |
| **Valid** | 17,369 | 956 | 5.50% | Giữ nguyên 100% phân phối tự nhiên |
| **Test** | 21,081 | 1,166 | 5.53% | Giữ nguyên 100% tự nhiên (`857` hàm lỗi có sẵn `flaw_lines`) |

- **Phân bố 4 loại cạnh Joern (trên 186,090 đồ thị hợp lệ, trung bình `19.36` node / `121.77` cạnh):**
  - `AST`: `3,590,167` | `CFG`: `3,934,126` | `CDG`: `2,278,844` | `DDG (REACHING_DEF)`: `12,856,177`

---

## 4. Kết quả chính thức (`v5.6a v3` — Official BigVul Strict Commit-Split Test)

So sánh đối chứng 1-1 trong cùng điều kiện (**100% Frozen `microsoft/unixcoder-base`**, cùng Commit-Split, cùng Weighted R-GCN, không dùng Focal Loss):

| Chỉ số (Test Set — 21,081 hàm / 1,166 lỗi) | Tree-sitter Statement-CPG (`v5.4`) | **Joern Line-CPG (`v5.6a v3`)** | Cải thiện (Joern vs Tree-sitter) |
|---|---:|---:|---:|
| **Valid ROC-AUC (Peak / Best Ep 22)** | 84.80% / 84.21% | **88.01% / 87.14%** | **+3.21%** |
| **Test ROC-AUC** | 81.48% | **83.89%** | **+2.41%** |
| **Test PR-AUC** *(random baseline = 5.53%)* | 29.15% *(5.3×)* | **39.86%** *(7.2× random)* | **+10.71%** |
| **Test F1 @ 0.5** | 36.41% | **42.93%** *(opt 43.10%)* | **+6.52%** |
| **Test Precision @ 0.5** | 34.88% | **49.33%** | **+14.45%** |
| **Test Recall @ 0.5** | 38.08% | **37.99%** | Tương đương |
| **Test Recall @ 5% FPR** | 42.28% | **48.03%** | **+5.75%** |
| **Test MCC @ 0.5** | 0.325 | **0.404** | **+0.079** |
| **Test Accuracy @ 0.5** | 92.64% | **94.41%** | **+1.77%** |

### Biểu đồ hội tụ & Đường cong ROC / PR
![Training Curves](results_v56a_rgcn/training_curves.png)
![ROC and PR Curves](results_v56a_rgcn/roc_pr_curves.png)

---

## 5. Hướng dẫn tái lập (Reproduction)

### Bước 1: Cài đặt thư viện
```bash
pip install -r requirements.txt
```

### Bước 2: Trích xuất đồ thị Joern Line-CPG (hoặc dùng file đã trích sẵn)
Xem hướng dẫn cài Java 21 + Joern CLI chi tiết trong `joern_extractor/SETUP_AND_RUN.md`, sau đó chạy:
```bash
python joern_extractor/extract_bigvul_joern_cpg.py \
  --csv path/to/MSR_data_cleaned.csv \
  --out-dir joern_out \
  --joern-bin-dir path/to/joern-cli \
  --workers 6 --batch-size 1000 --xmx 2500m
```
Đầu ra: `joern_out/bigvul_joern_line_cpg.jsonl.gz` (~111 MB) và `joern_out/audit_report.json`.

### Bước 3: Huấn luyện Weighted R-GCN Backbone (`v5.6a v3`)
Có thể mở trực tiếp notebook mã nguồn tường minh **`backbone/bigvul_joern_rgcn_readable.ipynb`** (trên Kaggle GPU T4 × 2 / Colab / VS Code) hoặc chạy dòng lệnh:
```bash
python backbone/train_bigvul_joern_rgcn.py \
  --joern-path path/to/bigvul_joern_line_cpg.jsonl.gz \
  --csv-path path/to/MSR_data_cleaned.csv \
  --output-dir ./bigvul_joern_rgcn_output \
  --tag v5.6a_joern_rawcode_frozen \
  --encoder microsoft/unixcoder-base \
  --stage1-epochs 0 \
  --supcon-weight 0.0 \
  --epochs 40 --warmup-epochs 3 --ema-decay 0.995 \
  --batch-size 64 --hidden-dim 256 --num-layers 3 --num-bases 4 \
  --dropout 0.45 --lr 1.5e-4 --weight-decay 3e-3 --seed 1000
```

---

## 6. Sẵn sàng cho giai đoạn GraphXAI tiếp theo
Checkpoint `results_v56a_rgcn/rgcn_joern_backbone.pt` (5.7 MB) lưu đầy đủ `model_state_dict` và `config` (`in_dim=792`, `hidden_dim=256`, `num_relations=4`, `num_layers=3`). Lớp `WeightedRGCNLayer` hỗ trợ tham số `edge_weight` liên tục và khả vi 100%, tương thích trực tiếp với **Grad-CAM, DeepLIFT, GNNExplainer, và PGExplainer** để chấm **Fidelity+, Fidelity−, Sparsity** và **Top-K Line Accuracy** trên `flaw_lines`.

---

## GraphXAI Evaluation (6 Published Methods on Frozen Weighted R-GCN (`v5.6a v3`))

Toàn bộ trọng số backbone được **khóa cứng 100%** (`eval()`, `requires_grad = False`) và đánh giá với **6 phương pháp GraphXAI chuẩn bài báo gốc** (+ mốc nền `Random`) trên tập các hàm Test **True Positive** (`y = 1`, `p ≥ 0.5`) có ground-truth `flaw_lines` trong đồ thị Joern:

- **4 phương pháp nền tảng (2017–2020):** `Grad-CAM` *(CVPR 2019)*, `DeepLIFT` *(ICML 2017, mốc trung bình benign)*, `GNNExplainer` *(NeurIPS 2019)*, `PGExplainer` *(NeurIPS 2020)*.
- **2 phương pháp mới (2024):** `EIG-Search` *(ICML 2024)*, `CFExplainer` *(ISSTA 2024 — công bố trên BigVul)*.

### Kết quả chi tiết trên Weighted R-GCN (`v5.6a v3`) (`N = 294` hàm TP có `flaw_lines`)

| Phương pháp | Top-1 | Top-3 | Top-5 | Top-10 | Rec@5 | IFA Mean *(↓)* | IFA Med *(↓)* | Fid+ *(↑)* | Fid- *(↓)* | ΔFid *(↑)* | Sparsity *(↑)* | ms/hàm | Flip % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Random** | 12.6% | 29.2% | 41.8% | 58.8% | 25.1% | 16.40 | 6.0 | 0.008 | 0.003 | 0.005 | 0.794 | 0.1 | — |
| **Grad-CAM** | 5.8% | 22.4% | 32.6% | 49.7% | 18.4% | 21.53 | 10.0 | -0.006 | 0.017 | -0.022 | 0.794 | 12.5 | — |
| **DeepLIFT** | 4.4% | 19.7% | 33.7% | 53.7% | 19.8% | 18.40 | 8.5 | 0.003 | 0.005 | -0.002 | 0.794 | 236.6 | — |
| **GNNExplainer** | 6.1% | 25.5% | 35.4% | 54.8% | 19.9% | 20.41 | 7.5 | 0.052 | -0.051 | 0.103 | 0.794 | 3333.3 | — |
| **PGExplainer** | 8.2% | 28.2% | 39.1% | 55.1% | 22.1% | 19.84 | 8.0 | 0.045 | -0.041 | 0.085 | 0.794 | 6.6 | — |
| **EIG-Search** | 5.4% | 22.4% | 37.8% | 56.8% | 22.9% | 16.57 | 8.0 | 0.269 | -0.070 | 0.338 | 0.514 | 498.8 | — |
| **CFExplainer** | 10.2% | 24.1% | 37.4% | 55.8% | 24.4% | 17.67 | 8.0 | 0.116 | 0.039 | 0.077 | 0.897 | 4100.2 | 19.1% |

> **Tập giao chung (`N = 220` hàm TP mà cả 3 mô hình R-GCN, R-GATv2, GGNN cùng dự đoán đúng):** EIG-Search đạt `Fid+ = 0.213` / `ΔFid = 0.262`; CFExplainer đạt `Sparsity = 0.905` / `IFA = 17.57`.

### Kết luận XAI cho Weighted R-GCN (`v5.6a v3`)

**Nhận xét nổi bật (Nhóm phương pháp XAI 2024 vs Nền tảng 2017–2020):** Trên backbone khóa cứng **Weighted R-GCN (`v5.6a v3`)**, nhóm phương pháp mới năm 2024 vượt trội rõ rệt về độ trung thực và độ gọn: **EIG-Search (ICML 2024)** đạt độ trung thực cao nhất (`Fid+ = 0.269`, `Fid- = -0.070`, `ΔFid = 0.338`), không phụ thuộc seed và chạy nhanh gấp ~7–8 lần GNNExplainer/CFExplainer (`498.8 ms/hàm`); trong khi **CFExplainer (ISSTA 2024)** tạo lời giải thích gọn nhất (`Sparsity = 0.897`, chỉ chọn ~10% cạnh) cùng `Top-1 = 10.2%` và `Recall@5 = 24.4%` cao nhất trong 6 phương pháp.

### Biểu đồ & Tệp kết quả GraphXAI
- Mã nguồn thực thi chuẩn bài báo: [`xai/run_6xai_benchmark.py`](xai/run_6xai_benchmark.py)
- Bảng số liệu chi tiết: [`xai/xai_summary_rgcn.csv`](xai/xai_summary_rgcn.csv) và [`xai/xai_results_rgcn.json`](xai/xai_results_rgcn.json)

![Line Localization Comparison](xai/xai_comparison_localization.png)
![Graph Faithfulness Comparison](xai/xai_comparison_faithfulness.png)
