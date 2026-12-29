# Official BigVul Joern Line-CPG + Weighted GGNN + Frozen UniXcoder (`v5.6d`)

Quy trình huấn luyện chuẩn hóa, không rò rỉ dữ liệu (**Strict Commit-Level Split**) nâng cấp trực tiếp kiến trúc **GGNN** (*Li et al., ICLR 2016 / Devign / ReVeal*) bằng **đồ thị Joern Line-CPG đã qua kiểm định + 100% Frozen Contextual UniXcoder** (thay thế Word2Vec tĩnh `169D`), tương thích hoàn toàn với **GraphXAI** (**Grad-CAM, DeepLIFT, GNNExplainer, PGExplainer, EIG-Search, CFExplainer, IDEA**).

- **Nhánh `ggnn-unixcoder` này** là một phần trong bộ 3 nhánh đối chứng kiến trúc GNN trên cùng dữ liệu Joern Line-CPG (`ggnn-unixcoder`, `rgat`, `joern-rgcn-backbone`), chứng minh rõ nút thắt lớn nhất của ReVeal/Devign gốc nằm ở **Word2Vec tĩnh** và **xử lý mất cân bằng**, chứ không phải bản thân kiến trúc GGNN.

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
   │
   ├─► [Stage 2: Zero-Leakage Split & Node Features] (backbone/train_bigvul_joern_ggnn.py)
   │     • Strict Commit-Level Stratified Split (80/10/10) + SHA-256 deduplication (-687 leaks)
   │     • 2-Chunk Sliding Window Contextual Pooling (100% Frozen microsoft/unixcoder-base)
   │       on intact raw func_before -> 768D contextual embedding per line node (84.9% coverage)
   │     • Concatenate: 768D UniXcoder + 15D statement type + 9D structural (rel_pos + degrees) = 792D
   │
   └─► [Stage 3: Multi-Relational Weighted GGNN + Imbalance Handling]
         • 3-Step Multi-Relational GGNN (dedicated W_r per relation + shared GRUCell + LayerNorm,
           continuous `edge_weight` support for GNNExplainer / PGExplainer / CFExplainer)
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
│   ├── train_bigvul_joern_ggnn.py         # Script huấn luyện & đánh giá đầy đủ (v5.6d GGNN)
│   ├── bigvul_joern_ggnn_readable.ipynb   # Notebook mã nguồn tường minh theo từng cell (không mã hóa base64)
│   └── kernel-metadata.json               # Cấu hình chạy Kaggle GPU T4 x2
└── results_v56d_ggnn/
    ├── audit_report.json                  # Báo cáo kiểm toán chất lượng đồ thị Joern (0% shortcut)
    ├── dataset_stats.json                 # Thống kê chia tập Commit-Split & phân bố cạnh
    ├── metrics.json                       # Toàn bộ chỉ số Valid & Test (@0.5 và @opt)
    ├── training_history.json              # Lịch sử 40 epoch
    ├── training_curves.png                # Biểu đồ hội tụ Train/Valid
    ├── roc_pr_curves.png                  # Đường cong ROC & PR trên tập Test
    └── ggnn_joern_backbone.pt             # Checkpoint Weighted GGNN (4.4 MB, sẵn sàng chạy GraphXAI)
```

---

## 3. Bảng đối chứng đầy đủ 4 phiên bản (Official BigVul Strict Commit-Split Test)

Tất cả đánh giá trên cùng **21,081 hàm Test (`1,166` lỗi, 5.53% vul, 0% rò rỉ commit)** với **100% Frozen `microsoft/unixcoder-base`**, không dùng Focal Loss:

| Chỉ số (Test Set) | Tree-sitter + R-GCN (`v5.4`) | **Joern + GGNN (`v5.6d` — nhánh này)** | Joern + R-GATv2 (`v5.6c`, nhánh `rgat`) | Joern + R-GCN (`v5.6a`, nhánh `joern-rgcn-backbone`) |
|---|---:|---:|---:|---:|
| **Best Epoch** | 21 | **20** | 14 | 22 |
| **Test ROC-AUC** | 81.48% | **81.93%** | 82.74% | **83.89%** |
| **Test PR-AUC** *(random = 5.53%)* | 29.15% *(5.3×)* | **35.13%** *(6.4× random)* | 36.35% *(6.6×)* | **39.86%** *(7.2× random)* |
| **Test F1 @ 0.5** | 36.41% | **40.12%** | 39.16% | **42.93%** |
| **Test Precision @ 0.5** | 34.88% | **38.59%** | 41.09% | **49.33%** |
| **Test Recall @ 0.5** | 38.08% | **41.77%** *(cao nhất)* | 37.39% | 37.99% |
| **Test Recall @ 5% FPR** | 42.28% | **45.20%** | 44.77% | **48.03%** |
| **Test MCC @ 0.5** | 0.325 | **0.365** | 0.358 | **0.404** |
| **Test Balanced Acc @ 0.5** | 66.96% | **68.94%** *(cao nhất)* | 67.13% | 67.85% |

**Kết luận khoa học nổi bật:**
- Thay thế **Word2Vec tĩnh (`169D`)** bằng **Frozen 2-Chunk Contextual UniXcoder (`768D`)** trên đồ thị **Joern Line-CPG** giúp chính kiến trúc **GGNN** khắc phục hiện tượng suy giảm hội tụ, đạt **`81.93% ROC-AUC`, `40.12% F1`, `41.77% Recall` (cao nhất trong 3 kiến trúc)** và vượt **R-GATv2** ở cả `F1@0.5`, `Recall@5%FPR` lẫn `MCC`.
- Khi nâng từ GGNN (trọng số dùng chung qua các bước `GRUCell`) lên **Weighted R-GCN** (3 lớp độc lập + Residual + Basis Decomposition), hiệu năng tiếp tục tăng mạnh lên **`83.89% ROC-AUC / 39.86% PR-AUC / 42.93% F1 / 0.404 MCC`**.

### Biểu đồ hội tụ & Đường cong ROC / PR (`v5.6d` Weighted GGNN + Frozen UniXcoder)
![Training Curves](results_v56d_ggnn/training_curves.png)
![ROC and PR Curves](results_v56d_ggnn/roc_pr_curves.png)

---

## 4. Hướng dẫn chạy lại (Reproduction)

```bash
pip install -r requirements.txt

python backbone/train_bigvul_joern_ggnn.py   --joern-path path/to/bigvul_joern_line_cpg.jsonl.gz   --csv-path path/to/MSR_data_cleaned.csv   --output-dir ./bigvul_joern_ggnn_output   --tag v5.6d_joern_rawcode_ggnn_frozen   --arch ggnn   --encoder microsoft/unixcoder-base   --stage1-epochs 0 --supcon-weight 0.0   --epochs 40 --warmup-epochs 3 --ema-decay 0.995   --batch-size 64 --hidden-dim 256 --num-layers 3   --dropout 0.45 --lr 1.5e-4 --weight-decay 3e-3 --seed 1000
```

Hoặc mở trực tiếp notebook mã nguồn tường minh **`backbone/bigvul_joern_ggnn_readable.ipynb`** (không dùng base64) trên Kaggle GPU / Colab / VS Code.

---

## GraphXAI Evaluation (6 Published Methods on Frozen Weighted GGNN (`v5.6d`))

Toàn bộ trọng số backbone được **khóa cứng 100%** (`eval()`, `requires_grad = False`) và đánh giá với **6 phương pháp GraphXAI chuẩn bài báo gốc** (+ mốc nền `Random`) trên tập các hàm Test **True Positive** (`y = 1`, `p ≥ 0.5`) có ground-truth `flaw_lines` trong đồ thị Joern:

- **4 phương pháp nền tảng (2017–2020):** `Grad-CAM` *(CVPR 2019)*, `DeepLIFT` *(ICML 2017, mốc trung bình benign)*, `GNNExplainer` *(NeurIPS 2019)*, `PGExplainer` *(NeurIPS 2020)*.
- **2 phương pháp mới (2024):** `EIG-Search` *(ICML 2024)*, `CFExplainer` *(ISSTA 2024 — công bố trên BigVul)*.

### Kết quả chi tiết trên Weighted GGNN (`v5.6d`) (`N = 340` hàm TP có `flaw_lines`)

| Phương pháp | Top-1 | Top-3 | Top-5 | Top-10 | Rec@5 | IFA Mean *(↓)* | IFA Med *(↓)* | Fid+ *(↑)* | Fid- *(↓)* | ΔFid *(↑)* | Sparsity *(↑)* | ms/hàm | Flip % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Random** | 14.1% | 28.8% | 42.4% | 59.1% | 23.6% | 15.98 | 6.0 | -0.013 | -0.049 | 0.037 | 0.795 | 0.1 | — |
| **Grad-CAM** | 6.5% | 20.0% | 28.5% | 47.1% | 15.8% | 19.74 | 10.0 | -0.025 | -0.065 | 0.040 | 0.795 | 13.0 | — |
| **DeepLIFT** | 2.9% | 18.8% | 32.4% | 56.8% | 19.9% | 16.13 | 8.0 | 0.074 | -0.073 | 0.147 | 0.795 | 246.5 | — |
| **GNNExplainer** | 7.7% | 25.9% | 35.0% | 53.5% | 21.9% | 18.06 | 9.0 | 0.013 | -0.084 | 0.097 | 0.795 | 3445.1 | — |
| **PGExplainer** | 0.9% | 16.8% | 26.8% | 45.0% | 15.0% | 18.91 | 10.5 | 0.004 | 0.020 | -0.017 | 0.795 | 6.6 | — |
| **EIG-Search** | 4.7% | 23.2% | 34.1% | 54.1% | 21.5% | 17.89 | 8.0 | 0.433 | -0.104 | 0.537 | 0.583 | 537.3 | — |
| **CFExplainer** | 7.9% | 22.9% | 33.2% | 53.2% | 20.6% | 18.30 | 9.0 | 0.197 | -0.078 | 0.275 | 0.920 | 4247.4 | 32.4% |

> **Tập giao chung (`N = 220` hàm TP mà cả 3 mô hình R-GCN, R-GATv2, GGNN cùng dự đoán đúng):** EIG-Search đạt `Fid+ = 0.339` / `ΔFid = 0.397`; CFExplainer đạt `Sparsity = 0.914` / `IFA = 17.72`.

### Kết luận XAI cho Weighted GGNN (`v5.6d`)

**Nhận xét nổi bật (Mức độ phụ thuộc cấu trúc cạnh cao nhất: `GGNN > R-GATv2 > R-GCN`):** Nhờ cơ chế cập nhật trạng thái tuần hoàn `GRUCell` không có nhánh cộng `self_loop(x)` đi thẳng, **Weighted GGNN (`v5.6d`)** là kiến trúc nhạy nhất với cấu trúc cạnh CPG trong cả 3 mô hình: **EIG-Search (ICML 2024)** đạt độ trung thực cao nhất toàn thực nghiệm (`Fid+ = 0.433`, `Fid- = -0.104`, `ΔFid = 0.537`), còn **CFExplainer (ISSTA 2024)** đạt tỷ lệ lật dự đoán cao nhất (`Flip Rate = 32.4%`, so với `21.3%` trên R-GATv2 và `19.1%` trên R-GCN) với độ thưa rất cao (`Sparsity = 0.920`, chỉ xóa ~8% cạnh).

### Biểu đồ & Tệp kết quả GraphXAI
- Mã nguồn thực thi chuẩn bài báo: [`xai/run_6xai_benchmark.py`](xai/run_6xai_benchmark.py)
- Bảng số liệu chi tiết: [`xai/xai_summary_ggnn.csv`](xai/xai_summary_ggnn.csv) và [`xai/xai_results_ggnn.json`](xai/xai_results_ggnn.json)

![Line Localization Comparison](xai/xai_comparison_localization.png)
![Graph Faithfulness Comparison](xai/xai_comparison_faithfulness.png)
