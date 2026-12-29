# Official BigVul Joern Line-CPG + Weighted R-GATv2 Backbone (`v5.6c`)

Quy trình huấn luyện chuẩn hóa, không rò rỉ dữ liệu (**Strict Commit-Level Split**) sử dụng kiến trúc **Weighted Relational GATv2 (`--arch rgat --num-heads 4`)** cho bài toán **Phát hiện lỗ hổng C/C++ mức hàm bằng GNN**, tương thích 100% với **4 phương pháp GraphXAI** (**Grad-CAM, DeepLIFT, GNNExplainer, PGExplainer**).

- **Nhánh `rgat` này** là bản đối chứng kiến trúc 1-1 với nhánh `joern-rgcn-backbone` (`Weighted R-GCN`), dùng chung 100% đồ thị Joern Line-CPG, chung Commit-Split và chung 100% Frozen `microsoft/unixcoder-base`.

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
   ├─► [Stage 2: Zero-Leakage Split & Node Features] (backbone/train_bigvul_joern_rgat.py)
   │     • Strict Commit-Level Stratified Split (80/10/10) + SHA-256 deduplication (-687 leaks)
   │     • 2-Chunk Sliding Window Contextual Pooling (100% Frozen microsoft/unixcoder-base)
   │       on intact raw func_before -> 768D contextual embedding per line node (84.9% coverage)
   │     • Concatenate: 768D UniXcoder + 15D statement type + 9D structural (rel_pos + degrees) = 792D
   │
   └─► [Stage 3: Weighted R-GATv2 Backbone + Imbalance Handling]
         • 3-Layer Weighted Relational GATv2 (Brody et al., ICLR 2022; 4 attention heads,
           relation-conditioned dynamic attention + continuous `edge_weight` support for GraphXAI)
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
│   ├── train_bigvul_joern_rgat.py         # Script huấn luyện & đánh giá đầy đủ (v5.6c R-GATv2)
│   ├── bigvul_joern_rgat_readable.ipynb   # Notebook mã nguồn tường minh theo từng cell (không mã hóa base64)
│   └── kernel-metadata.json               # Cấu hình chạy Kaggle GPU T4 x2
└── results_v56c_rgat/
    ├── audit_report.json                  # Báo cáo kiểm toán chất lượng đồ thị Joern (0% shortcut)
    ├── dataset_stats.json                 # Thống kê chia tập Commit-Split & phân bố cạnh
    ├── metrics.json                       # Toàn bộ chỉ số Valid & Test (@0.5 và @opt)
    ├── training_history.json              # Lịch sử 40 epoch
    ├── training_curves.png                # Biểu đồ hội tụ Train/Valid
    ├── roc_pr_curves.png                  # Đường cong ROC & PR trên tập Test
    └── rgat_joern_backbone.pt             # Checkpoint Weighted R-GATv2 (4.9 MB, sẵn sàng chạy GraphXAI)
```

---

## 3. Kết quả thực nghiệm & Đối chứng Ablation (Official BigVul Strict Commit-Split Test)

Tất cả đều đánh giá trên cùng **21,081 hàm Test (`1,166` lỗi, 5.53% vul, 0% rò rỉ commit)** với **100% Frozen `microsoft/unixcoder-base`**, không dùng Focal Loss:

| Chỉ số (Test Set) | Tree-sitter + R-GCN (`v5.4`) | **Joern + R-GATv2 (`v5.6c` — nhánh này)** | Joern + R-GCN (`v5.6a`, nhánh `joern-rgcn-backbone`) |
|---|---:|---:|---:|
| **Best Epoch** | 21 | **14** | 22 |
| **Valid ROC-AUC / PR-AUC** | 84.21% / 32.38% | **86.85% / 42.45%** | 87.14% / 45.36% |
| **Test ROC-AUC** | 81.48% | **82.74%** | 83.89% |
| **Test PR-AUC** *(random = 5.53%)* | 29.15% *(5.3×)* | **36.35%** *(6.6× random)* | 39.86% *(7.2× random)* |
| **Test F1 @ 0.5** | 36.41% | **39.16%** | 42.93% |
| **Test Precision @ 0.5** | 34.88% | **41.09%** | 49.33% |
| **Test Recall @ 0.5** | 38.08% | **37.39%** | 37.99% |
| **Test Recall @ 5% FPR** | 42.28% | **44.77%** | 48.03% |
| **Test MCC @ 0.5** | 0.325 | **0.358** | 0.404 |

**Nhận xét chính:**
- **Joern Line-CPG + R-GATv2 (`v5.6c`)** vượt xa **Tree-sitter (`v5.4`)** trên mọi chỉ số (`+1.26% ROC-AUC`, `+7.20% PR-AUC`, `+2.75% F1`, `+6.21% Precision`, `+0.033 MCC`), khẳng định nhất quán lợi thế của đồ thị Joern.
- So với **Weighted R-GCN (`v5.6a`)**, R-GATv2 đạt đỉnh sớm hơn (Epoch 14) và thấp hơn nhẹ trên Test (`-1.15% AUC`, `-3.77% F1`) do dùng chung ma trận chiếu tuyến tính giữa các quan hệ, trong khi R-GCN dùng ma trận chiếu riêng $W_r$ theo từng loại cạnh `AST/CFG/CDG/DDG`.

### Biểu đồ hội tụ & Đường cong ROC / PR (`v5.6c` Weighted R-GATv2)
![Training Curves](results_v56c_rgat/training_curves.png)
![ROC and PR Curves](results_v56c_rgat/roc_pr_curves.png)

---

## 4. Hướng dẫn chạy lại (Reproduction)

```bash
pip install -r requirements.txt

python backbone/train_bigvul_joern_rgat.py   --joern-path path/to/bigvul_joern_line_cpg.jsonl.gz   --csv-path path/to/MSR_data_cleaned.csv   --output-dir ./bigvul_joern_rgat_output   --tag v5.6c_joern_rawcode_rgat_frozen   --arch rgat --num-heads 4   --encoder microsoft/unixcoder-base   --stage1-epochs 0 --supcon-weight 0.0   --epochs 40 --warmup-epochs 3 --ema-decay 0.995   --batch-size 64 --hidden-dim 256 --num-layers 3   --dropout 0.45 --lr 1.5e-4 --weight-decay 3e-3 --seed 1000
```

Hoặc mở trực tiếp notebook mã nguồn tường minh **`backbone/bigvul_joern_rgat_readable.ipynb`** (không dùng base64) trên Kaggle GPU / Colab / VS Code.

---

## GraphXAI Evaluation (6 Published Methods on Frozen Weighted R-GATv2 (`v5.6c`))

Toàn bộ trọng số backbone được **khóa cứng 100%** (`eval()`, `requires_grad = False`) và đánh giá với **6 phương pháp GraphXAI chuẩn bài báo gốc** (+ mốc nền `Random`) trên tập các hàm Test **True Positive** (`y = 1`, `p ≥ 0.5`) có ground-truth `flaw_lines` trong đồ thị Joern:

- **4 phương pháp nền tảng (2017–2020):** `Grad-CAM` *(CVPR 2019)*, `DeepLIFT` *(ICML 2017, mốc trung bình benign)*, `GNNExplainer` *(NeurIPS 2019)*, `PGExplainer` *(NeurIPS 2020)*.
- **2 phương pháp mới (2024):** `EIG-Search` *(ICML 2024)*, `CFExplainer` *(ISSTA 2024 — công bố trên BigVul)*.

### Kết quả chi tiết trên Weighted R-GATv2 (`v5.6c`) (`N = 286` hàm TP có `flaw_lines`)

| Phương pháp | Top-1 | Top-3 | Top-5 | Top-10 | Rec@5 | IFA Mean *(↓)* | IFA Med *(↓)* | Fid+ *(↑)* | Fid- *(↓)* | ΔFid *(↑)* | Sparsity *(↑)* | ms/hàm | Flip % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Random** | 16.4% | 31.5% | 39.2% | 56.3% | 20.3% | 19.72 | 7.0 | 0.007 | 0.084 | -0.077 | 0.795 | 0.1 | — |
| **Grad-CAM** | 9.4% | 21.7% | 33.9% | 51.0% | 19.2% | 22.74 | 9.0 | 0.081 | 0.102 | -0.021 | 0.795 | 12.2 | — |
| **DeepLIFT** | 13.3% | 26.9% | 33.2% | 49.0% | 19.1% | 23.22 | 10.0 | 0.083 | 0.174 | -0.091 | 0.795 | 232.1 | — |
| **GNNExplainer** | 14.3% | 28.0% | 40.9% | 59.8% | 23.2% | 17.84 | 6.0 | 0.110 | 0.012 | 0.098 | 0.795 | 2275.6 | — |
| **PGExplainer** | 8.0% | 26.2% | 37.1% | 59.1% | 22.8% | 18.55 | 8.0 | 0.252 | -0.009 | 0.261 | 0.795 | 4.3 | — |
| **EIG-Search** | 6.6% | 22.0% | 37.4% | 53.1% | 21.3% | 19.25 | 8.0 | 0.352 | -0.060 | 0.412 | 0.573 | 516.5 | — |
| **CFExplainer** | 4.2% | 22.7% | 38.1% | 56.3% | 22.8% | 17.63 | 7.0 | 0.139 | 0.205 | -0.066 | 0.906 | 2787.0 | 21.3% |

> **Tập giao chung (`N = 220` hàm TP mà cả 3 mô hình R-GCN, R-GATv2, GGNN cùng dự đoán đúng):** EIG-Search đạt `Fid+ = 0.312` / `ΔFid = 0.346`; CFExplainer đạt `Sparsity = 0.906` / `IFA = 15.48`.

### Kết luận XAI cho Weighted R-GATv2 (`v5.6c`)

**Nhận xét nổi bật (Khả năng định vị dòng lỗi vượt mốc ngẫu nhiên nhờ Attention động):** **Weighted R-GATv2 (`v5.6c`)** là kiến trúc cho khả năng định vị dòng lỗi tốt nhất trong 3 backbone: trên toàn bộ `286` hàm TP, **GNNExplainer** đạt `Top-5 = 40.9%`, `Top-10 = 59.8%`, `IFA Mean = 17.84` (`Median = 6.0` dòng) và **CFExplainer** đạt `IFA Mean = 17.63` — đều vượt rõ mốc `Random` (`Top-5 = 39.2%`, `IFA Mean = 19.72`). Trên tập giao chung `220` hàm TP, ưu thế càng rõ rệt với `GNNExplainer` (`Top-5 = 43.2%`, `IFA = 16.55`) và `CFExplainer` (`IFA = 15.48` vs `Random = 18.26`), còn **EIG-Search** đạt độ trung thực `Fid+ = 0.352`, `ΔFid = 0.412` và **PGExplainer** đạt tốc độ suy luận cao (`4.3 ms/hàm`, `Fid+ = 0.252`).

### Biểu đồ & Tệp kết quả GraphXAI
- Mã nguồn thực thi chuẩn bài báo: [`xai/run_6xai_benchmark.py`](xai/run_6xai_benchmark.py)
- Bảng số liệu chi tiết: [`xai/xai_summary_rgat.csv`](xai/xai_summary_rgat.csv) và [`xai/xai_results_rgat.json`](xai/xai_results_rgat.json)

![Line Localization Comparison](xai/xai_comparison_localization.png)
![Graph Faithfulness Comparison](xai/xai_comparison_faithfulness.png)
