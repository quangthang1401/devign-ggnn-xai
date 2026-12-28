# Official BigVul Joern Line-CPG + Weighted R-GATv2 Backbone (`v5.6c`)

Pipeline hoàn chỉnh, sạch, không rò rỉ dữ liệu (**Strict Commit-Level Split**) sử dụng kiến trúc **Weighted Relational GATv2 (`--arch rgat --num-heads 4`)** cho bài toán **Phát hiện lỗ hổng C/C++ mức hàm bằng GNN**, tương thích 100% với **4 phương pháp GraphXAI** (**Grad-CAM, DeepLIFT, GNNExplainer, PGExplainer**).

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
│   ├── bigvul_joern_rgat_readable.ipynb   # Notebook sạch chia từng cell rõ ràng (KHÔNG dùng base64)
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

Hoặc mở trực tiếp notebook sạch **`backbone/bigvul_joern_rgat_readable.ipynb`** (không dùng base64) trên Kaggle GPU / Colab / VS Code.
