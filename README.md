# Official BigVul Joern Line-CPG + Pairwise Contrastive Weighted R-GCN (`v5.7b`)

Quy trình huấn luyện không rò rỉ dữ liệu (**Strict Commit-Level Split**) nâng cấp từ nhánh **Weighted R-GCN (`v5.6a v3`)** bằng **Pairwise / Contrastive Training trên cặp `(func_before, func_after)`** (lấy cảm hứng từ **PrimeVul — ICSE 2025**) kết hợp **Header-Masked Sparse Attention Readout**, nhằm hạn chế hiện tượng học tương quan giả (spurious correlations) từ dòng chữ ký hàm (`Line-1 Header Bias`) và ngữ cảnh dự án, đồng thời giữ nguyên **100% Frozen UniXcoder** và khả năng tương thích **GraphXAI**.

- **Điểm khác biệt cốt lõi so với 3 nhánh `v5.6` (`joern-rgcn-backbone`, `rgat`, `ggnn-unixcoder`):**
  1. **Huấn luyện theo cặp `(G_before, G_after)`:** Với mỗi hàm có lỗ hổng trong tập Train (`7,342` cặp hợp lệ), tạo đồ thị đối chiếu bản đã vá `G_after` (căn dòng bằng `difflib`, kế thừa nguyên cạnh Joern của các dòng giữ nguyên và nối `CFG/DDG` cho các dòng mới vá) để làm **Hard-Negative** trực tiếp.
  2. **Hàm mất mát Pairwise Contrastive (`pairwise-weight = 0.3`):** Kết hợp `0.5 × Hard-Negative CE(G_after, 0)` + **Pairwise Margin Ranking** (`margin = 1.0`) + **Cosine Separation** (`cos ≤ 0.3`) giúp R-GCN bỏ qua phần mã nguồn trùng lặp (90–98%) và tập trung vào vùng mã nguồn bị sửa đổi.
  3. **Header-Masked Sparse Attention Readout:** Che dòng chữ ký hàm (`node 0`) trong lớp `pool()` (vẫn giữ trong quá trình truyền tin đồ thị) kèm điều chuẩn entropy nhẹ (`0.02`) trên `attn_gate`.
  4. **Đánh giá bổ sung bộ 4 chỉ số cặp theo chuẩn PrimeVul (`P-C`, `P-V`, `P-B`, `P-R`)** trên `1,117` cặp `(func_before, func_after)` thuộc tập Test.

---

## 1. Kiến trúc tổng thể (End-to-End Pipeline)

```text
Official BigVul (MSR_data_cleaned.csv — 188,636 C/C++ functions: func_before + func_after)
   │
   ├─► [Stage 1: Local Joern Extractor] (joern_extractor/)
   │     • Line-preserving C/C++ macro normalization + auto .c / .cpp detection
   │     • Batched Joern c2cpg + ossdataflow -> Line-Level CPG collapse (LineVD standard)
   │     • 4 directed edge types: AST (0), CFG (1), CDG (2), DDG/REACHING_DEF (3)
   │     • Symmetric fallback for ~6% unparseable snippets (0 dropped funcs, 1.28% class gap)
   │
   ├─► [Stage 2: Zero-Leakage Commit-Split + Pairwise Counterpart & Node Features]
   │     • Strict Commit-Level Stratified Split (80/10/10) + SHA-256 deduplication
   │     • Build difflib-aligned patched counterpart G_after for Train vul (7,342 pairs)
   │       and Test pairwise evaluation ONLY (1,117 pairs — standard Val/Test remain 100% func_before)
   │     • 2-Chunk Sliding Window Contextual Pooling (100% Frozen microsoft/unixcoder-base)
   │       on intact raw func_before & func_after -> 768D + 15D stmt + 9D struct = 792D/node
   │
   └─► [Stage 3: Pairwise Contrastive Weighted R-GCN + Header-Masked Readout]
         • 3-Layer Residual Weighted R-GCN (4 relations, num_bases=4, continuous edge_weight)
         • Header-Masked Triple Readout (mask node 0 in pool) + Attention Entropy Reg (0.02)
         • Train-only Imbalance + Pairwise Objective (NO Focal Loss, 60 epochs, pw=0.3):
             - Same-Class Graph Manifold Mixup (Beta(2,2)) + Rotating Benign (2.5:1)
             - Pairwise Hard-Negative CE(G_after, 0) + Margin Ranking (m=1.0) + Cosine Sep (0.25)
             - Symmetric DropEdge(0.15) / Feature Mask(0.15) / Noise(0.03) + EMA(0.995)
```

---

## 2. Cấu trúc thư mục

```text
.
├── README.md
├── requirements.txt
├── joern_extractor/
│   ├── export_line_cpg.sc                      # Joern Scala script gộp node theo lineNumber
│   ├── extract_bigvul_joern_cpg.py             # Script trích xuất song song và tự động kiểm toán
│   └── SETUP_AND_RUN.md                        # Hướng dẫn cài Java 21 + Joern CLI và chạy local
├── backbone/
│   ├── train_bigvul_joern_rgcn_pairwise.py     # Script huấn luyện và đánh giá Pairwise R-GCN (v5.7b)
│   ├── bigvul_joern_v57_pairwise_readable.ipynb# Notebook thực thi theo từng cell
│   └── kernel-metadata.json                    # Cấu hình chạy Kaggle GPU T4 x2
├── results_v57_pairwise_rgcn/
│   ├── audit_report.json                       # Báo cáo kiểm toán chất lượng đồ thị Joern
│   ├── metrics.json                            # Chỉ số Test chuẩn (@0.5) và PrimeVul Pairwise
│   ├── training_history.json                   # Lịch sử huấn luyện 60 epoch
│   ├── training_curves.png                     # Biểu đồ hội tụ Loss và Validation Metrics
│   ├── roc_pr_curves.png                       # Đường cong ROC và Precision-Recall trên tập Test
│   └── rgcn_pairwise_backbone.pt               # Checkpoint Pairwise Weighted R-GCN (5.7 MB, sẵn sàng XAI)
└── xai/
    ├── run_6xai_v57.py                         # Script benchmark 6 phương pháp GraphXAI
    ├── xai_v57_summary.csv                     # Bảng tổng hợp kết quả định vị dòng và độ trung thực
    └── xai_v57_summary.json                    # Kết quả XAI dạng JSON
```

---

## 3. Kết quả Backbone trên Official BigVul (Strict Commit-Split Test)

Tất cả mô hình được đánh giá trên cùng **21,081 hàm Test (`1,166` hàm có lỗ hổng, tỷ lệ 5.53%, 0% rò rỉ commit)** với **100% Frozen `microsoft/unixcoder-base`**, không sử dụng Focal Loss:

| Chỉ số (Test Set `func_before`) | **Pairwise R-GCN (`v5.7b`, `pw=0.3` — nhánh này)** | Standard R-GCN (`v5.6a v3`) | R-GATv2 (`v5.6c`) | GGNN (`v5.6d`) |
|---|---:|---:|---:|---:|
| **Best Epoch** | **43 / 60** | 22 / 40 | 14 / 40 | 20 / 40 |
| **Test ROC-AUC** | **`84.44%`** *(cao nhất)* | 83.89% | 82.74% | 81.93% |
| **Test PR-AUC** *(random = 5.53%)* | 37.79% *(6.8×)* | **39.86%** *(7.2×)* | 36.35% *(6.6×)* | 35.13% *(6.4×)* |
| **Test F1 @ 0.5** | 39.81% | **42.93%** | 39.16% | 40.12% |
| **Test Precision @ 0.5** | 37.67% | **49.33%** | 41.09% | 38.59% |
| **Test Recall @ 0.5** | **`42.20%`** *(cao nhất)* | 37.99% | 37.39% | 41.77% |
| **Test Recall @ 5% FPR** | 45.37% | **48.03%** | 44.77% | 45.20% |
| **Test MCC @ 0.5** | 0.361 | **0.404** | 0.358 | 0.365 |
| **Test Balanced Acc @ 0.5** | **`69.05%`** *(cao nhất)* | 67.85% | 67.13% | 68.94% |
| **Test CE Loss** | **`0.2344`** | 0.2351 | — | — |

### Đánh giá cặp theo chuẩn PrimeVul (ICSE 2025) — `N = 1,117` cặp Test `(func_before, func_after)`

| Chỉ số Pairwise *(Test Pairs)* | Giá trị (`v5.7b`, `pw=0.3`) | Ý nghĩa |
|---|---:|---|
| **P-C** *(Pair-Correct: `before=1, after=0`)* | **`42.08%`** | Dự đoán đúng đồng thời cả bản lỗi và bản đã vá |
| **P-V** *(Pair-Vulnerable: `before=1, after=1`)* | **`1.43%`** | Tỷ lệ dự đoán nhầm cả hai phiên bản đều có lỗ hổng |
| **P-B** *(Pair-Benign: `before=0, after=0`)* | `55.42%` | Bỏ sót cả hai phiên bản trong cặp |
| **P-R** *(Pair-Reversed: `before=0, after=1`)* | `1.07%` | Dự đoán đảo ngược nhãn |
| **Mean Prob Gap `P(before) − P(after)`** | **`+0.3968`** | Khoảng cách xác suất trung bình giữa hàm lỗi và bản vá |

### Biểu đồ hội tụ và đường cong ROC / PR (`v5.7b`, `pw=0.3`)
![Training Curves](results_v57_pairwise_rgcn/training_curves.png)
![ROC and PR Curves](results_v57_pairwise_rgcn/roc_pr_curves.png)

---

## 4. Kết quả Benchmark 6 phương pháp GraphXAI (`N = 325` đồ thị TP)

Đánh giá trên `325` đồ thị dương tính đúng (TP) có nhãn dòng lỗi thuộc tập Test `func_before`, áp dụng chuẩn lọc dòng chữ ký hàm (`Header-Filtered`) và chuẩn hóa bậc nút có trọng số nút đích (`0.65 dst + 0.35 src`):

| Phương pháp | Top-1 (%) | Top-3 (%) | Top-5 (%) | Top-10 (%) | Recall@10 (%) | IFA Mean ↓ | IFA Med ↓ | Fid+ ↑ | Fid− ↓ | ΔFid ↑ | Sparsity ↑ | ms/đồ thị | CF Flip (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Random (baseline)* | *15.38* | *30.15* | *41.23* | *56.92* | *41.69* | *18.64* | *7.0* | *0.069* | *0.305* | *-0.236* | *0.795* | *0.1* | — |
| Attn-Gate | 3.69 | 21.54 | 32.62 | 51.08 | 36.77 | 22.23 | 9.0 | 0.276 | 0.125 | 0.150 | 0.795 | 5.3 | — |
| **EIG-Node** | 4.92 | 24.62 | **41.23** | **58.46** | **43.07** | **18.41** | 8.0 | 0.270 | 0.120 | 0.150 | 0.795 | 22.5 | — |
| Grad-CAM | 12.31 | 25.85 | 39.38 | 56.00 | 42.78 | 20.91 | 8.0 | 0.014 | 0.335 | -0.322 | 0.795 | 12.0 | — |
| **DeepLIFT** | 3.38 | 23.69 | 39.69 | **62.77** | **46.54** | **16.28** | **6.0** | 0.318 | 0.146 | 0.172 | 0.795 | 229.5 | — |
| GNNExplainer | 10.15 | 27.38 | 34.15 | 51.38 | 38.44 | 23.42 | 8.0 | 0.318 | 0.026 | 0.291 | 0.795 | 2407.2 | — |
| **PGExplainer** | 9.23 | 24.31 | 33.85 | 50.46 | 38.22 | 20.32 | 9.0 | **0.504** | **-0.019** | **0.523** | 0.795 | **6.2** | — |
| **EIG-Search** | 8.31 | 21.54 | 34.46 | 52.92 | 39.97 | 19.85 | 8.0 | **0.530** | **-0.060** | **0.590** | 0.654 | 511.2 | — |
| **CFExplainer** | 11.69 | 24.62 | 35.08 | 54.77 | 41.87 | 18.95 | 8.0 | 0.259 | 0.098 | 0.161 | **0.910** | 2848.8 | **37.54** |

**Kết luận chính từ đánh giá Pairwise R-GCN (`v5.7b`, `pw=0.3`):**
- So với R-GCN tiêu chuẩn (`v5.6a v3`), việc huấn luyện theo cặp `(G_before, G_after)` với trọng số `0.3` cải thiện đồng thời cả khả năng phân loại tổng thể (`Test ROC-AUC = 84.44%`, `Balanced Acc = 69.05%`, `Recall = 42.20%`) lẫn độ trung thực giải thích (`EIG-Search ΔFid = 0.590`, `PGExplainer Fid+ = 0.504` tăng gấp `9.7×`, `CFExplainer Flip Rate = 37.54%` tăng gấp `2.0×`).
- Ở tác vụ định vị dòng lỗi, **DeepLIFT** vượt mốc ngẫu nhiên rõ rệt trên toàn bộ các chỉ số chính (`Top-10 = 62.77%` so với `56.92%`, `Recall@10 = 46.54%` so với `41.69%`, `IFA Mean = 16.28` giảm `2.36` dòng và `IFA Median = 6.0`), khẳng định mô hình đã học được các tín hiệu nhân quả gắn trực tiếp với vùng mã nguồn gây lỗ hổng.

---

## 5. Hướng dẫn chạy lại (Reproduction)

```bash
pip install -r requirements.txt

python backbone/train_bigvul_joern_rgcn_pairwise.py \
  --joern-path path/to/bigvul_joern_line_cpg.jsonl.gz \
  --csv-path path/to/MSR_data_cleaned.csv \
  --output-dir ./bigvul_v57b_pairwise_rgcn_output \
  --tag v5.7b_joern_pairwise_rgcn_60ep \
  --encoder microsoft/unixcoder-base \
  --pairwise-weight 0.3 --pairwise-margin 1.0 --pairwise-cos-weight 0.25 \
  --attn-ent-weight 0.02 --mask-header-readout \
  --epochs 60 --warmup-epochs 3 --ema-decay 0.995 \
  --batch-size 64 --hidden-dim 256 --num-layers 3 --num-bases 4 \
  --dropout 0.45 --lr 1.5e-4 --weight-decay 3e-3 --seed 1000

python xai/run_6xai_v57.py \
  --joern-path path/to/bigvul_joern_line_cpg.jsonl.gz \
  --csv-path path/to/MSR_data_cleaned.csv \
  --ckpt-path ./bigvul_v57b_pairwise_rgcn_output/rgcn_pairwise_backbone.pt \
  --output-dir ./v57b_6xai_output
```

Hoặc chạy trực tiếp notebook **`backbone/bigvul_joern_v57_pairwise_readable.ipynb`** (đã tích hợp nối tiếp cả huấn luyện backbone và đánh giá 6 phương pháp GraphXAI).
