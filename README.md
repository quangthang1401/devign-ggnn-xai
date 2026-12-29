# Official BigVul Joern Line-CPG + Pairwise Contrastive Weighted GGNN (`v5.7b`)

Quy trình huấn luyện không rò rỉ dữ liệu (**Strict Commit-Level Split**) nâng cấp từ nhánh **Weighted GGNN (`v5.6d`)** bằng **Pairwise / Contrastive Training trên cặp `(func_before, func_after)`** (lấy cảm hứng từ **PrimeVul — ICSE 2025**) kết hợp **Header-Masked Sparse Attention Readout**, nhằm hạn chế hiện tượng học tương quan giả (spurious correlations) từ dòng chữ ký hàm (`Line-1 Header Bias`) và ngữ cảnh dự án, đồng thời giữ nguyên **100% Frozen UniXcoder** và khả năng tương thích **GraphXAI**.

- **Điểm khác biệt cốt lõi so với 3 nhánh `v5.6` (`joern-rgcn-backbone`, `rgat`, `ggnn-unixcoder`):**
  1. **Huấn luyện theo cặp `(G_before, G_after)`:** Với mỗi hàm có lỗ hổng trong tập Train (`7,342` cặp hợp lệ), tạo đồ thị đối chiếu bản đã vá `G_after` (căn dòng bằng `difflib`, kế thừa nguyên cạnh Joern của các dòng giữ nguyên và nối `CFG/DDG` cho các dòng mới vá) để làm **Hard-Negative** trực tiếp.
  2. **Hàm mất mát Pairwise Contrastive (`pairwise-weight = 0.3`):** Kết hợp `0.5 × Hard-Negative CE(G_after, 0)` + **Pairwise Margin Ranking** (`margin = 1.0`) + **Cosine Separation** (`cos ≤ 0.3`) giúp bộ lan truyền hồi quy GRU (`WeightedGGNNPropagator`, 3 bước) bỏ qua phần mã nguồn trùng lặp (90–98%) và tập trung vào vùng mã nguồn bị sửa đổi.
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
   └─► [Stage 3: Pairwise Contrastive Weighted GGNN + Header-Masked Readout]
         • 3-Step Weighted GGNN Propagator (4 relations, GRUCell + LayerNorm, continuous edge_weight)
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
│   ├── train_bigvul_joern_pairwise.py          # Script huấn luyện và đánh giá Pairwise GGNN (v5.7b)
│   └── bigvul_joern_v57b_pairwise_ggnn.ipynb   # Notebook thực thi nối tiếp Backbone và 6-XAI
├── results_v57b_pairwise_ggnn/
│   ├── audit_report.json                       # Báo cáo kiểm toán chất lượng đồ thị Joern
│   ├── metrics.json                            # Chỉ số Test chuẩn (@0.5) và PrimeVul Pairwise
│   ├── training_history.json                   # Lịch sử huấn luyện 60 epoch
│   ├── training_curves.png                     # Biểu đồ hội tụ Loss và Validation Metrics
│   ├── roc_pr_curves.png                       # Đường cong ROC và Precision-Recall trên tập Test
│   └── ggnn_pairwise_backbone.pt               # Checkpoint Pairwise Weighted GGNN (4.4 MB, sẵn sàng XAI)
└── xai/
    ├── run_6xai_v57_multiarch.py               # Script benchmark 6 phương pháp GraphXAI
    ├── xai_v57_summary.csv                     # Bảng tổng hợp kết quả định vị dòng và độ trung thực
    └── xai_v57_summary.json                    # Kết quả XAI dạng JSON
```

---

## 3. Kết quả Backbone trên Official BigVul (Strict Commit-Split Test)

Tất cả mô hình được đánh giá trên cùng **21,081 hàm Test (`1,166` hàm có lỗ hổng, tỷ lệ 5.53%, 0% rò rỉ commit)** với **100% Frozen `microsoft/unixcoder-base`**, không sử dụng Focal Loss:

| Chỉ số (Test Set `func_before`) | **Pairwise GGNN (`v5.7b` — nhánh này)** | Pairwise R-GCN (`v5.7b`) | Pairwise R-GATv2 (`v5.7b`) | Standard GGNN (`v5.6d`) |
|---|---:|---:|---:|---:|
| **Best Epoch** | **30 / 60** | 43 / 60 | 34 / 60 | 20 / 40 |
| **Test ROC-AUC** | 84.39% *(+2.46% vs v5.6d)* | 84.44% | **`85.14%`** | 81.93% |
| **Test PR-AUC** *(random = 5.53%)* | 35.02% *(6.3×)* | **37.79%** *(6.8×)* | 35.56% *(6.4×)* | 35.13% *(6.4×)* |
| **Test F1 @ 0.5** | 37.87% | 39.81% | 38.09% | **40.12%** |
| **Test Precision @ 0.5** | 36.55% | 37.67% | 31.31% | **38.59%** |
| **Test Recall @ 0.5** | 39.28% | 42.20% | **`48.63%`** | 41.77% |
| **Test Recall @ 5% FPR** | 42.97% | **45.37%** | 43.57% | 45.20% |
| **Test MCC @ 0.5** | 0.341 | 0.361 | 0.346 | **0.365** |
| **Test Balanced Acc @ 0.5** | 67.64% | 69.05% | **`71.19%`** | 68.94% |
| **Test CE Loss** | **`0.2156`** *(thấp nhất)* | 0.2344 | 0.2521 | — |

### Đánh giá cặp theo chuẩn PrimeVul (ICSE 2025) — `N = 1,117` cặp Test `(func_before, func_after)`

| Chỉ số Pairwise *(Test Pairs)* | Giá trị (`v5.7b`, `pw=0.3`) | Ý nghĩa |
|---|---:|---|
| **P-C** *(Pair-Correct: `before=1, after=0`)* | **`39.39%`** | Dự đoán đúng đồng thời cả bản lỗi và bản đã vá |
| **P-V** *(Pair-Vulnerable: `before=1, after=1`)* | **`0.98%`** | Tỷ lệ dự đoán nhầm cả hai phiên bản đều có lỗ hổng |
| **P-B** *(Pair-Benign: `before=0, after=0`)* | `58.55%` | Bỏ sót cả hai phiên bản trong cặp |
| **P-R** *(Pair-Reversed: `before=0, after=1`)* | `1.07%` | Dự đoán đảo ngược nhãn |
| **Mean Prob Gap `P(before) − P(after)`** | **`+0.3728`** | Khoảng cách xác suất trung bình giữa hàm lỗi và bản vá |

### Biểu đồ hội tụ và đường cong ROC / PR (`v5.7b` Pairwise GGNN, `pw=0.3`)
![Training Curves](results_v57b_pairwise_ggnn/training_curves.png)
![ROC and PR Curves](results_v57b_pairwise_ggnn/roc_pr_curves.png)

---

## 4. Kết quả Benchmark 6 phương pháp GraphXAI (`N = 314` đồ thị TP)

Đánh giá trên `314` đồ thị dương tính đúng (TP) có nhãn dòng lỗi thuộc tập Test `func_before`, áp dụng chuẩn lọc dòng chữ ký hàm (`Header-Filtered`) và chuẩn hóa bậc nút có trọng số nút đích (`0.65 dst + 0.35 src`):

| Phương pháp | Top-1 (%) | Top-3 (%) | Top-5 (%) | Top-10 (%) | Recall@10 (%) | IFA Mean ↓ | IFA Med ↓ | Fid+ ↑ | Fid− ↓ | ΔFid ↑ | Sparsity ↑ | ms/đồ thị | CF Flip (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Random (baseline)* | *17.83* | *37.26* | *47.13* | *63.69* | *46.83* | *17.14* | *5.0* | *0.062* | *0.457* | *-0.395* | *0.795* | *0.1* | — |
| Attn-Gate *(nội tại)* | 13.38 | 28.66 | 43.31 | 59.87 | **47.23** | **17.00** | 6.0 | 0.284 | 0.222 | 0.061 | 0.795 | **4.9** | — |
| EIG-Node | 6.69 | 29.30 | 43.95 | 60.19 | 45.88 | 17.20 | 5.5 | 0.461 | 0.169 | 0.292 | 0.795 | 25.0 | — |
| Grad-CAM | 14.97 | 29.30 | 42.99 | 60.51 | **47.73** | 17.17 | 7.0 | 0.097 | 0.400 | -0.303 | 0.795 | 11.1 | — |
| **DeepLIFT** | 7.01 | 27.07 | 43.31 | 62.74 | 46.58 | **16.17** | 6.0 | **0.480** | 0.178 | 0.303 | 0.795 | 216.7 | — |
| **GNNExplainer** | 7.64 | 27.39 | 38.85 | 59.55 | 46.79 | 17.29 | 7.0 | **0.564** | **0.022** | **0.543** | 0.795 | 2262.5 | — |
| PGExplainer | 11.15 | 24.52 | 38.22 | 55.10 | 43.01 | 17.85 | 8.0 | 0.253 | 0.249 | 0.004 | 0.795 | **5.7** | — |
| **EIG-Search** | 11.78 | 27.39 | 41.72 | **64.33** | **48.91** | **16.74** | 6.0 | **0.525** | **0.028** | **0.498** | 0.687 | 481.0 | — |
| **CFExplainer** | 11.15 | 29.30 | 41.08 | 59.24 | 46.15 | **15.52** | 7.0 | 0.209 | 0.166 | 0.043 | **0.903** | 2677.7 | **35.67** |

**Kết luận chính từ đánh giá Pairwise GGNN (`v5.7b`, `pw=0.3`):**
- So với GGNN tiêu chuẩn (`v5.6d`), huấn luyện theo cặp giúp **Test ROC-AUC tăng `+2.46%`** (`81.93% → 84.39%`) trong khi gần như giữ nguyên `PR-AUC` (`35.02%`) và đạt **Test CE Loss thấp nhất trong cả 3 mô hình `v5.7b`** (`0.2156`), cùng tỷ lệ đoán nhầm cả cặp `P-V = 0.98%`.
- Về GraphXAI, **Pairwise GGNN** đạt độ trung thực cao nhất với **GNNExplainer** (`Fid+ = 0.564`, `ΔFid = 0.543`), **CFExplainer** đạt `IFA Mean = 15.52` (thấp nhất trong cả 3 kiến trúc `v5.7b`, `Sparsity = 0.903`, `CF Flip = 35.67%`), và **EIG-Search** vượt mốc ngẫu nhiên đồng thời trên `Top-10` (`64.33%`), `Recall@10` (`48.91%`) và `IFA Mean` (`16.74`).

---

## 5. Hướng dẫn chạy lại (Reproduction)

```bash
pip install -r requirements.txt

python backbone/train_bigvul_joern_pairwise.py   --joern-path path/to/bigvul_joern_line_cpg.jsonl.gz   --csv-path path/to/MSR_data_cleaned.csv   --output-dir ./bigvul_v57b_pairwise_ggnn_output   --tag v5.7b_joern_pairwise_ggnn_60ep   --arch ggnn   --encoder microsoft/unixcoder-base   --pairwise-weight 0.3 --pairwise-margin 1.0 --pairwise-cos-weight 0.25   --attn-ent-weight 0.02 --mask-header-readout   --epochs 60 --warmup-epochs 4 --ema-decay 0.995   --batch-size 64 --hidden-dim 256 --num-layers 3 --num-bases 4   --dropout 0.45 --lr 1.5e-4 --weight-decay 3e-3 --seed 1000

python xai/run_6xai_v57_multiarch.py   --joern-path path/to/bigvul_joern_line_cpg.jsonl.gz   --csv-path path/to/MSR_data_cleaned.csv   --ckpt-path ./bigvul_v57b_pairwise_ggnn_output/ggnn_pairwise_backbone.pt   --output-dir ./v57b_ggnn_6xai_output
```

Hoặc chạy trực tiếp notebook **`backbone/bigvul_joern_v57b_pairwise_ggnn.ipynb`** (đã tích hợp nối tiếp cả huấn luyện backbone và đánh giá 6 phương pháp GraphXAI).
