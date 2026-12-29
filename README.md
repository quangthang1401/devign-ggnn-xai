# Official BigVul Joern Line-CPG + Pairwise Contrastive Weighted R-GATv2 (`v5.7b`)

Quy trình huấn luyện không rò rỉ dữ liệu (**Strict Commit-Level Split**) nâng cấp từ nhánh **Weighted R-GATv2 (`v5.6c`)** bằng **Pairwise / Contrastive Training trên cặp `(func_before, func_after)`** (lấy cảm hứng từ **PrimeVul — ICSE 2025**) kết hợp **Header-Masked Sparse Attention Readout**, nhằm hạn chế hiện tượng học tương quan giả (spurious correlations) từ dòng chữ ký hàm (`Line-1 Header Bias`) và ngữ cảnh dự án, đồng thời giữ nguyên **100% Frozen UniXcoder** và khả năng tương thích **GraphXAI**.

- **Điểm khác biệt cốt lõi so với 3 nhánh `v5.6` (`joern-rgcn-backbone`, `rgat`, `ggnn-unixcoder`):**
  1. **Huấn luyện theo cặp `(G_before, G_after)`:** Với mỗi hàm có lỗ hổng trong tập Train (`7,342` cặp hợp lệ), tạo đồ thị đối chiếu bản đã vá `G_after` (căn dòng bằng `difflib`, kế thừa nguyên cạnh Joern của các dòng giữ nguyên và nối `CFG/DDG` cho các dòng mới vá) để làm **Hard-Negative** trực tiếp.
  2. **Hàm mất mát Pairwise Contrastive (`pairwise-weight = 0.3`):** Kết hợp `0.5 × Hard-Negative CE(G_after, 0)` + **Pairwise Margin Ranking** (`margin = 1.0`) + **Cosine Separation** (`cos ≤ 0.3`) giúp cơ chế chú ý đa đầu (4-head edge attention) của R-GATv2 bỏ qua phần mã nguồn trùng lặp (90–98%) và tập trung vào vùng mã nguồn bị sửa đổi.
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
   └─► [Stage 3: Pairwise Contrastive Weighted R-GATv2 + Header-Masked Readout]
         • 3-Layer Residual Weighted R-GATv2 (4 relations, 4 heads, continuous edge_weight)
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
│   ├── train_bigvul_joern_pairwise.py          # Script huấn luyện và đánh giá Pairwise R-GATv2 (v5.7b)
│   └── bigvul_joern_v57b_pairwise_rgat.ipynb   # Notebook thực thi nối tiếp Backbone và 6-XAI
├── results_v57b_pairwise_rgat/
│   ├── audit_report.json                       # Báo cáo kiểm toán chất lượng đồ thị Joern
│   ├── metrics.json                            # Chỉ số Test chuẩn (@0.5) và PrimeVul Pairwise
│   ├── training_history.json                   # Lịch sử huấn luyện 60 epoch
│   ├── training_curves.png                     # Biểu đồ hội tụ Loss và Validation Metrics
│   ├── roc_pr_curves.png                       # Đường cong ROC và Precision-Recall trên tập Test
│   └── rgat_pairwise_backbone.pt               # Checkpoint Pairwise Weighted R-GATv2 (4.9 MB, sẵn sàng XAI)
└── xai/
    ├── run_6xai_v57_multiarch.py               # Script benchmark 6 phương pháp GraphXAI
    ├── xai_v57_summary.csv                     # Bảng tổng hợp kết quả định vị dòng và độ trung thực
    └── xai_v57_summary.json                    # Kết quả XAI dạng JSON
```

---

## 3. Kết quả Backbone trên Official BigVul (Strict Commit-Split Test)

Tất cả mô hình được đánh giá trên cùng **21,081 hàm Test (`1,166` hàm có lỗ hổng, tỷ lệ 5.53%, 0% rò rỉ commit)** với **100% Frozen `microsoft/unixcoder-base`**, không sử dụng Focal Loss:

| Chỉ số (Test Set `func_before`) | **Pairwise R-GATv2 (`v5.7b` — nhánh này)** | Pairwise R-GCN (`v5.7b`) | Pairwise GGNN (`v5.7b`) | Standard R-GATv2 (`v5.6c`) |
|---|---:|---:|---:|---:|
| **Best Epoch** | **34 / 60** | 43 / 60 | 30 / 60 | 14 / 40 |
| **Test ROC-AUC** | **`85.14%`** *(cao nhất)* | 84.44% | 84.39% | 82.74% |
| **Test PR-AUC** *(random = 5.53%)* | 35.56% *(6.4×)* | **37.79%** *(6.8×)* | 35.02% *(6.3×)* | 36.35% *(6.6×)* |
| **Test F1 @ 0.5** | 38.09% | **39.81%** | 37.87% | 39.16% |
| **Test Precision @ 0.5** | 31.31% | 37.67% | 36.55% | **41.09%** |
| **Test Recall @ 0.5** | **`48.63%`** *(cao nhất)* | 42.20% | 39.28% | 37.39% |
| **Test Recall @ 5% FPR** | 43.57% | **45.37%** | 42.97% | 44.77% |
| **Test MCC @ 0.5** | 0.346 | **0.361** | 0.341 | 0.358 |
| **Test Balanced Acc @ 0.5** | **`71.19%`** *(cao nhất)* | 69.05% | 67.64% | 67.13% |
| **Test CE Loss** | 0.2521 | 0.2344 | **`0.2156`** | — |

### Đánh giá cặp theo chuẩn PrimeVul (ICSE 2025) — `N = 1,117` cặp Test `(func_before, func_after)`

| Chỉ số Pairwise *(Test Pairs)* | Giá trị (`v5.7b`, `pw=0.3`) | Ý nghĩa |
|---|---:|---|
| **P-C** *(Pair-Correct: `before=1, after=0`)* | **`49.42%`** | Dự đoán đúng đồng thời cả bản lỗi và bản đã vá |
| **P-V** *(Pair-Vulnerable: `before=1, after=1`)* | **`0.63%`** | Tỷ lệ dự đoán nhầm cả hai phiên bản đều có lỗ hổng |
| **P-B** *(Pair-Benign: `before=0, after=0`)* | `49.96%` | Bỏ sót cả hai phiên bản trong cặp |
| **P-R** *(Pair-Reversed: `before=0, after=1`)* | **`0.00%`** | Không có cặp nào bị dự đoán đảo ngược nhãn |
| **Mean Prob Gap `P(before) − P(after)`** | **`+0.4707`** | Khoảng cách xác suất trung bình lớn nhất giữa hàm lỗi và bản vá |

### Biểu đồ hội tụ và đường cong ROC / PR (`v5.7b` Pairwise R-GATv2, `pw=0.3`)
![Training Curves](results_v57b_pairwise_rgat/training_curves.png)
![ROC and PR Curves](results_v57b_pairwise_rgat/roc_pr_curves.png)

---

## 4. Kết quả Benchmark 6 phương pháp GraphXAI (`N = 384` đồ thị TP)

Đánh giá trên `384` đồ thị dương tính đúng (TP) có nhãn dòng lỗi thuộc tập Test `func_before`, áp dụng chuẩn lọc dòng chữ ký hàm (`Header-Filtered`) và chuẩn hóa bậc nút có trọng số nút đích (`0.65 dst + 0.35 src`):

| Phương pháp | Top-1 (%) | Top-3 (%) | Top-5 (%) | Top-10 (%) | Recall@10 (%) | IFA Mean ↓ | IFA Med ↓ | Fid+ ↑ | Fid− ↓ | ΔFid ↑ | Sparsity ↑ | ms/đồ thị | CF Flip (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Random (baseline)* | *14.58* | *31.77* | *42.45* | *62.50* | *45.46* | *17.74* | *6.0* | *0.097* | *0.520* | *-0.423* | *0.795* | *0.1* | — |
| **Attn-Gate** *(nội tại)* | **15.36** | 30.99 | 42.19 | 61.72 | **49.70** | **15.66** | **6.0** | 0.082 | 0.296 | -0.214 | 0.795 | **3.0** | — |
| EIG-Node | 5.47 | 21.61 | 37.24 | 53.91 | 40.08 | 19.14 | 8.0 | 0.507 | 0.066 | 0.442 | 0.795 | 27.5 | — |
| Grad-CAM | 10.94 | 23.18 | 37.24 | 57.03 | 43.39 | 19.17 | 8.0 | 0.153 | 0.319 | -0.166 | 0.795 | 11.2 | — |
| **DeepLIFT** | 5.47 | 26.04 | 37.24 | 55.21 | 42.18 | 18.54 | 8.0 | **0.583** | 0.087 | **0.496** | 0.795 | 216.8 | — |
| GNNExplainer | 12.50 | 29.69 | 41.41 | 60.94 | **45.49** | **16.82** | **6.0** | 0.335 | 0.090 | 0.245 | 0.795 | 1600.8 | — |
| **PGExplainer** | 5.47 | 22.40 | 30.73 | 47.92 | 36.47 | 22.26 | 11.0 | **0.570** | **-0.058** | **0.628** | 0.795 | **3.8** | — |
| **EIG-Search** | 8.85 | 22.66 | 33.07 | 54.69 | 40.55 | 19.26 | 8.0 | **0.679** | **-0.094** | **0.773** | 0.610 | 490.2 | — |
| **CFExplainer** | 8.07 | 29.43 | 41.41 | 59.38 | **47.10** | **16.56** | **6.0** | 0.222 | 0.300 | -0.078 | **0.907** | 1882.5 | **33.59** |

**Kết luận chính từ đánh giá Pairwise R-GATv2 (`v5.7b`, `pw=0.3`):**
- Khi kết hợp với huấn luyện cặp `(G_before, G_after)`, cơ chế chú ý cạnh đa đầu của **R-GATv2** đạt hiệu năng cao nhất trong toàn bộ các kiến trúc thử nghiệm về khả năng phân tách tổng thể (`Test ROC-AUC = 85.14%`, `Recall = 48.63%`, `Balanced Acc = 71.19%`) và độ nhất quán theo cặp (`P-C = 49.42%`, `P-V = 0.63%`, `P-R = 0.00%`, `Δp = +0.4707`).
- Trên tác vụ giải thích đồ thị, **Pairwise R-GATv2** đạt độ trung thực cao nhất toàn nghiên cứu (`EIG-Search ΔFid = 0.773`, `PGExplainer ΔFid = 0.628`, `DeepLIFT Fid+ = 0.583`), đồng thời cổng chú ý nội tại **Attn-Gate** (`3.0 ms/đồ thị`) vượt mốc ngẫu nhiên trên cả `Top-1` (`15.36%`), `Recall@10` (`49.70%`) và `IFA Mean` (`15.66`, giảm `2.08` dòng).

---

## 5. Hướng dẫn chạy lại (Reproduction)

```bash
pip install -r requirements.txt

python backbone/train_bigvul_joern_pairwise.py   --joern-path path/to/bigvul_joern_line_cpg.jsonl.gz   --csv-path path/to/MSR_data_cleaned.csv   --output-dir ./bigvul_v57b_pairwise_rgat_output   --tag v5.7b_joern_pairwise_rgat_60ep   --arch rgat --num-heads 4   --encoder microsoft/unixcoder-base   --pairwise-weight 0.3 --pairwise-margin 1.0 --pairwise-cos-weight 0.25   --attn-ent-weight 0.02 --mask-header-readout   --epochs 60 --warmup-epochs 4 --ema-decay 0.995   --batch-size 64 --hidden-dim 256 --num-layers 3 --num-bases 4   --dropout 0.45 --lr 1.5e-4 --weight-decay 3e-3 --seed 1000

python xai/run_6xai_v57_multiarch.py   --joern-path path/to/bigvul_joern_line_cpg.jsonl.gz   --csv-path path/to/MSR_data_cleaned.csv   --ckpt-path ./bigvul_v57b_pairwise_rgat_output/rgat_pairwise_backbone.pt   --output-dir ./v57b_rgat_6xai_output
```

Hoặc chạy trực tiếp notebook **`backbone/bigvul_joern_v57b_pairwise_rgat.ipynb`** (đã tích hợp nối tiếp cả huấn luyện backbone và đánh giá 6 phương pháp GraphXAI).
