# Official BigVul Joern Line-CPG + Pairwise Contrastive Weighted R-GCN (`v5.7`)

Quy trình huấn luyện không rò rỉ dữ liệu (**Strict Commit-Level Split**) nâng cấp từ nhánh **Weighted R-GCN (`v5.6a v3`)** bằng **Pairwise / Contrastive Training trên cặp `(func_before, func_after)`** (lấy cảm hứng từ **PrimeVul — ICSE 2025**) kết hợp **Header-Masked Sparse Attention Readout**, nhằm hạn chế hiện tượng học tương quan giả (spurious correlations) từ dòng chữ ký hàm (`Line-1 Header Bias`) và ngữ cảnh dự án, đồng thời giữ nguyên **100% Frozen UniXcoder** và khả năng tương thích **GraphXAI**.

- **Điểm khác biệt cốt lõi so với 3 nhánh `v5.6` (`joern-rgcn-backbone`, `rgat`, `ggnn-unixcoder`):**
  1. **Huấn luyện theo cặp `(G_before, G_after)`:** Với mỗi hàm lỗi trong tập Train (`7,342` cặp hợp lệ), tạo đồ thị đối chiếu bản đã vá `G_after` (căn dòng bằng `difflib` kế thừa nguyên cạnh Joern của các dòng giữ nguyên + `CFG/DDG` cho các dòng mới vá) để làm **Hard-Negative** trực tiếp.
  2. **Hàm mất mát Pairwise Contrastive (`pair_loss`):** Kết hợp `0.5 × Hard-Negative CE(G_after, 0)` + **Pairwise Margin Ranking** (`margin = 1.0`) + **Cosine Separation** (`cos ≤ 0.3`) ép R-GCN bỏ qua 90–98% phần code giống nhau và tập trung đúng vào vùng code bị sửa.
  3. **Header-Masked Sparse Attention Readout:** Che dòng chữ ký hàm (`node 0`) ngay trong lớp `pool()` (vẫn giữ trong quá trình truyền tin đồ thị) kèm phạt entropy nhẹ (`0.02`) trên `attn_gate`.
  4. **Đánh giá thêm bộ 4 chỉ số cặp chính thức của PrimeVul (`P-C`, `P-V`, `P-B`, `P-R`)** trên `1,117` cặp `(func_before, func_after)` của tập Test.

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
         • Train-only Imbalance + Pairwise Objective (NO Focal Loss):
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
│   ├── extract_bigvul_joern_cpg.py             # Script trích xuất song song + tự động kiểm toán
│   └── SETUP_AND_RUN.md                        # Hướng dẫn cài Java 21 + Joern CLI và chạy local
├── backbone/
│   ├── train_bigvul_joern_rgcn_pairwise.py     # Script huấn luyện & đánh giá Pairwise R-GCN (v5.7)
│   ├── bigvul_joern_v57_pairwise_readable.ipynb# Notebook thực thi theo từng cell
│   └── kernel-metadata.json                    # Cấu hình chạy Kaggle GPU T4 x2
├── results_v57_pairwise_rgcn/
│   ├── audit_report.json                       # Báo cáo kiểm toán chất lượng đồ thị Joern
│   ├── metrics.json                            # Chỉ số Test chuẩn (@0.5) + PrimeVul Pairwise (P-C/P-V/P-B/P-R)
│   ├── training_history.json                   # Lịch sử huấn luyện 40 epoch
│   ├── training_curves.png                     # Biểu đồ hội tụ Loss & Validation Metrics
│   ├── pairwise_metrics.png                    # Biểu đồ PrimeVul Pairwise & so sánh 4 nhánh
│   ├── all_4branches_comparison.png            # Đối chiếu 4 nhánh (Valid ROC-AUC, PR-AUC, CE Loss & 8 Test metrics)
│   └── rgcn_pairwise_backbone.pt               # Checkpoint Pairwise Weighted R-GCN (5.7 MB, sẵn sàng XAI)
└── xai/
    └── run_6xai_v57.py                         # Script benchmark 6 phương pháp GraphXAI cho v5.7
```

---

## 3. Bảng đối chứng đầy đủ các nhánh (Official BigVul Strict Commit-Split Test)

Tất cả đánh giá trên cùng **21,081 hàm Test (`1,166` lỗi, 5.53% vul, 0% rò rỉ commit)** với **100% Frozen `microsoft/unixcoder-base`**, không dùng Focal Loss:

| Chỉ số (Test Set `func_before`) | **Pairwise R-GCN (`v5.7` — nhánh này)** | Standard R-GCN (`v5.6a v3`) | R-GATv2 (`v5.6c`) | GGNN (`v5.6d`) |
|---|---:|---:|---:|---:|
| **Best Epoch** | **39** | 22 | 14 | 20 |
| **Test ROC-AUC** | **`84.37%`** *(cao nhất)* | 83.89% | 82.74% | 81.93% |
| **Test PR-AUC** *(random = 5.53%)* | 34.42% *(6.2×)* | **39.86%** *(7.2×)* | 36.35% *(6.6×)* | 35.13% *(6.4×)* |
| **Test F1 @ 0.5** | 36.73% | **42.93%** | 39.16% | 40.12% |
| **Test Precision @ 0.5** | 32.41% | **49.33%** | 41.09% | 38.59% |
| **Test Recall @ 0.5** | **`42.37%`** *(cao nhất)* | 37.99% | 37.39% | 41.77% |
| **Test Recall @ 5% FPR** | 41.94% | **48.03%** | 44.77% | 45.20% |
| **Test MCC @ 0.5** | 0.328 | **0.404** | 0.358 | 0.365 |
| **Test Balanced Acc @ 0.5** | 68.60% | 67.85% | 67.13% | **68.94%** |
| **Test CE Loss** | **`0.2155`** *(thấp nhất)* | 0.2351 | — | — |

### Kết quả đánh giá cặp chính thức theo chuẩn PrimeVul (ICSE 2025) — `N = 1,117` cặp Test `(func_before, func_after)`

| Chỉ số Pairwise *(Test Pairs)* | Giá trị (`v5.7`) | Ý nghĩa |
|---|---:|---|
| **P-C** *(Pair-Correct: `before=1, after=0`)* | **`42.17%`** | Đoán đúng đồng thời cả bản lỗi lẫn bản đã vá |
| **P-V** *(Pair-Vulnerable: `before=1, after=1`)* | **`1.34%`** | Tỷ lệ đoán nhầm cả hai hàm đều có lỗ hổng |
| **P-B** *(Pair-Benign: `before=0, after=0`)* | `56.04%` | Bỏ sót cả cặp |
| **P-R** *(Pair-Reversed: `before=0, after=1`)* | `0.45%` | Đoán ngược (rất thấp) |
| **Mean Prob Gap `P(before) − P(after)`** | **`+0.4093`** | Tách biệt mạnh xác suất giữa hàm lỗi và chính bản vá của nó |

**Nhận xét đánh đổi (Trade-off) so với `v5.6a v3`:**
- Việc bổ sung **Pairwise Contrastive Loss + Header-Masked Readout** giúp **Test ROC-AUC đạt `84.37%` (cao nhất trong các phiên bản thử nghiệm)**, **Recall tăng lên `42.37%` (`+4.38%`)**, **Test Loss giảm còn `0.2155`** và giảm tỷ lệ lỗi `P-V` còn (`1.34%`).
- Đổi lại, vì chặn mô hình sử dụng các tín hiệu ngữ cảnh dự án/tên hàm ở dòng 1, **Precision @ 0.5 và PR-AUC giảm** (`49.33% → 32.41%`, `39.86% → 34.42%`).

### Biểu đồ hội tụ & Đánh giá Pairwise (`v5.7` Pairwise Weighted R-GCN)
![Training Curves](results_v57_pairwise_rgcn/training_curves.png)
![Pairwise and Test Comparison](results_v57_pairwise_rgcn/pairwise_metrics.png)
![All 4 Branches Metrics Comparison](results_v57_pairwise_rgcn/all_4branches_comparison.png)

---

## 4. Hướng dẫn chạy lại (Reproduction)

```bash
pip install -r requirements.txt

python backbone/train_bigvul_joern_rgcn_pairwise.py \
  --joern-path path/to/bigvul_joern_line_cpg.jsonl.gz \
  --csv-path path/to/MSR_data_cleaned.csv \
  --output-dir ./bigvul_v57_pairwise_rgcn_output \
  --tag v5.7_joern_pairwise_rgcn_frozen \
  --encoder microsoft/unixcoder-base \
  --pairwise-weight 0.5 --pairwise-margin 1.0 --pairwise-cos-weight 0.25 \
  --attn-ent-weight 0.02 --mask-header-readout \
  --epochs 40 --warmup-epochs 3 --ema-decay 0.995 \
  --batch-size 64 --hidden-dim 256 --num-layers 3 --num-bases 4 \
  --dropout 0.45 --lr 1.5e-4 --weight-decay 3e-3 --seed 1000
```

Hoặc chạy trực tiếp notebook **`backbone/bigvul_joern_v57_pairwise_readable.ipynb`** và sau đó chạy đánh giá 6 phương pháp GraphXAI bằng **`xai/run_6xai_v57.py`**.
