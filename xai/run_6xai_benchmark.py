#!/usr/bin/env python3
"""
Unified 6-Method Published GraphXAI Benchmark across 3 Frozen Joern Line-CPG Backbones
(Weighted R-GCN v5.6a v3, Weighted R-GATv2 v5.6c, Weighted GGNN v5.6d) on Official BigVul Commit-Split.

6 Published GraphXAI Methods (+ Random baseline):
  1. Grad-CAM     (Pope et al., CVPR 2019)
  2. DeepLIFT     (Shrikumar et al., ICML 2017 — Rescale rule, mean benign baseline)
  3. GNNExplainer (Ying et al., NeurIPS 2019 — per-graph edge mask + size/entropy reg)
  4. PGExplainer  (Luo et al., NeurIPS 2020 — parameterized MLP + Binary Concrete annealing)
  5. EIG-Search   (ICML 2024 — exact edge-importance greedy search + automatic k*)
  6. CFExplainer  (Chu et al., ISSTA 2024 — counterfactual minimal edge deletion on BigVul)

All GNN backbones are 100% FROZEN during XAI evaluation.
"""

import argparse
import csv
import gc
import gzip
import hashlib
import json
import math
import random
import re
import time
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EDGE_RELATIONS = {"AST": 0, "CFG": 1, "CDG": 2, "DDG": 3}

STMT_TYPES = [
    "function_header", "declaration", "assignment_statement", "call_statement",
    "expression_statement", "if_statement", "else_clause", "for_statement",
    "while_statement", "do_statement", "switch_statement", "case_statement",
    "return_statement", "break_continue_goto", "other",
]
STMT_TYPE_TO_IDX = {t: i for i, t in enumerate(STMT_TYPES)}

DECL_RE = re.compile(
    r"^(const\s+|static\s+|unsigned\s+|signed\s+|struct\s+|enum\s+|virtual\s+|inline\s+|extern\s+)*"
    r"(char|int|long|short|float|double|void|size_t|ssize_t|bool|auto|uint\d+_t|int\d+_t|u8|u16|u32|u64)\b"
)


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _classify_line_type(text: str, idx_in_func: int) -> int:
    s = text.strip()
    if idx_in_func == 0 and "(" in s and not s.endswith(";"):
        return STMT_TYPE_TO_IDX["function_header"]
    if s.startswith("if ") or s.startswith("if("):
        return STMT_TYPE_TO_IDX["if_statement"]
    if s.startswith("else"):
        return STMT_TYPE_TO_IDX["else_clause"]
    if s.startswith("for ") or s.startswith("for("):
        return STMT_TYPE_TO_IDX["for_statement"]
    if s.startswith("while ") or s.startswith("while("):
        return STMT_TYPE_TO_IDX["while_statement"]
    if s.startswith("do ") or s.startswith("do{") or s == "do":
        return STMT_TYPE_TO_IDX["do_statement"]
    if s.startswith("switch ") or s.startswith("switch("):
        return STMT_TYPE_TO_IDX["switch_statement"]
    if s.startswith("case ") or s.startswith("default:"):
        return STMT_TYPE_TO_IDX["case_statement"]
    if s.startswith("return ") or s.startswith("return;") or s.startswith("return("):
        return STMT_TYPE_TO_IDX["return_statement"]
    if s.startswith("break") or s.startswith("continue") or s.startswith("goto "):
        return STMT_TYPE_TO_IDX["break_continue_goto"]
    if DECL_RE.match(s):
        return STMT_TYPE_TO_IDX["declaration"]
    if re.search(r"(?<![=!<>])=(?!=)", s):
        return STMT_TYPE_TO_IDX["assignment_statement"]
    if "(" in s and ")" in s:
        return STMT_TYPE_TO_IDX["call_statement"]
    return STMT_TYPE_TO_IDX["expression_statement"]


def _compute_line_char_spans(code: str):
    spans = [(0, 0)]
    pos = 0
    for line in code.splitlines(keepends=True):
        spans.append((pos, pos + len(line)))
        pos += len(line)
    if len(spans) == 1:
        spans.append((0, len(code)))
    return spans


def parse_flaw_lines(flaw_str: str) -> set[int]:
    if not flaw_str:
        return set()
    out = set()
    for tok in re.split(r"[,;\s]+", str(flaw_str).strip()):
        if tok.isdigit():
            out.add(int(tok))
    return out


# =============================================================================
# 1. EXACT COMMIT-SPLIT LOADER (IDENTICAL TO BACKBONE TRAINING)
# =============================================================================
def load_commit_split_subsets(jsonl_path: Path, csv_path: Path, seed: int = 1000, max_nodes: int = 200,
                              pg_train_max: int = 1500, benign_ref_max: int = 400):
    import pandas as pd
    t0 = time.time()
    print(f"Loading raw func_before from {csv_path}...", flush=True)
    df_code = pd.read_csv(csv_path, usecols=["func_before"], low_memory=False)
    raw_code_map = {}
    for idx, val in enumerate(df_code["func_before"].tolist()):
        if isinstance(val, str) and val.strip():
            raw_code_map[str(idx)] = val
    del df_code
    gc.collect()
    print(f"Loaded {len(raw_code_map):,} raw functions in {time.time()-t0:.1f}s", flush=True)

    t1 = time.time()
    records = []
    opener = gzip.open if str(jsonl_path).endswith(".gz") else open
    with opener(jsonl_path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            lines_map = obj.get("lines") or {}
            if not lines_map:
                continue
            sorted_lns = sorted(int(k) for k in lines_map.keys())[:max_nodes]
            ln_to_idx = {ln: i for i, ln in enumerate(sorted_lns)}
            stmt_texts = [lines_map[str(ln)] for ln in sorted_lns]
            stmt_types = [_classify_line_type(t, i) for i, t in enumerate(stmt_texts)]

            rec_id = str(obj.get("id", len(records)))
            raw_code = raw_code_map.get(rec_id)
            if raw_code is not None:
                code = raw_code
                line_spans = _compute_line_char_spans(raw_code)
                max_ln_idx = len(line_spans) - 1
                spans = [line_spans[max(1, min(ln, max_ln_idx))] for ln in sorted_lns]
            else:
                parts, spans = [], []
                pos = 0
                for t in stmt_texts:
                    seg = t + "\n"
                    spans.append((pos, pos + len(t)))
                    parts.append(seg)
                    pos += len(seg)
                code = "".join(parts)

            edges = []
            for e in (obj.get("edges") or []):
                s_ln, r, d_ln = int(e[0]), int(e[1]), int(e[2])
                if s_ln in ln_to_idx and d_ln in ln_to_idx and s_ln != d_ln and 0 <= r < len(EDGE_RELATIONS):
                    edges.append((ln_to_idx[s_ln], r, ln_to_idx[d_ln]))

            cid = str(obj.get("commit_id", "")).strip()
            if not cid or cid.lower() == "nan":
                cid = f"no_commit_{rec_id}"
            code_hash = obj.get("code_hash") or hashlib.sha256(
                re.sub(r"\s+", " ", code.strip()).encode("utf-8", errors="ignore")
            ).hexdigest()

            records.append({
                "id": rec_id,
                "code": code,
                "label": 1 if int(obj.get("vul", 0)) > 0 else 0,
                "commit_id": cid,
                "project": str(obj.get("project", "")),
                "cwe": str(obj.get("cwe", "")),
                "flaw_lines": str(obj.get("flaw_lines", "")),
                "code_hash": code_hash,
                "cpg": {
                    "stmt_texts": stmt_texts,
                    "stmt_types": stmt_types,
                    "line_numbers": sorted_lns,
                    "char_spans": spans,
                    "edges": edges,
                },
            })
    del raw_code_map
    gc.collect()
    print(f"Loaded {len(records):,} graphs in {time.time()-t1:.1f}s", flush=True)

    # Exact Commit-Level Stratified Split (seed=1000)
    by_commit = defaultdict(list)
    for r in records:
        by_commit[r["commit_id"]].append(r)

    vul_commits = [c for c, lst in by_commit.items() if any(x["label"] == 1 for x in lst)]
    ben_commits = [c for c, lst in by_commit.items() if not any(x["label"] == 1 for x in lst)]
    rng = random.Random(seed)
    rng.shuffle(vul_commits)
    rng.shuffle(ben_commits)

    def split_list(lst):
        n = len(lst)
        n_tr = int(0.8 * n)
        n_va = int(0.1 * n)
        return lst[:n_tr], lst[n_tr : n_tr + n_va], lst[n_tr + n_va :]

    v_tr, v_va, v_te = split_list(vul_commits)
    b_tr, b_va, b_te = split_list(ben_commits)

    raw_train = [r for c in (v_tr + b_tr) for r in by_commit[c]]
    raw_val = [r for c in (v_va + b_va) for r in by_commit[c]]
    raw_test = [r for c in (v_te + b_te) for r in by_commit[c]]

    test_h, val_h, train_h = set(), set(), set()
    clean_test, clean_val, clean_train = [], [], []
    for r in raw_test:
        if r["code_hash"] not in test_h:
            test_h.add(r["code_hash"])
            clean_test.append(r)
    for r in raw_val:
        if r["code_hash"] not in test_h and r["code_hash"] not in val_h:
            val_h.add(r["code_hash"])
            clean_val.append(r)
    for r in raw_train:
        h = r["code_hash"]
        if h in test_h or h in val_h:
            continue
        if h not in train_h:
            train_h.add(h)
            clean_train.append(r)

    # Select only subsets needed for XAI (saves ~17 min of UniXcoder encoding!)
    test_vul_flaw = []
    for r in clean_test:
        if r["label"] == 1:
            flaws = parse_flaw_lines(r["flaw_lines"])
            lns_set = set(r["cpg"]["line_numbers"])
            if flaws & lns_set and len(r["cpg"]["edges"]) >= 1:
                r["flaw_set"] = flaws & lns_set
                test_vul_flaw.append(r)

    train_vul = [r for r in clean_train if r["label"] == 1 and len(r["cpg"]["edges"]) >= 1]
    train_ben = [r for r in clean_train if r["label"] == 0 and len(r["cpg"]["edges"]) >= 1]
    rng2 = random.Random(seed + 7)
    rng2.shuffle(train_vul)
    rng2.shuffle(train_ben)
    train_vul_sub = train_vul[:pg_train_max]
    train_ben_sub = train_ben[:benign_ref_max]

    print(
        f"Selected XAI subsets: test_vul_with_retained_flaw={len(test_vul_flaw)} | "
        f"train_vul_for_PG={len(train_vul_sub)} | train_ben_for_DeepLIFT_ref={len(train_ben_sub)}",
        flush=True,
    )
    del records, clean_train, clean_val, clean_test
    gc.collect()
    return test_vul_flaw, train_vul_sub, train_ben_sub


# =============================================================================
# 2. FROZEN 2-CHUNK UNIXCODER ENCODING (IDENTICAL TO TRAINING)
# =============================================================================
@torch.no_grad()
def encode_contextual_nodes(all_items, model_name: str, device: torch.device, batch_size: int = 64, max_len: int = 512):
    from transformers import AutoModel, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    encoder = AutoModel.from_pretrained(model_name).to(device)
    encoder.eval()
    emb_dim = encoder.config.hidden_size

    offsets = []
    total_nodes = 0
    for item in all_items:
        offsets.append(total_nodes)
        total_nodes += len(item["cpg"]["stmt_texts"])

    node_embs = np.zeros((total_nodes, emb_dim), dtype=np.float16)
    node_covered = np.zeros(total_nodes, dtype=bool)
    use_amp = device.type == "cuda"
    n_gpus = torch.cuda.device_count() if device.type == "cuda" else 0
    eff_bs = batch_size * max(1, n_gpus)
    if n_gpus > 1:
        encoder = nn.DataParallel(encoder)

    t0 = time.time()
    order = sorted(range(len(all_items)), key=lambda idx: len(all_items[idx]["code"]))
    overflow_jobs = []

    def run_pass(job_list, pass_name):
        for b_start in range(0, len(job_list), eff_bs):
            b_jobs = job_list[b_start : b_start + eff_bs]
            b_codes = [all_items[fidx]["code"][s_off:] for fidx, s_off in b_jobs]
            enc = tokenizer(
                b_codes, padding=True, truncation=True, max_length=max_len,
                return_offsets_mapping=True, return_tensors="pt",
            )
            offset_maps = enc.pop("offset_mapping").numpy()
            attn_mask_np = enc["attention_mask"].numpy()
            enc = {k: v.to(device, non_blocking=True) for k, v in enc.items()}
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = encoder(**enc).last_hidden_state
            hidden_np = out.detach().cpu().numpy().astype(np.float32)

            for bi, (func_idx, s_off) in enumerate(b_jobs):
                spans = all_items[func_idx]["cpg"]["char_spans"]
                base = offsets[func_idx]
                valid_len = int(attn_mask_np[bi].sum())
                h_seq = hidden_np[bi, :valid_len]
                tok_offs = offset_maps[bi, :valid_len]
                func_mean = h_seq.mean(axis=0) if valid_len > 0 else np.zeros(emb_dim, dtype=np.float32)

                non_special = tok_offs[:, 1] > tok_offs[:, 0]
                tok_starts = tok_offs[:, 0] + s_off
                tok_ends = tok_offs[:, 1] + s_off
                max_cov_char = int(tok_ends[non_special].max()) if non_special.any() else s_off

                any_uncovered = False
                for j, (s0, s1) in enumerate(spans):
                    g_idx = base + j
                    if s_off > 0 and node_covered[g_idx]:
                        continue
                    if s1 <= s0:
                        if s_off == 0:
                            node_embs[g_idx] = func_mean.astype(np.float16)
                        continue
                    mask = non_special & (tok_ends > s0) & (tok_starts < s1)
                    if mask.any():
                        node_embs[g_idx] = h_seq[mask].mean(axis=0).astype(np.float16)
                        node_covered[g_idx] = True
                    else:
                        if s_off == 0:
                            node_embs[g_idx] = func_mean.astype(np.float16)
                            if s0 >= max_cov_char:
                                any_uncovered = True
                if s_off == 0 and any_uncovered and max_cov_char < len(all_items[func_idx]["code"]):
                    next_off = max(0, max_cov_char - 256)
                    if next_off > 0:
                        overflow_jobs.append((func_idx, next_off))

    run_pass([(idx, 0) for idx in order], "Chunk-1")
    if overflow_jobs:
        overflow_jobs.sort(key=lambda pair: len(all_items[pair[0]]["code"]) - pair[1])
        run_pass(overflow_jobs, "Chunk-2")
    print(
        f"Encoded {len(all_items):,} functions ({total_nodes:,} nodes) in {time.time()-t0:.1f}s | "
        f"coverage={100.0 * node_covered.sum() / max(1, total_nodes):.1f}%",
        flush=True,
    )
    del encoder, tokenizer, node_covered
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return torch.from_numpy(node_embs), offsets


def build_graph_tensors(items, offsets_slice, node_emb_table):
    num_rels = len(EDGE_RELATIONS)
    num_stmt_types = len(STMT_TYPES)
    graphs = []
    for item, off in zip(items, offsets_slice):
        cpg = item["cpg"]
        n = len(cpg["stmt_texts"])
        sem = node_emb_table[off : off + n].float()
        typ = F.one_hot(torch.tensor(cpg["stmt_types"], dtype=torch.long), num_classes=num_stmt_types).float()
        lines = cpg["line_numbers"]
        max_ln = max(1, max(lines))
        rel_pos = torch.tensor([ln / max_ln for ln in lines], dtype=torch.float32).unsqueeze(-1)
        in_deg = torch.zeros((n, num_rels), dtype=torch.float32)
        out_deg = torch.zeros((n, num_rels), dtype=torch.float32)
        edges = cpg["edges"]
        src = torch.tensor([e[0] for e in edges], dtype=torch.long)
        etype = torch.tensor([e[1] for e in edges], dtype=torch.long)
        dst = torch.tensor([e[2] for e in edges], dtype=torch.long)
        for s_i, r_i, d_i in edges:
            out_deg[s_i, r_i] += 1.0
            in_deg[d_i, r_i] += 1.0
        sf = torch.cat([rel_pos, torch.log1p(in_deg), torch.log1p(out_deg)], dim=-1)
        x = torch.cat([sem, typ, sf], dim=-1)
        graphs.append({
            "id": item["id"],
            "project": item["project"],
            "cwe": item["cwe"],
            "line_numbers": lines,
            "stmt_texts": cpg["stmt_texts"],
            "flaw_set": item.get("flaw_set", set()),
            "x": x, "src": src, "dst": dst, "etype": etype,
            "num_nodes": n, "num_edges": len(edges),
        })
    return graphs


# =============================================================================
# 3. FROZEN GNN BACKBONES (EXACT MATCH WITH CHECKPOINTS)
# =============================================================================
class WeightedRGCNLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, num_relations: int = 4, num_bases: int = 4):
        super().__init__()
        self.num_relations = num_relations
        self.out_dim = out_dim
        self.bases = nn.Parameter(torch.empty(num_bases, in_dim, out_dim))
        self.comp = nn.Parameter(torch.empty(num_relations, num_bases))
        self.self_loop = nn.Linear(in_dim, out_dim, bias=True)

    def forward(self, x, src, dst, etype, edge_weight=None):
        num_nodes = x.size(0)
        out = self.self_loop(x)
        if src.numel() == 0:
            return out
        rel_weights = torch.einsum("rb,bio->rio", self.comp, self.bases)
        agg = torch.zeros(num_nodes, self.out_dim, device=x.device, dtype=x.dtype)
        deg = torch.zeros(num_nodes, device=x.device, dtype=x.dtype)
        for r in range(self.num_relations):
            mask = etype == r
            if not mask.any():
                continue
            s_r, d_r = src[mask], dst[mask]
            msg = x[s_r] @ rel_weights[r]
            if edge_weight is not None:
                w_r = edge_weight[mask]
                msg = msg * w_r.unsqueeze(-1)
                deg.index_add_(0, d_r, w_r)
            else:
                deg.index_add_(0, d_r, torch.ones_like(d_r, dtype=x.dtype))
            agg.index_add_(0, d_r, msg)
        return out + agg / deg.clamp(min=1.0).unsqueeze(-1)


class WeightedRGATv2Layer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, num_relations: int = 4, num_heads: int = 4, attn_dropout: float = 0.2):
        super().__init__()
        self.num_relations = num_relations
        self.num_heads = num_heads
        self.head_dim = out_dim // num_heads
        self.out_dim = out_dim
        self.attn_dropout = attn_dropout
        self.w_src = nn.Linear(in_dim, out_dim, bias=False)
        self.w_dst = nn.Linear(in_dim, out_dim, bias=False)
        self.rel_emb = nn.Embedding(num_relations, out_dim)
        self.attn_vec = nn.Parameter(torch.empty(num_relations, num_heads, self.head_dim))
        self.out_proj = nn.Linear(out_dim, out_dim, bias=True)
        self.self_loop = nn.Linear(in_dim, out_dim, bias=True)

    def forward(self, x, src, dst, etype, edge_weight=None):
        num_nodes = x.size(0)
        out_self = self.self_loop(x)
        if src.numel() == 0:
            return out_self
        h_s = self.w_src(x).view(num_nodes, self.num_heads, self.head_dim)
        h_d = self.w_dst(x).view(num_nodes, self.num_heads, self.head_dim)
        r_e = self.rel_emb(etype).view(-1, self.num_heads, self.head_dim)
        e_feat = F.leaky_relu(h_s[src] + h_d[dst] + r_e, negative_slope=0.2)
        logits = (e_feat * self.attn_vec[etype]).sum(dim=-1)
        max_l = torch.full((num_nodes, self.num_heads), -1e9, device=x.device, dtype=x.dtype)
        max_l.scatter_reduce_(0, dst.unsqueeze(-1).expand_as(logits), logits, reduce="amax", include_self=True)
        exp_l = torch.exp((logits - max_l[dst]).clamp(min=-20.0, max=20.0))
        if edge_weight is not None:
            exp_l = exp_l * edge_weight.unsqueeze(-1)
        denom = torch.zeros(num_nodes, self.num_heads, device=x.device, dtype=x.dtype)
        denom.index_add_(0, dst, exp_l)
        alpha = exp_l / denom[dst].clamp(min=1e-8)
        msg = (h_s[src] + r_e) * alpha.unsqueeze(-1)
        agg = torch.zeros(num_nodes, self.num_heads, self.head_dim, device=x.device, dtype=x.dtype)
        agg.index_add_(0, dst, msg)
        return out_self + self.out_proj(agg.reshape(num_nodes, self.out_dim))


class WeightedGGNNPropagator(nn.Module):
    def __init__(self, hidden_dim: int, num_relations: int = 4, num_steps: int = 3, dropout: float = 0.45):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_relations = num_relations
        self.num_steps = num_steps
        self.dropout = dropout
        self.rel_linears = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim, bias=True) for _ in range(num_relations)])
        self.gru = nn.GRUCell(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, h, src, dst, etype, edge_weight=None):
        num_nodes = h.size(0)
        for _ in range(self.num_steps):
            agg = torch.zeros(num_nodes, self.hidden_dim, device=h.device, dtype=h.dtype)
            deg = torch.zeros(num_nodes, device=h.device, dtype=h.dtype)
            if src.numel() > 0:
                for r in range(self.num_relations):
                    mask = etype == r
                    if not mask.any():
                        continue
                    s_r, d_r = src[mask], dst[mask]
                    msg = self.rel_linears[r](h[s_r])
                    if edge_weight is not None:
                        w_r = edge_weight[mask]
                        msg = msg * w_r.unsqueeze(-1)
                        deg.index_add_(0, d_r, w_r)
                    else:
                        deg.index_add_(0, d_r, torch.ones_like(d_r, dtype=h.dtype))
                    agg.index_add_(0, d_r, msg)
                agg = agg / deg.clamp(min=1.0).unsqueeze(-1)
            h = self.norm(self.gru(agg, h))
        return h


class WeightedRGCNBackbone(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 256, num_relations: int = 4, num_bases: int = 4,
                 num_layers: int = 3, dropout: float = 0.45, arch: str = "rgcn", num_heads: int = 4):
        super().__init__()
        self.arch = arch
        self.input_proj = nn.Sequential(
            nn.LayerNorm(in_dim), nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout),
        )
        if arch == "ggnn":
            self.ggnn = WeightedGGNNPropagator(hidden_dim, num_relations=num_relations, num_steps=num_layers, dropout=dropout)
            self.convs = nn.ModuleList()
            self.norms = nn.ModuleList()
        elif arch == "rgat":
            self.ggnn = None
            self.convs = nn.ModuleList([
                WeightedRGATv2Layer(hidden_dim, hidden_dim, num_relations=num_relations, num_heads=num_heads, attn_dropout=0.2)
                for _ in range(num_layers)
            ])
            self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        else:
            self.ggnn = None
            self.convs = nn.ModuleList([
                WeightedRGCNLayer(hidden_dim, hidden_dim, num_relations, num_bases)
                for _ in range(num_layers)
            ])
            self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        self.attn_gate = nn.Sequential(nn.Linear(hidden_dim, hidden_dim // 2), nn.Tanh(), nn.Linear(hidden_dim // 2, 1))
        self.dropout = dropout
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, 2),
        )

    def encode_nodes(self, x, src, dst, etype, edge_weight=None):
        h = self.input_proj(x)
        if self.arch == "ggnn":
            return self.ggnn(h, src, dst, etype, edge_weight=edge_weight)
        for conv, norm in zip(self.convs, self.norms):
            h = norm(h + F.gelu(conv(h, src, dst, etype, edge_weight=edge_weight)))
        return h

    def pool(self, h, batch_idx, num_graphs):
        mean_pool = torch.zeros(num_graphs, h.size(1), device=h.device, dtype=h.dtype)
        counts = torch.zeros(num_graphs, device=h.device, dtype=h.dtype)
        mean_pool.index_add_(0, batch_idx, h)
        counts.index_add_(0, batch_idx, torch.ones(h.size(0), device=h.device, dtype=h.dtype))
        mean_pool = mean_pool / counts.clamp(min=1.0).unsqueeze(-1)

        max_pool = torch.full((num_graphs, h.size(1)), -1e9, device=h.device, dtype=h.dtype)
        max_pool.scatter_reduce_(0, batch_idx.unsqueeze(-1).expand_as(h), h, reduce="amax", include_self=True)

        gate_logits = self.attn_gate(h).squeeze(-1)
        max_g = torch.full((num_graphs,), -1e9, device=h.device, dtype=h.dtype)
        max_g.scatter_reduce_(0, batch_idx, gate_logits, reduce="amax", include_self=True)
        exp_g = torch.exp((gate_logits - max_g[batch_idx]).clamp(min=-20.0, max=20.0))
        sum_g = torch.zeros(num_graphs, device=h.device, dtype=h.dtype)
        sum_g.index_add_(0, batch_idx, exp_g)
        alpha = exp_g / sum_g[batch_idx].clamp(min=1e-8)
        attn_pool = torch.zeros(num_graphs, h.size(1), device=h.device, dtype=h.dtype)
        attn_pool.index_add_(0, batch_idx, h * alpha.unsqueeze(-1))
        return torch.cat([mean_pool, max_pool, attn_pool], dim=-1)

    def forward(self, x, src, dst, etype, batch_idx, num_graphs, edge_weight=None):
        h = self.encode_nodes(x, src, dst, etype, edge_weight=edge_weight)
        g_emb = self.pool(h, batch_idx, num_graphs)
        logits = self.classifier(g_emb)
        return logits, g_emb, h


def load_frozen_backbone(ckpt_path: Path, device: torch.device):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    arch = cfg.get("arch", "rgcn")
    model = WeightedRGCNBackbone(
        in_dim=cfg["in_dim"], hidden_dim=cfg["hidden_dim"],
        num_relations=cfg["num_relations"], num_bases=cfg.get("num_bases", 4),
        num_layers=cfg["num_layers"], dropout=cfg.get("dropout", 0.45),
        arch=arch, num_heads=cfg.get("num_heads", 4),
    ).to(device)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, cfg


# =============================================================================
# 4. HELPER: SINGLE-GRAPH PROB & EDGE->NODE AGGREGATION & METRICS
# =============================================================================
@torch.no_grad()
def predict_single_prob(model, x, src, dst, etype, edge_weight=None) -> float:
    bidx = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
    logits, _, _ = model(x, src, dst, etype, bidx, 1, edge_weight=edge_weight)
    return float(F.softmax(logits, dim=-1)[0, 1].item())


def edge_scores_to_node_scores(edge_scores: np.ndarray, src_np: np.ndarray, dst_np: np.ndarray, num_nodes: int) -> np.ndarray:
    """Standard GraphXAI line projection: max incident edge score + tiny mean tie-breaker."""
    max_s = np.full(num_nodes, -1e9, dtype=np.float64)
    sum_s = np.zeros(num_nodes, dtype=np.float64)
    cnt = np.zeros(num_nodes, dtype=np.float64)
    for e_idx, sc in enumerate(edge_scores):
        u, v = int(src_np[e_idx]), int(dst_np[e_idx])
        if sc > max_s[u]:
            max_s[u] = sc
        if sc > max_s[v]:
            max_s[v] = sc
        sum_s[u] += sc
        sum_s[v] += sc
        cnt[u] += 1.0
        cnt[v] += 1.0
    mean_s = np.divide(sum_s, np.maximum(cnt, 1.0))
    max_s = np.where(cnt > 0, max_s, -1e6)
    return max_s + 0.01 * mean_s


def compute_localization_metrics(node_scores: np.ndarray, line_numbers: list[int], flaw_set: set[int]):
    order = np.argsort(-node_scores)
    ranked_lines = [line_numbers[i] for i in order]
    first_hit = None
    for rank, ln in enumerate(ranked_lines):
        if ln in flaw_set:
            first_hit = rank
            break
    ifa = first_hit if first_hit is not None else len(ranked_lines)
    mrr = (1.0 / (first_hit + 1)) if first_hit is not None else 0.0
    res = {"ifa": float(ifa), "mrr": float(mrr)}
    for k in (1, 3, 5, 10):
        top_k = set(ranked_lines[:k])
        hits = len(top_k & flaw_set)
        res[f"top{k}_acc"] = 1.0 if hits > 0 else 0.0
        res[f"recall@{k}"] = hits / max(1, len(flaw_set))
    res["top3_lines"] = ranked_lines[:3]
    return res


@torch.no_grad()
def compute_faithfulness(model, x, src, dst, etype, orig_prob: float, selected_edge_idx: np.ndarray):
    E = src.numel()
    if E == 0:
        return {"fid_plus": 0.0, "fid_minus": 0.0, "delta_fid": 0.0, "sparsity": 1.0}
    sel_mask = torch.zeros(E, dtype=torch.bool, device=x.device)
    if len(selected_edge_idx) > 0:
        sel_mask[torch.as_tensor(selected_edge_idx, dtype=torch.long, device=x.device)] = True
    keep_mask = ~sel_mask

    # G \ G_S (remove important edges -> probability should DROP -> Fid+ HIGH)
    p_minus = predict_single_prob(model, x, src[keep_mask], dst[keep_mask], etype[keep_mask])
    # G_S (keep ONLY important edges -> probability should STAY HIGH -> Fid- LOW)
    p_only = predict_single_prob(model, x, src[sel_mask], dst[sel_mask], etype[sel_mask])

    fid_plus = orig_prob - p_minus
    fid_minus = orig_prob - p_only
    sparsity = 1.0 - (len(selected_edge_idx) / float(E))
    return {
        "fid_plus": float(fid_plus),
        "fid_minus": float(fid_minus),
        "delta_fid": float(fid_plus - fid_minus),
        "sparsity": float(sparsity),
    }


# =============================================================================
# 5. THE 6 PUBLISHED GRAPHXAI METHODS (+ RANDOM BASELINE)
# =============================================================================

# --- Method 0: Random Baseline ---
def explain_random(g, rng: np.random.RandomState):
    ns = rng.rand(g["num_nodes"])
    es = rng.rand(g["num_edges"])
    k = max(1, int(math.ceil(0.2 * g["num_edges"])))
    sel = np.argsort(-es)[:k]
    return ns, es, sel, {}


# --- Method 1: Grad-CAM (Pope et al., CVPR 2019) ---
def explain_gradcam(model, x, src, dst, etype):
    bidx = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
    x_in = x.detach().clone().requires_grad_(True)
    h = model.encode_nodes(x_in, src, dst, etype)
    h.retain_grad()
    g_emb = model.pool(h, bidx, 1)
    logits = model.classifier(g_emb)
    model.zero_grad()
    logits[0, 1].backward()
    grads = h.grad.detach()           # [N, K]
    acts = h.detach()                 # [N, K]
    alpha = grads.mean(dim=0)         # [K]
    node_scores = F.relu((acts * alpha.unsqueeze(0)).sum(dim=-1)).cpu().numpy()
    src_np, dst_np = src.cpu().numpy(), dst.cpu().numpy()
    edge_scores = 0.5 * (node_scores[src_np] + node_scores[dst_np])
    k = max(1, int(math.ceil(0.2 * len(edge_scores))))
    sel = np.argsort(-edge_scores)[:k]
    return node_scores, edge_scores, sel, {}


# --- Method 2: DeepLIFT (Shrikumar et al., ICML 2017 — Rescale / Mean Reference) ---
def explain_deeplift(model, x, src, dst, etype, x_ref_vec: torch.Tensor, steps: int = 20):
    bidx = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
    x0 = x_ref_vec.unsqueeze(0).expand_as(x).detach()
    delta_x = (x - x0).detach()
    total_grad = torch.zeros_like(x)
    # Midpoint Riemann path integral from x0 -> x (exact completeness sum(C_i) = f(x) - f(x0))
    for s in range(steps):
        alpha = (s + 0.5) / steps
        x_step = (x0 + alpha * delta_x).detach().requires_grad_(True)
        logits, _, _ = model(x_step, src, dst, etype, bidx, 1)
        model.zero_grad()
        logits[0, 1].backward()
        total_grad += x_step.grad.detach()
    avg_grad = total_grad / float(steps)
    contrib = (delta_x * avg_grad).sum(dim=-1).cpu().numpy()  # signed node contribution C_i
    pos_c = np.maximum(contrib, 0.0)
    src_np, dst_np = src.cpu().numpy(), dst.cpu().numpy()
    edge_scores = 0.5 * (pos_c[src_np] + pos_c[dst_np])
    k = max(1, int(math.ceil(0.2 * len(edge_scores))))
    sel = np.argsort(-edge_scores)[:k]
    return contrib, edge_scores, sel, {}


# --- Method 3: GNNExplainer (Ying et al., NeurIPS 2019) ---
def explain_gnnexplainer(model, x, src, dst, etype, steps: int = 200, lr: float = 0.05,
                         size_reg: float = 0.005, ent_reg: float = 0.1):
    E = src.numel()
    bidx = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
    mask_logits = nn.Parameter(torch.randn(E, device=x.device) * 0.1)
    opt = torch.optim.Adam([mask_logits], lr=lr)
    target = torch.tensor([1], dtype=torch.long, device=x.device)

    for _ in range(steps):
        opt.zero_grad()
        m = torch.sigmoid(mask_logits)
        logits, _, _ = model(x, src, dst, etype, bidx, 1, edge_weight=m)
        pred_loss = F.cross_entropy(logits, target)
        size_loss = size_reg * m.sum()
        m_c = m.clamp(1e-6, 1.0 - 1e-6)
        ent_loss = ent_reg * (-m_c * torch.log(m_c) - (1.0 - m_c) * torch.log(1.0 - m_c)).mean()
        loss = pred_loss + size_loss + ent_loss
        loss.backward()
        opt.step()

    edge_scores = torch.sigmoid(mask_logits).detach().cpu().numpy()
    src_np, dst_np = src.cpu().numpy(), dst.cpu().numpy()
    node_scores = edge_scores_to_node_scores(edge_scores, src_np, dst_np, x.size(0))
    k = max(1, int(math.ceil(0.2 * E)))
    sel = np.argsort(-edge_scores)[:k]
    return node_scores, edge_scores, sel, {}


# --- Method 4: PGExplainer (Luo et al., NeurIPS 2020) ---
class PGExplainerMLP(nn.Module):
    def __init__(self, hidden_dim: int, num_relations: int = 4):
        super().__init__()
        self.num_relations = num_relations
        self.net = nn.Sequential(
            nn.Linear(hidden_dim * 2 + num_relations, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, z, src, dst, etype):
        r_oh = F.one_hot(etype, num_classes=self.num_relations).float()
        feat = torch.cat([z[src], z[dst], r_oh], dim=-1)
        return self.net(feat).squeeze(-1)


def train_pgexplainer(model, train_tp_graphs, device: torch.device, hidden_dim: int = 256,
                      epochs: int = 15, lr: float = 3e-3, t0: float = 5.0, t1: float = 0.2,
                      size_reg: float = 0.005, ent_reg: float = 0.1):
    explainer = PGExplainerMLP(hidden_dim, num_relations=4).to(device)
    opt = torch.optim.Adam(explainer.parameters(), lr=lr)
    target = torch.tensor([1], dtype=torch.long, device=device)

    # Precompute frozen node embeddings z for all train TP graphs once!
    cached = []
    with torch.no_grad():
        for g in train_tp_graphs:
            x = g["x"].to(device)
            src, dst, etype = g["src"].to(device), g["dst"].to(device), g["etype"].to(device)
            z = model.encode_nodes(x, src, dst, etype).detach()
            cached.append((x, src, dst, etype, z))

    t_start = time.time()
    for ep in range(epochs):
        tau = t0 * ((t1 / t0) ** (ep / max(1, epochs - 1)))
        random.shuffle(cached)
        ep_loss = 0.0
        for x, src, dst, etype, z in cached:
            opt.zero_grad()
            w = explainer(z, src, dst, etype)
            eps = torch.rand_like(w).clamp(1e-6, 1.0 - 1e-6)
            m = torch.sigmoid((torch.log(eps) - torch.log(1.0 - eps) + w) / tau)
            bidx = torch.zeros(x.size(0), dtype=torch.long, device=device)
            logits, _, _ = model(x, src, dst, etype, bidx, 1, edge_weight=m)
            pred_loss = F.cross_entropy(logits, target)
            size_loss = size_reg * m.sum()
            m_c = m.clamp(1e-6, 1.0 - 1e-6)
            ent_loss = ent_reg * (-m_c * torch.log(m_c) - (1.0 - m_c) * torch.log(1.0 - m_c)).mean()
            loss = pred_loss + size_loss + ent_loss
            loss.backward()
            opt.step()
            ep_loss += float(loss.item())
    explainer.eval()
    print(f"  [PGExplainer] Trained on {len(cached)} TP graphs for {epochs} ep in {time.time()-t_start:.1f}s (last_loss={ep_loss/max(1,len(cached)):.4f})", flush=True)
    return explainer


@torch.no_grad()
def explain_pgexplainer(model, explainer, x, src, dst, etype):
    z = model.encode_nodes(x, src, dst, etype)
    edge_scores = torch.sigmoid(explainer(z, src, dst, etype)).cpu().numpy()
    src_np, dst_np = src.cpu().numpy(), dst.cpu().numpy()
    node_scores = edge_scores_to_node_scores(edge_scores, src_np, dst_np, x.size(0))
    k = max(1, int(math.ceil(0.2 * len(edge_scores))))
    sel = np.argsort(-edge_scores)[:k]
    return node_scores, edge_scores, sel, {}


# --- Method 5: EIG-Search (ICML 2024 — Exact Edge-Importance Greedy Search + Auto k*) ---
@torch.no_grad()
def explain_eig_search(model, x, src, dst, etype, orig_prob: float, batch_chunk: int = 64):
    N = x.size(0)
    E = src.numel()
    # Step 1: Batched leave-one-edge-out sensitivity s_e = P(1|G) - P(1|G\{e})
    s_e = np.zeros(E, dtype=np.float64)
    for start in range(0, E, batch_chunk):
        end = min(E, start + batch_chunk)
        B = end - start
        x_b = x.repeat(B, 1)
        bidx_b = torch.arange(B, device=x.device).repeat_interleave(N)
        srcs, dsts, etypes = [], [], []
        for bi, drop_e in enumerate(range(start, end)):
            keep = torch.ones(E, dtype=torch.bool, device=x.device)
            keep[drop_e] = False
            off = bi * N
            srcs.append(src[keep] + off)
            dsts.append(dst[keep] + off)
            etypes.append(etype[keep])
        logits_b, _, _ = model(x_b, torch.cat(srcs), torch.cat(dsts), torch.cat(etypes), bidx_b, B)
        probs_b = F.softmax(logits_b, dim=-1)[:, 1].cpu().numpy()
        s_e[start:end] = orig_prob - probs_b

    # Step 2: Sort edges descending & greedily choose optimal k* maximizing (Fid+ - Fid-)
    order = np.argsort(-s_e)
    cand_ks = sorted(set(list(range(1, min(E, 21))) + [max(1, int(round(E * frac))) for frac in (0.15, 0.20, 0.25, 0.30, 0.40, 0.50)]))
    cand_ks = [k for k in cand_ks if 1 <= k <= E]
    best_k, best_dfid = cand_ks[0], -1e9
    for k in cand_ks:
        sel = order[:k]
        fm = compute_faithfulness(model, x, src, dst, etype, orig_prob, sel)
        if fm["delta_fid"] > best_dfid:
            best_dfid = fm["delta_fid"]
            best_k = k

    src_np, dst_np = src.cpu().numpy(), dst.cpu().numpy()
    node_scores = edge_scores_to_node_scores(s_e, src_np, dst_np, N)
    return node_scores, s_e, order[:best_k], {"auto_k_star": int(best_k)}


# --- Method 6: CFExplainer (Chu et al., ISSTA 2024 — Counterfactual on BigVul) ---
def explain_cfexplainer(model, x, src, dst, etype, steps: int = 250, lr: float = 0.08, alpha: float = 0.5):
    E = src.numel()
    bidx = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
    # Start near intact graph: sigmoid(+4.0) ~= 0.982
    mask_logits = nn.Parameter(torch.full((E,), 4.0, device=x.device))
    opt = torch.optim.Adam([mask_logits], lr=lr)
    ones = torch.ones(E, device=x.device)

    best_cf_mask = None
    best_cf_removed = E + 1
    flipped = False

    for _ in range(steps):
        opt.zero_grad()
        m = torch.sigmoid(mask_logits)
        logits, _, _ = model(x, src, dst, etype, bidx, 1, edge_weight=m)
        p_vul = F.softmax(logits, dim=-1)[0, 1]
        # Counterfactual loss: push p_vul -> 0 while keeping m close to 1 (minimal edge deletions)
        dist_loss = F.binary_cross_entropy(m.clamp(1e-6, 1.0 - 1e-6), ones)
        loss = alpha * p_vul + (1.0 - alpha) * dist_loss
        loss.backward()
        opt.step()

        with torch.no_grad():
            if float(p_vul.item()) < 0.5:
                flipped = True
                n_rem = int((m < 0.5).sum().item())
                if n_rem < best_cf_removed and n_rem > 0:
                    best_cf_removed = n_rem
                    best_cf_mask = m.detach().clone()

    final_m = best_cf_mask if best_cf_mask is not None else torch.sigmoid(mask_logits).detach()
    # Importance = 1 - m (edges deleted to flip prediction from vul -> benign)
    edge_scores = (1.0 - final_m).cpu().numpy()
    src_np, dst_np = src.cpu().numpy(), dst.cpu().numpy()
    node_scores = edge_scores_to_node_scores(edge_scores, src_np, dst_np, x.size(0))

    if flipped and best_cf_mask is not None:
        sel = np.where(edge_scores > 0.5)[0]
        if len(sel) == 0:
            sel = np.argsort(-edge_scores)[:max(1, min(8, E))]
    else:
        sel = np.argsort(-edge_scores)[:max(1, min(8, E))]
    return node_scores, edge_scores, sel, {"flipped": bool(flipped), "cf_edges_removed": int(len(sel))}


# =============================================================================
# 6. PLOTTING & SUMMARY REPORTING
# =============================================================================
def save_comparison_plots(summary: dict, out_dir: Path):
    models = list(summary.keys())
    methods = ["Random", "Grad-CAM", "DeepLIFT", "GNNExplainer", "PGExplainer", "EIG-Search", "CFExplainer"]
    colors = ["#94A3B8", "#2563EB", "#0D9488", "#EA580C", "#9333EA", "#16A34A", "#DC2626"]

    # Plot 1: Localization (Top-5 Acc & Mean IFA)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8), dpi=160)
    x = np.arange(len(models))
    w = 0.115
    for mi, m in enumerate(methods):
        offs = x + (mi - (len(methods) - 1) / 2.0) * w
        vals_top5 = [summary[mod][m]["top5_acc"] * 100.0 for mod in models]
        vals_ifa = [summary[mod][m]["ifa_mean"] for mod in models]
        axes[0].bar(offs, vals_top5, width=w, label=m, color=colors[mi])
        axes[1].bar(offs, vals_ifa, width=w, label=m, color=colors[mi])

    axes[0].set_title("Line Localization: Top-5 Accuracy (%) — Higher is Better", fontsize=12, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models, fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Top-5 Accuracy (%)")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8.5, ncol=2)

    axes[1].set_title("Line Localization: Mean IFA — Lower is Better", fontsize=12, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(models, fontsize=11, fontweight="bold")
    axes[1].set_ylabel("Initial False Alarm (lines)")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(fontsize=8.5, ncol=2)

    plt.tight_layout()
    plt.savefig(out_dir / "xai_comparison_localization.png", dpi=160)
    plt.close()

    # Plot 2: Faithfulness (Fid+ & Delta-Fid)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8), dpi=160)
    for mi, m in enumerate(methods):
        offs = x + (mi - (len(methods) - 1) / 2.0) * w
        vals_fp = [summary[mod][m]["fid_plus"] for mod in models]
        vals_df = [summary[mod][m]["delta_fid"] for mod in models]
        axes[0].bar(offs, vals_fp, width=w, label=m, color=colors[mi])
        axes[1].bar(offs, vals_df, width=w, label=m, color=colors[mi])

    axes[0].set_title("Faithfulness: Fidelity+ — Higher is Better", fontsize=12, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models, fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Fid+ = P(G) - P(G \\ Gs)")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8.5, ncol=2)

    axes[1].set_title("Faithfulness: Delta-Fid (Fid+ − Fid-) — Higher is Better", fontsize=12, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(models, fontsize=11, fontweight="bold")
    axes[1].set_ylabel("Delta-Fid")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(fontsize=8.5, ncol=2)

    plt.tight_layout()
    plt.savefig(out_dir / "xai_comparison_faithfulness.png", dpi=160)
    plt.close()


def aggregate_records(recs: list[dict]) -> dict:
    keys = ["top1_acc", "top3_acc", "top5_acc", "top10_acc", "recall@3", "recall@5", "recall@10",
            "mrr", "fid_plus", "fid_minus", "delta_fid", "sparsity", "time_ms"]
    out = {"count": len(recs)}
    for k in keys:
        out[k] = float(np.mean([r[k] for r in recs])) if recs else 0.0
    ifas = [r["ifa"] for r in recs]
    out["ifa_mean"] = float(np.mean(ifas)) if ifas else 0.0
    out["ifa_median"] = float(np.median(ifas)) if ifas else 0.0
    if recs and "flipped" in recs[0]:
        out["cf_flip_rate"] = float(np.mean([1.0 if r["flipped"] else 0.0 for r in recs])) * 100.0
    return out


# =============================================================================
# 7. MAIN BENCHMARK LOOP (3 FROZEN MODELS × 6 PUBLISHED XAI METHODS + RANDOM)
# =============================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--joern-path", type=Path, required=True)
    parser.add_argument("--csv-path", type=Path, required=True)
    parser.add_argument("--ckpt-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--encoder", default="microsoft/unixcoder-base")
    parser.add_argument("--max-nodes", type=int, default=200)
    parser.add_argument("--max-eval-graphs", type=int, default=0, help="0 = evaluate ALL TP flaw-line graphs")
    parser.add_argument("--pg-train-max", type=int, default=1500)
    parser.add_argument("--pg-epochs", type=int, default=15)
    parser.add_argument("--gnnexp-steps", type=int, default=200)
    parser.add_argument("--cf-steps", type=int, default=250)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"=== 6-Method Published GraphXAI Benchmark (3 Frozen Models) | Device={device} ===", flush=True)

    # 1. Load exact commit-split subsets & encode once with Frozen 2-Chunk UniXcoder
    test_vul_items, train_vul_items, train_ben_items = load_commit_split_subsets(
        args.joern_path, args.csv_path, seed=args.seed, max_nodes=args.max_nodes,
        pg_train_max=args.pg_train_max, benign_ref_max=400,
    )
    all_items = test_vul_items + train_vul_items + train_ben_items
    node_emb_table, offsets = encode_contextual_nodes(all_items, args.encoder, device, batch_size=64, max_len=512)

    n_te, n_trv = len(test_vul_items), len(train_vul_items)
    test_graphs = build_graph_tensors(test_vul_items, offsets[:n_te], node_emb_table)
    train_vul_graphs = build_graph_tensors(train_vul_items, offsets[n_te : n_te + n_trv], node_emb_table)
    train_ben_graphs = build_graph_tensors(train_ben_items, offsets[n_te + n_trv :], node_emb_table)

    # Mean benign node feature vector x0 for DeepLIFT (Shrikumar et al., ICML 2017)
    ben_x_all = torch.cat([g["x"] for g in train_ben_graphs], dim=0)
    x_ref_mean = ben_x_all.mean(dim=0).to(device)
    print(f"DeepLIFT mean benign reference computed over {ben_x_all.size(0):,} nodes (dim={x_ref_mean.numel()})", flush=True)
    del ben_x_all, train_ben_graphs, all_items, node_emb_table
    gc.collect()

    model_specs = [
        ("R-GCN (v5.6a v3)", args.ckpt_dir / "rgcn_v56a_v3.pt"),
        ("R-GATv2 (v5.6c)",  args.ckpt_dir / "rgat_v56c.pt"),
        ("GGNN (v5.6d)",     args.ckpt_dir / "ggnn_v56d.pt"),
    ]

    full_summary = {}
    per_model_graph_recs = {}
    tp_id_sets = {}
    qualitative_examples = {}

    for model_name, ckpt_path in model_specs:
        assert ckpt_path.is_file(), f"Missing checkpoint: {ckpt_path}"
        print(f"\n==================== {model_name} ====================", flush=True)
        model, cfg = load_frozen_backbone(ckpt_path, device)
        print(f"Loaded frozen checkpoint {ckpt_path.name} (arch={cfg.get('arch','rgcn')})", flush=True)

        # Filter Test True Positives (y=1 & p>=0.5) & Train True Positives (for PGExplainer)
        tp_test = []
        for g in test_graphs:
            x, src, dst, etype = g["x"].to(device), g["src"].to(device), g["dst"].to(device), g["etype"].to(device)
            p = predict_single_prob(model, x, src, dst, etype)
            if p >= 0.5:
                tp_test.append((g, p))
        if args.max_eval_graphs > 0:
            tp_test = tp_test[: args.max_eval_graphs]
        tp_id_sets[model_name] = {g["id"] for g, _ in tp_test}

        tp_train_for_pg = []
        for g in train_vul_graphs:
            x, src, dst, etype = g["x"].to(device), g["src"].to(device), g["dst"].to(device), g["etype"].to(device)
            if predict_single_prob(model, x, src, dst, etype) >= 0.5:
                tp_train_for_pg.append(g)
        print(f"  Test TP with retained flaw_lines: {len(tp_test)}/{len(test_graphs)} | Train TP for PGExplainer: {len(tp_train_for_pg)}", flush=True)

        # Train PGExplainer on frozen model
        pg_explainer = train_pgexplainer(
            model, tp_train_for_pg, device, hidden_dim=cfg["hidden_dim"], epochs=args.pg_epochs,
        )

        methods = ["Random", "Grad-CAM", "DeepLIFT", "GNNExplainer", "PGExplainer", "EIG-Search", "CFExplainer"]
        method_recs = {m: [] for m in methods}
        rng_rand = np.random.RandomState(args.seed)
        t_mod = time.time()

        for gi, (g, orig_p) in enumerate(tp_test):
            x = g["x"].to(device)
            src, dst, etype = g["src"].to(device), g["dst"].to(device), g["etype"].to(device)

            for m_name in methods:
                ts = time.perf_counter()
                if m_name == "Random":
                    ns, es, sel, extra = explain_random(g, rng_rand)
                elif m_name == "Grad-CAM":
                    ns, es, sel, extra = explain_gradcam(model, x, src, dst, etype)
                elif m_name == "DeepLIFT":
                    ns, es, sel, extra = explain_deeplift(model, x, src, dst, etype, x_ref_mean, steps=20)
                elif m_name == "GNNExplainer":
                    ns, es, sel, extra = explain_gnnexplainer(model, x, src, dst, etype, steps=args.gnnexp_steps)
                elif m_name == "PGExplainer":
                    ns, es, sel, extra = explain_pgexplainer(model, pg_explainer, x, src, dst, etype)
                elif m_name == "EIG-Search":
                    ns, es, sel, extra = explain_eig_search(model, x, src, dst, etype, orig_p)
                elif m_name == "CFExplainer":
                    ns, es, sel, extra = explain_cfexplainer(model, x, src, dst, etype, steps=args.cf_steps)
                elapsed_ms = (time.perf_counter() - ts) * 1000.0

                loc = compute_localization_metrics(ns, g["line_numbers"], g["flaw_set"])
                faith = compute_faithfulness(model, x, src, dst, etype, orig_p, sel)
                rec = {
                    "id": g["id"], "prob": orig_p, "num_nodes": g["num_nodes"], "num_edges": g["num_edges"],
                    "time_ms": elapsed_ms, **loc, **faith, **extra,
                }
                method_recs[m_name].append(rec)

            if (gi + 1) % 50 == 0 or (gi + 1) == len(tp_test):
                print(f"  [{model_name}] Explained {gi+1}/{len(tp_test)} TP graphs ({time.time()-t_mod:.1f}s)", flush=True)

        full_summary[model_name] = {m: aggregate_records(method_recs[m]) for m in methods}
        per_model_graph_recs[model_name] = method_recs

        # Save qualitative top-15 examples for this model
        qualitative_examples[model_name] = []
        for idx_ex in range(min(15, len(tp_test))):
            g, orig_p = tp_test[idx_ex]
            qualitative_examples[model_name].append({
                "id": g["id"], "project": g["project"], "cwe": g["cwe"], "prob": round(orig_p, 4),
                "true_flaw_lines": sorted(g["flaw_set"]),
                "top3_by_method": {m: method_recs[m][idx_ex]["top3_lines"] for m in methods},
            })

        # Print clean model summary table
        print(f"\n--- {model_name} SUMMARY (N={len(tp_test)} TP graphs) ---", flush=True)
        print(f"{'Method':14s} | {'Top1':6s} | {'Top3':6s} | {'Top5':6s} | {'Top10':6s} | {'Rec@5':6s} | {'IFA':6s} | {'Fid+':6s} | {'Fid-':6s} | {'Spars':6s} | {'ms/g':6s}", flush=True)
        for m in methods:
            s = full_summary[model_name][m]
            extra_cf = f" | Flip={s['cf_flip_rate']:.1f}%" if "cf_flip_rate" in s else ""
            print(
                f"{m:14s} | {s['top1_acc']*100:5.1f}% | {s['top3_acc']*100:5.1f}% | {s['top5_acc']*100:5.1f}% | "
                f"{s['top10_acc']*100:5.1f}% | {s['recall@5']*100:5.1f}% | {s['ifa_mean']:6.2f} | "
                f"{s['fid_plus']:6.3f} | {s['fid_minus']:6.3f} | {s['sparsity']:6.3f} | {s['time_ms']:6.1f}{extra_cf}",
                flush=True,
            )

        del model, pg_explainer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Common intersection set across all 3 models (apples-to-apples comparison)
    common_ids = set.intersection(*tp_id_sets.values()) if tp_id_sets else set()
    common_summary = {}
    for model_name in per_model_graph_recs:
        common_summary[model_name] = {
            m: aggregate_records([r for r in recs if r["id"] in common_ids])
            for m, recs in per_model_graph_recs[model_name].items()
        }
    print(f"\nCommon TP intersection across all 3 models: {len(common_ids)} functions", flush=True)

    # Save JSON, CSV, and Plots
    (args.output_dir / "xai_summary_metrics.json").write_text(
        json.dumps({"full_tp_summary": full_summary, "common_intersection_count": len(common_ids), "common_intersection_summary": common_summary}, indent=2),
        encoding="utf-8",
    )
    (args.output_dir / "xai_per_graph_examples.json").write_text(
        json.dumps(qualitative_examples, indent=2), encoding="utf-8"
    )

    csv_path = args.output_dir / "xai_summary_table.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Model", "Method", "Count", "Top1_Acc", "Top3_Acc", "Top5_Acc", "Top10_Acc", "Recall@3", "Recall@5", "Recall@10", "IFA_Mean", "IFA_Median", "MRR", "Fid+", "Fid-", "Delta_Fid", "Sparsity", "Time_ms", "CF_Flip_Rate"])
        for mod, mdict in full_summary.items():
            for meth, s in mdict.items():
                w.writerow([
                    mod, meth, s["count"],
                    round(s["top1_acc"]*100, 2), round(s["top3_acc"]*100, 2), round(s["top5_acc"]*100, 2), round(s["top10_acc"]*100, 2),
                    round(s["recall@3"]*100, 2), round(s["recall@5"]*100, 2), round(s["recall@10"]*100, 2),
                    round(s["ifa_mean"], 3), round(s["ifa_median"], 2), round(s["mrr"], 4),
                    round(s["fid_plus"], 4), round(s["fid_minus"], 4), round(s["delta_fid"], 4),
                    round(s["sparsity"], 4), round(s["time_ms"], 2),
                    round(s.get("cf_flip_rate", -1.0), 2),
                ])

    save_comparison_plots(full_summary, args.output_dir)
    print("\nALL 6-XAI BENCHMARK DONE! Outputs saved to", args.output_dir, flush=True)


if __name__ == "__main__":
    main()
