#!/usr/bin/env python3
"""
6-Method Published GraphXAI Benchmark on Frozen v5.7 Pairwise Contrastive Weighted R-GCN
(Official BigVul Joern Line-CPG, Strict Commit-Split, 100% pure func_before Test TP graphs).
Exact apples-to-apples protocol with v3 benchmark (Header-Filtered + Degree-Normalized Sink-Weighted Projection).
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
    return {int(tok) for tok in re.split(r"[,;\s]+", str(flaw_str).strip()) if tok.isdigit()}


def load_commit_split_subsets(jsonl_path: Path, csv_path: Path, seed: int = 1000, max_nodes: int = 200,
                              pg_train_max: int = 1500, benign_ref_max: int = 400):
    import pandas as pd
    t0 = time.time()
    df_code = pd.read_csv(csv_path, usecols=["func_before"], low_memory=False)
    raw_code_map = {str(idx): val for idx, val in enumerate(df_code["func_before"].tolist()) if isinstance(val, str) and val.strip()}
    del df_code
    gc.collect()
    print(f"Loaded {len(raw_code_map):,} raw functions in {time.time()-t0:.1f}s", flush=True)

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
                parts, spans, pos = [], [], 0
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
                "id": rec_id, "code": code, "label": 1 if int(obj.get("vul", 0)) > 0 else 0,
                "commit_id": cid, "project": str(obj.get("project", "")), "cwe": str(obj.get("cwe", "")),
                "flaw_lines": str(obj.get("flaw_lines", "")), "code_hash": code_hash,
                "cpg": {"stmt_texts": stmt_texts, "stmt_types": stmt_types, "line_numbers": sorted_lns, "char_spans": spans, "edges": edges},
            })
    del raw_code_map
    gc.collect()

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
        return lst[: int(0.8 * n)], lst[int(0.8 * n) : int(0.9 * n)], lst[int(0.9 * n) :]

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
    print(f"Subsets: test_vul_flaw={len(test_vul_flaw)} | train_vul_PG={min(len(train_vul), pg_train_max)} | train_ben_ref={min(len(train_ben), benign_ref_max)}", flush=True)
    return test_vul_flaw, train_vul[:pg_train_max], train_ben[:benign_ref_max]


@torch.no_grad()
def encode_contextual_nodes(all_items, model_name: str, device: torch.device, batch_size: int = 64, max_len: int = 512):
    from transformers import AutoModel, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    encoder = AutoModel.from_pretrained(model_name).to(device).eval()
    emb_dim = encoder.config.hidden_size
    offsets, total_nodes = [], 0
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
    order = sorted(range(len(all_items)), key=lambda idx: len(all_items[idx]["code"]))
    overflow_jobs = []

    def run_pass(job_list):
        for b_start in range(0, len(job_list), eff_bs):
            b_jobs = job_list[b_start : b_start + eff_bs]
            b_codes = [all_items[fidx]["code"][s_off:] for fidx, s_off in b_jobs]
            enc = tokenizer(b_codes, padding=True, truncation=True, max_length=max_len, return_offsets_mapping=True, return_tensors="pt")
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
                any_uncov = False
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
                    elif s_off == 0:
                        node_embs[g_idx] = func_mean.astype(np.float16)
                        if s0 >= max_cov_char:
                            any_uncov = True
                if s_off == 0 and any_uncov and max_cov_char < len(all_items[func_idx]["code"]):
                    next_off = max(0, max_cov_char - 256)
                    if next_off > 0:
                        overflow_jobs.append((func_idx, next_off))

    run_pass([(idx, 0) for idx in order])
    if overflow_jobs:
        overflow_jobs.sort(key=lambda pair: len(all_items[pair[0]]["code"]) - pair[1])
        run_pass(overflow_jobs)
    del encoder, tokenizer, node_covered
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return torch.from_numpy(node_embs), offsets


def build_graph_tensors(items, offsets_slice, node_emb_table):
    num_rels, num_stmt_types = len(EDGE_RELATIONS), len(STMT_TYPES)
    graphs = []
    for item, off in zip(items, offsets_slice):
        cpg = item["cpg"]
        n = len(cpg["stmt_texts"])
        sem = node_emb_table[off : off + n].float()
        typ = F.one_hot(torch.tensor(cpg["stmt_types"], dtype=torch.long), num_classes=num_stmt_types).float()
        lines = cpg["line_numbers"]
        rel_pos = torch.tensor([ln / max(1, max(lines)) for ln in lines], dtype=torch.float32).unsqueeze(-1)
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
        hdr = torch.zeros(n, dtype=torch.bool)
        if n > 1:
            hdr[0] = True
        graphs.append({
            "id": item["id"], "project": item["project"], "cwe": item["cwe"],
            "line_numbers": lines, "flaw_set": item.get("flaw_set", set()),
            "x": x, "src": src, "dst": dst, "etype": etype, "header_mask": hdr,
            "num_nodes": n, "num_edges": len(edges),
        })
    return graphs


# =============================================================================
# EXACT v5.7 PairwiseWeightedRGCN ARCHITECTURE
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
        nn.init.xavier_uniform_(self.w_src.weight)
        nn.init.xavier_uniform_(self.w_dst.weight)
        nn.init.xavier_uniform_(self.rel_emb.weight)
        nn.init.xavier_uniform_(self.attn_vec)
        nn.init.xavier_uniform_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        nn.init.xavier_uniform_(self.self_loop.weight)
        nn.init.zeros_(self.self_loop.bias)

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
        alpha = F.dropout(alpha, p=self.attn_dropout, training=self.training)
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
            h = F.dropout(h, p=self.dropout, training=self.training)
        return h


class PairwiseWeightedRGCN(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 256, num_relations: int = 4, num_bases: int = 4,
                 num_layers: int = 3, dropout: float = 0.45, mask_header_readout: bool = True,
                 arch: str = "rgcn", num_heads: int = 4):
        super().__init__()
        self.arch = arch
        self.mask_header_readout = mask_header_readout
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
                WeightedRGCNLayer(hidden_dim, hidden_dim, num_relations, num_bases) for _ in range(num_layers)
            ])
            self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        self.attn_gate = nn.Sequential(nn.Linear(hidden_dim, hidden_dim // 2), nn.Tanh(), nn.Linear(hidden_dim // 2, 1))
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

    def pool(self, h, batch_idx, num_graphs, header_mask=None):
        active = (~header_mask) if (self.mask_header_readout and header_mask is not None) else torch.ones(h.size(0), dtype=torch.bool, device=h.device)
        w_act = active.float()
        mean_pool = torch.zeros(num_graphs, h.size(1), device=h.device, dtype=h.dtype)
        counts = torch.zeros(num_graphs, device=h.device, dtype=h.dtype)
        mean_pool.index_add_(0, batch_idx, h * w_act.unsqueeze(-1))
        counts.index_add_(0, batch_idx, w_act)
        mean_pool = mean_pool / counts.clamp(min=1.0).unsqueeze(-1)

        h_for_max = torch.where(active.unsqueeze(-1), h, torch.full_like(h, -1e9))
        max_pool = torch.full((num_graphs, h.size(1)), -1e9, device=h.device, dtype=h.dtype)
        max_pool.scatter_reduce_(0, batch_idx.unsqueeze(-1).expand_as(h), h_for_max, reduce="amax", include_self=True)

        gate_logits = self.attn_gate(h).squeeze(-1)
        gate_logits = torch.where(active, gate_logits, torch.full_like(gate_logits, -1e9))
        max_g = torch.full((num_graphs,), -1e9, device=h.device, dtype=h.dtype)
        max_g.scatter_reduce_(0, batch_idx, gate_logits, reduce="amax", include_self=True)
        exp_g = torch.exp((gate_logits - max_g[batch_idx]).clamp(min=-20.0, max=20.0)) * w_act
        sum_g = torch.zeros(num_graphs, device=h.device, dtype=h.dtype)
        sum_g.index_add_(0, batch_idx, exp_g)
        alpha = exp_g / sum_g[batch_idx].clamp(min=1e-8)
        attn_pool = torch.zeros(num_graphs, h.size(1), device=h.device, dtype=h.dtype)
        attn_pool.index_add_(0, batch_idx, h * alpha.unsqueeze(-1))
        return torch.cat([mean_pool, max_pool, attn_pool], dim=-1)

    def forward(self, x, src, dst, etype, batch_idx, num_graphs, edge_weight=None, header_mask=None):
        h = self.encode_nodes(x, src, dst, etype, edge_weight=edge_weight)
        g_emb = self.pool(h, batch_idx, num_graphs, header_mask=header_mask)
        logits = self.classifier(g_emb)
        return logits, g_emb, h


def load_frozen_v57(ckpt_path: Path, device: torch.device):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    arch_raw = cfg.get("arch", "rgcn")
    arch = "ggnn" if "ggnn" in arch_raw else ("rgat" if "rgat" in arch_raw else "rgcn")
    model = PairwiseWeightedRGCN(
        in_dim=cfg["in_dim"], hidden_dim=cfg["hidden_dim"], num_relations=cfg["num_relations"],
        num_bases=cfg.get("num_bases", 4), num_layers=cfg["num_layers"],
        dropout=cfg.get("dropout", 0.45), mask_header_readout=cfg.get("mask_header_readout", True),
        arch=arch, num_heads=cfg.get("num_heads", 4),
    ).to(device)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, cfg


@torch.no_grad()
def predict_single_prob(model, x, src, dst, etype, hmask, edge_weight=None) -> float:
    bidx = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
    logits, _, _ = model(x, src, dst, etype, bidx, 1, edge_weight=edge_weight, header_mask=hmask)
    return float(F.softmax(logits, dim=-1)[0, 1].item())


def edge_scores_to_node_scores(edge_scores: np.ndarray, src_np: np.ndarray, dst_np: np.ndarray, num_nodes: int) -> np.ndarray:
    sum_s = np.zeros(num_nodes, dtype=np.float64)
    w_sum = np.zeros(num_nodes, dtype=np.float64)
    cnt = np.zeros(num_nodes, dtype=np.float64)
    for e_idx, sc in enumerate(edge_scores):
        u, v = int(src_np[e_idx]), int(dst_np[e_idx])
        sum_s[u] += 0.35 * sc; w_sum[u] += 0.35; cnt[u] += 1.0
        sum_s[v] += 0.65 * sc; w_sum[v] += 0.65; cnt[v] += 1.0
    return np.where(cnt > 0, np.divide(sum_s, np.maximum(w_sum, 1e-8)), -1e6)


def compute_localization_metrics(node_scores: np.ndarray, line_numbers: list[int], flaw_set: set[int], exclude_mask: np.ndarray):
    scores = node_scores.astype(np.float64).copy()
    if (~exclude_mask).any():
        scores[exclude_mask] = -1e12
    order = np.argsort(-scores)
    ranked_lines = [line_numbers[i] for i in order if not exclude_mask[i]] or [line_numbers[i] for i in order]
    first_hit = next((rank for rank, ln in enumerate(ranked_lines) if ln in flaw_set), None)
    ifa = first_hit if first_hit is not None else len(ranked_lines)
    mrr = (1.0 / (first_hit + 1)) if first_hit is not None else 0.0
    res = {"ifa": float(ifa), "mrr": float(mrr), "top3_lines": ranked_lines[:3]}
    for k in (1, 3, 5, 10):
        hits = len(set(ranked_lines[:k]) & flaw_set)
        res[f"top{k}_acc"] = 1.0 if hits > 0 else 0.0
        res[f"recall@{k}"] = hits / max(1, len(flaw_set))
    return res


@torch.no_grad()
def compute_faithfulness(model, x, src, dst, etype, hmask, orig_prob: float, sel_idx: np.ndarray):
    E = src.numel()
    if E == 0:
        return {"fid_plus": 0.0, "fid_minus": 0.0, "delta_fid": 0.0, "sparsity": 1.0}
    sel_mask = torch.zeros(E, dtype=torch.bool, device=x.device)
    if len(sel_idx) > 0:
        sel_mask[torch.as_tensor(sel_idx, dtype=torch.long, device=x.device)] = True
    p_minus = predict_single_prob(model, x, src[~sel_mask], dst[~sel_mask], etype[~sel_mask], hmask)
    p_only = predict_single_prob(model, x, src[sel_mask], dst[sel_mask], etype[sel_mask], hmask)
    fp, fm = orig_prob - p_minus, orig_prob - p_only
    return {"fid_plus": float(fp), "fid_minus": float(fm), "delta_fid": float(fp - fm), "sparsity": float(1.0 - len(sel_idx) / float(E))}


class PGExplainerMLP(nn.Module):
    def __init__(self, hidden_dim: int, num_relations: int = 4):
        super().__init__()
        self.num_relations = num_relations
        self.net = nn.Sequential(nn.Linear(hidden_dim * 2 + num_relations, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, z, src, dst, etype):
        return self.net(torch.cat([z[src], z[dst], F.one_hot(etype, num_classes=self.num_relations).float()], dim=-1)).squeeze(-1)


def train_pgexplainer(model, train_tp_graphs, device, hidden_dim=256, epochs=15, lr=3e-3, t0=5.0, t1=0.2):
    explainer = PGExplainerMLP(hidden_dim, 4).to(device)
    opt = torch.optim.Adam(explainer.parameters(), lr=lr)
    target = torch.tensor([1], dtype=torch.long, device=device)
    cached = []
    with torch.no_grad():
        for g in train_tp_graphs:
            x, src, dst, etype, hmask = g["x"].to(device), g["src"].to(device), g["dst"].to(device), g["etype"].to(device), g["header_mask"].to(device)
            z = model.encode_nodes(x, src, dst, etype).detach()
            cached.append((x, src, dst, etype, hmask, z))
    for ep in range(epochs):
        tau = t0 * ((t1 / t0) ** (ep / max(1, epochs - 1)))
        random.shuffle(cached)
        for x, src, dst, etype, hmask, z in cached:
            opt.zero_grad()
            w = explainer(z, src, dst, etype)
            eps = torch.rand_like(w).clamp(1e-6, 1.0 - 1e-6)
            m = torch.sigmoid((torch.log(eps) - torch.log(1.0 - eps) + w) / tau)
            bidx = torch.zeros(x.size(0), dtype=torch.long, device=device)
            logits, _, _ = model(x, src, dst, etype, bidx, 1, edge_weight=m, header_mask=hmask)
            m_c = m.clamp(1e-6, 1.0 - 1e-6)
            loss = F.cross_entropy(logits, target) + 0.005 * m.sum() + 0.1 * (-m_c * torch.log(m_c) - (1.0 - m_c) * torch.log(1.0 - m_c)).mean()
            loss.backward()
            opt.step()
    return explainer.eval()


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--joern-path", type=Path, required=True)
    parser.add_argument("--csv-path", type=Path, required=True)
    parser.add_argument("--ckpt-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--encoder", default="microsoft/unixcoder-base")
    parser.add_argument("--max-nodes", type=int, default=200)
    parser.add_argument("--pg-train-max", type=int, default=1500)
    parser.add_argument("--pg-epochs", type=int, default=15)
    parser.add_argument("--gnnexp-steps", type=int, default=150)
    parser.add_argument("--cf-steps", type=int, default=180)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"=== 6-Method GraphXAI on v5.7 Pairwise R-GCN | Device={device} ===", flush=True)

    test_vul_items, train_vul_items, train_ben_items = load_commit_split_subsets(
        args.joern_path, args.csv_path, seed=args.seed, max_nodes=args.max_nodes, pg_train_max=args.pg_train_max
    )
    all_items = test_vul_items + train_vul_items + train_ben_items
    node_emb_table, offsets = encode_contextual_nodes(all_items, args.encoder, device)
    n_te, n_trv = len(test_vul_items), len(train_vul_items)
    test_graphs = build_graph_tensors(test_vul_items, offsets[:n_te], node_emb_table)
    train_vul_graphs = build_graph_tensors(train_vul_items, offsets[n_te : n_te + n_trv], node_emb_table)
    train_ben_graphs = build_graph_tensors(train_ben_items, offsets[n_te + n_trv :], node_emb_table)
    x_ref_mean = torch.cat([g["x"] for g in train_ben_graphs], dim=0).mean(dim=0).to(device)
    del train_ben_graphs, all_items, node_emb_table
    gc.collect()

    model, cfg = load_frozen_v57(args.ckpt_path, device)
    tp_test = []
    for g in test_graphs:
        p = predict_single_prob(model, g["x"].to(device), g["src"].to(device), g["dst"].to(device), g["etype"].to(device), g["header_mask"].to(device))
        if p >= 0.5:
            tp_test.append((g, p))
    tp_train = [g for g in train_vul_graphs if predict_single_prob(model, g["x"].to(device), g["src"].to(device), g["dst"].to(device), g["etype"].to(device), g["header_mask"].to(device)) >= 0.5]
    print(f"v5.7 Test TP with flaw_lines: {len(tp_test)}/{len(test_graphs)} | Train TP for PG: {len(tp_train)}", flush=True)

    pg_explainer = train_pgexplainer(model, tp_train, device, hidden_dim=cfg["hidden_dim"], epochs=args.pg_epochs)
    methods = ["Random", "Attn-Gate", "EIG-Node", "Grad-CAM", "DeepLIFT", "GNNExplainer", "PGExplainer", "EIG-Search", "CFExplainer"]
    method_recs = {m: [] for m in methods}
    rng_rand = np.random.RandomState(args.seed)
    t0 = time.time()

    for gi, (g, orig_p) in enumerate(tp_test):
        x = g["x"].to(device)
        src, dst, etype, hmask = g["src"].to(device), g["dst"].to(device), g["etype"].to(device), g["header_mask"].to(device)
        src_np, dst_np = g["src"].numpy(), g["dst"].numpy()
        excl = g["header_mask"].numpy()
        N, E = g["num_nodes"], g["num_edges"]
        bidx = torch.zeros(N, dtype=torch.long, device=device)

        for m_name in methods:
            ts = time.perf_counter()
            extra = {}
            if m_name == "Random":
                ns, es = rng_rand.rand(N), rng_rand.rand(E)
                sel = np.argsort(-es)[: max(1, int(math.ceil(0.2 * E)))]
            elif m_name == "Attn-Gate":
                with torch.no_grad():
                    h = model.encode_nodes(x, src, dst, etype)
                    gl = model.attn_gate(h).squeeze(-1)
                    gl = torch.where(~hmask, gl, torch.full_like(gl, -1e9))
                    ns = F.softmax(gl, dim=0).cpu().numpy()
                es = 0.5 * (ns[src_np] + ns[dst_np])
                sel = np.argsort(-es)[: max(1, int(math.ceil(0.2 * E)))]
            elif m_name == "EIG-Node":
                s_n = np.zeros(N, dtype=np.float64)
                with torch.no_grad():
                    for st in range(0, N, 64):
                        en = min(N, st + 64); B = en - st
                        x_b = x.repeat(B, 1).clone()
                        for bi, ni in enumerate(range(st, en)):
                            x_b[bi * N + ni] = x_ref_mean
                        offs = (torch.arange(B, device=device) * N).repeat_interleave(E)
                        logits_b, _, _ = model(x_b, src.repeat(B) + offs, dst.repeat(B) + offs, etype.repeat(B),
                                               torch.arange(B, device=device).repeat_interleave(N), B, header_mask=hmask.repeat(B))
                        s_n[st:en] = orig_p - F.softmax(logits_b, dim=-1)[:, 1].cpu().numpy()
                ns = s_n
                pos_n = np.maximum(ns, 0.0)
                es = 0.5 * (pos_n[src_np] + pos_n[dst_np])
                sel = np.argsort(-es)[: max(1, int(math.ceil(0.2 * E)))]
            elif m_name == "Grad-CAM":
                x_in = x.detach().clone().requires_grad_(True)
                h = model.encode_nodes(x_in, src, dst, etype)
                h.retain_grad()
                logits = model.classifier(model.pool(h, bidx, 1, header_mask=hmask))
                model.zero_grad(); logits[0, 1].backward()
                alpha = h.grad.detach().mean(dim=0)
                ns = F.relu((h.detach() * alpha.unsqueeze(0)).sum(dim=-1)).cpu().numpy()
                es = 0.5 * (ns[src_np] + ns[dst_np])
                sel = np.argsort(-es)[: max(1, int(math.ceil(0.2 * E)))]
            elif m_name == "DeepLIFT":
                x0 = x_ref_mean.unsqueeze(0).expand_as(x).detach()
                dx = (x - x0).detach()
                tg = torch.zeros_like(x)
                for s in range(20):
                    xs = (x0 + ((s + 0.5) / 20.0) * dx).detach().requires_grad_(True)
                    logits, _, _ = model(xs, src, dst, etype, bidx, 1, header_mask=hmask)
                    model.zero_grad(); logits[0, 1].backward()
                    tg += xs.grad.detach()
                ns = (dx * (tg / 20.0)).sum(dim=-1).cpu().numpy()
                pos_n = np.maximum(ns, 0.0)
                es = 0.5 * (pos_n[src_np] + pos_n[dst_np])
                sel = np.argsort(-es)[: max(1, int(math.ceil(0.2 * E)))]
            elif m_name == "GNNExplainer":
                ml = nn.Parameter(torch.randn(E, device=device) * 0.1)
                opt = torch.optim.Adam([ml], lr=0.05)
                tgt = torch.tensor([1], dtype=torch.long, device=device)
                for _ in range(args.gnnexp_steps):
                    opt.zero_grad()
                    m = torch.sigmoid(ml)
                    logits, _, _ = model(x, src, dst, etype, bidx, 1, edge_weight=m, header_mask=hmask)
                    mc = m.clamp(1e-6, 1.0 - 1e-6)
                    loss = F.cross_entropy(logits, tgt) + 0.005 * m.sum() + 0.1 * (-mc * torch.log(mc) - (1.0 - mc) * torch.log(1.0 - mc)).mean()
                    loss.backward(); opt.step()
                es = torch.sigmoid(ml).detach().cpu().numpy()
                ns = edge_scores_to_node_scores(es, src_np, dst_np, N)
                sel = np.argsort(-es)[: max(1, int(math.ceil(0.2 * E)))]
            elif m_name == "PGExplainer":
                with torch.no_grad():
                    z = model.encode_nodes(x, src, dst, etype)
                    es = torch.sigmoid(pg_explainer(z, src, dst, etype)).cpu().numpy()
                ns = edge_scores_to_node_scores(es, src_np, dst_np, N)
                sel = np.argsort(-es)[: max(1, int(math.ceil(0.2 * E)))]
            elif m_name == "EIG-Search":
                s_e = np.zeros(E, dtype=np.float64)
                with torch.no_grad():
                    for st in range(0, E, 64):
                        en = min(E, st + 64); B = en - st
                        srcs, dsts, ets = [], [], []
                        for bi, de in enumerate(range(st, en)):
                            kp = torch.ones(E, dtype=torch.bool, device=device); kp[de] = False
                            srcs.append(src[kp] + bi * N); dsts.append(dst[kp] + bi * N); ets.append(etype[kp])
                        logits_b, _, _ = model(x.repeat(B, 1), torch.cat(srcs), torch.cat(dsts), torch.cat(ets),
                                               torch.arange(B, device=device).repeat_interleave(N), B, header_mask=hmask.repeat(B))
                        s_e[st:en] = orig_p - F.softmax(logits_b, dim=-1)[:, 1].cpu().numpy()
                order = np.argsort(-s_e)
                cand_ks = sorted(set(list(range(1, min(E, 21))) + [max(1, int(round(E * f))) for f in (0.15, 0.2, 0.25, 0.3, 0.4, 0.5)]))
                cand_ks = [k for k in cand_ks if 1 <= k <= E]
                best_k, best_df = cand_ks[0], -1e9
                for k in cand_ks:
                    fm = compute_faithfulness(model, x, src, dst, etype, hmask, orig_p, order[:k])
                    if fm["delta_fid"] > best_df:
                        best_df, best_k = fm["delta_fid"], k
                es, ns, sel = s_e, edge_scores_to_node_scores(s_e, src_np, dst_np, N), order[:best_k]
            elif m_name == "CFExplainer":
                ml = nn.Parameter(torch.full((E,), 4.0, device=device))
                opt = torch.optim.Adam([ml], lr=0.08)
                ones = torch.ones(E, device=device)
                best_m, best_rem, flipped = None, E + 1, False
                for _ in range(args.cf_steps):
                    opt.zero_grad()
                    m = torch.sigmoid(ml)
                    logits, _, _ = model(x, src, dst, etype, bidx, 1, edge_weight=m, header_mask=hmask)
                    p_vul = F.softmax(logits, dim=-1)[0, 1]
                    loss = 0.5 * p_vul + 0.5 * F.binary_cross_entropy(m.clamp(1e-6, 1.0 - 1e-6), ones)
                    loss.backward(); opt.step()
                    with torch.no_grad():
                        if float(p_vul.item()) < 0.5:
                            flipped = True
                            nr = int((m < 0.5).sum().item())
                            if 0 < nr < best_rem:
                                best_rem, best_m = nr, m.detach().clone()
                fm_vec = best_m if best_m is not None else torch.sigmoid(ml).detach()
                es = (1.0 - fm_vec).cpu().numpy()
                ns = edge_scores_to_node_scores(es, src_np, dst_np, N)
                sel = np.where(es > 0.5)[0] if (flipped and best_m is not None) else np.argsort(-es)[: max(1, min(8, E))]
                if len(sel) == 0:
                    sel = np.argsort(-es)[: max(1, min(8, E))]
                extra = {"flipped": bool(flipped)}

            elapsed_ms = (time.perf_counter() - ts) * 1000.0
            loc = compute_localization_metrics(ns, g["line_numbers"], g["flaw_set"], excl)
            faith = compute_faithfulness(model, x, src, dst, etype, hmask, orig_p, sel)
            method_recs[m_name].append({"id": g["id"], "prob": orig_p, "time_ms": elapsed_ms, **loc, **faith, **extra})

        if (gi + 1) % 50 == 0 or (gi + 1) == len(tp_test):
            print(f"  [v5.7 Pairwise R-GCN] Explained {gi+1}/{len(tp_test)} TP graphs ({time.time()-t0:.1f}s)", flush=True)

    summary = {m: aggregate_records(method_recs[m]) for m in methods}
    print(f"\n=== v5.7 PAIRWISE R-GCN 6-XAI SUMMARY (N={len(tp_test)} TP graphs) ===", flush=True)
    print(f"{'Method':14s} | {'Top1':6s} | {'Top3':6s} | {'Top5':6s} | {'Top10':6s} | {'Rec@5':6s} | {'IFA':6s} | {'Med':4s} | {'Fid+':6s} | {'Fid-':6s} | {'Spars':6s}", flush=True)
    for m in methods:
        s = summary[m]
        cf_s = f" | Flip={s['cf_flip_rate']:.1f}%" if "cf_flip_rate" in s else ""
        print(
            f"{m:14s} | {s['top1_acc']*100:5.1f}% | {s['top3_acc']*100:5.1f}% | {s['top5_acc']*100:5.1f}% | "
            f"{s['top10_acc']*100:5.1f}% | {s['recall@5']*100:5.1f}% | {s['ifa_mean']:6.2f} | {s['ifa_median']:4.1f} | "
            f"{s['fid_plus']:6.3f} | {s['fid_minus']:6.3f} | {s['sparsity']:6.3f}{cf_s}",
            flush=True,
        )

    (args.output_dir / "xai_v57_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (args.output_dir / "xai_v57_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Method", "Count", "Top1_Acc", "Top3_Acc", "Top5_Acc", "Top10_Acc", "Recall@5", "Recall@10", "IFA_Mean", "IFA_Median", "MRR", "Fid+", "Fid-", "Delta_Fid", "Sparsity", "Time_ms", "CF_Flip_Rate"])
        for m in methods:
            s = summary[m]
            w.writerow([m, s["count"], round(s["top1_acc"]*100,2), round(s["top3_acc"]*100,2), round(s["top5_acc"]*100,2), round(s["top10_acc"]*100,2),
                        round(s["recall@5"]*100,2), round(s["recall@10"]*100,2), round(s["ifa_mean"],3), round(s["ifa_median"],1), round(s["mrr"],4),
                        round(s["fid_plus"],4), round(s["fid_minus"],4), round(s["delta_fid"],4), round(s["sparsity"],4), round(s["time_ms"],2), round(s.get("cf_flip_rate",-1.0),2)])
    print("ALL DONE! Saved to", args.output_dir, flush=True)


if __name__ == "__main__":
    main()
