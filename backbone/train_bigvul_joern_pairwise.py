#!/usr/bin/env python3
"""
Plan B v5.7 (Pairwise / Contrastive Backbone on 1 Model — Weighted R-GCN):
Official BigVul Joern Line-Level CPG + Strict Commit-Level Split (80/10/10) + SHA-256 Dedup
+ 100% Frozen 2-Chunk UniXcoder (intact func_before & func_after)
+ Pairwise Hard-Negative & Margin-Contrastive Training on (G_before, G_after) pairs (PrimeVul ICSE 2025 style)
+ Header-Masked Sparse Attention Readout + Same-Class Manifold Mixup + EMA.

Also evaluates official PrimeVul Pairwise Metrics (P-C, P-V, P-B, P-R) on Test (func_before, func_after) pairs!
"""

import argparse
import copy
import difflib
import gc
import gzip
import hashlib
import json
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
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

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
IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
C_KEYWORDS = {
    "if", "else", "for", "while", "do", "switch", "case", "default", "break", "continue",
    "return", "goto", "int", "char", "void", "long", "short", "float", "double", "unsigned",
    "signed", "const", "static", "struct", "enum", "typedef", "sizeof", "NULL", "true", "false",
    "bool", "auto", "extern", "inline", "register", "volatile", "union", "class", "public", "private",
}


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


def build_patched_counterpart_cpg(before_rec: dict, func_after: str, max_nodes: int = 200):
    """Build patched Line-CPG G_after aligned to Joern G_before via difflib.
    Unchanged lines inherit exact Joern AST/CFG/CDG/DDG edges; modified/added lines
    receive clean CFG + variable-DDG edges so there is no structural shortcut gap.
    """
    if not isinstance(func_after, str) or not func_after.strip():
        return None
    if re.sub(r"\s+", " ", func_after.strip()) == re.sub(r"\s+", " ", before_rec["code"].strip()):
        return None

    after_phys = func_after.splitlines()
    # Keep non-empty code lines (excluding standalone braces/comments) up to max_nodes
    after_lns, after_texts = [], []
    for ln_idx, txt in enumerate(after_phys, start=1):
        st = txt.strip()
        if not st or st in ("{", "}", "};") or st.startswith("//") or st.startswith("/*"):
            continue
        after_lns.append(ln_idx)
        after_texts.append(st)
        if len(after_lns) >= max_nodes:
            break
    if len(after_lns) < 2:
        return None

    b_cpg = before_rec["cpg"]
    b_texts = b_cpg["stmt_texts"]
    sm = difflib.SequenceMatcher(None, b_texts, after_texts, autojunk=False)
    b_to_a = {}
    matched_a = set()
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                b_to_a[i1 + k] = j1 + k
                matched_a.add(j1 + k)

    edge_set = set()
    # 1. Inherit exact Joern edges between unchanged lines
    for s_i, r_i, d_i in b_cpg["edges"]:
        if s_i in b_to_a and d_i in b_to_a:
            sa, da = b_to_a[s_i], b_to_a[d_i]
            if sa != da:
                edge_set.add((sa, r_i, da))

    # 2. Connect newly added/modified lines with CFG & variable-DDG
    n_a = len(after_texts)
    last_def = {}
    for idx, txt in enumerate(after_texts):
        if idx not in matched_a:
            if idx > 0:
                edge_set.add((idx - 1, EDGE_RELATIONS["CFG"], idx))
            if idx + 1 < n_a:
                edge_set.add((idx, EDGE_RELATIONS["CFG"], idx + 1))
        toks = [t for t in IDENT_RE.findall(txt) if t not in C_KEYWORDS and len(t) > 1]
        if idx not in matched_a:
            for t in toks:
                if t in last_def and last_def[t] != idx:
                    edge_set.add((last_def[t], EDGE_RELATIONS["DDG"], idx))
        if "=" in txt or DECL_RE.match(txt):
            for t in toks[:2]:
                last_def[t] = idx

    line_spans = _compute_line_char_spans(func_after)
    max_ln_idx = len(line_spans) - 1
    spans = [line_spans[max(1, min(ln, max_ln_idx))] for ln in after_lns]
    stmt_types = [_classify_line_type(t, i) for i, t in enumerate(after_texts)]

    return {
        "id": f"{before_rec['id']}_after",
        "pair_of": before_rec["id"],
        "code": func_after,
        "label": 0,
        "commit_id": before_rec["commit_id"],
        "project": before_rec["project"],
        "cwe": before_rec["cwe"],
        "flaw_lines": "",
        "parser_source": "joern_diff_patch",
        "cpg": {
            "stmt_texts": after_texts,
            "stmt_types": stmt_types,
            "line_numbers": after_lns,
            "char_spans": spans,
            "edges": sorted(edge_set),
        },
    }


# =============================================================================
# 1. LOAD CLEAN JOERN LINE-CPG + PAIRWISE FUNC_AFTER COUNTERPARTS
# =============================================================================
def load_joern_commit_split_with_pairs(jsonl_path: Path, csv_path: Path, seed: int, max_nodes: int = 200, max_rows: int = 0):
    import pandas as pd
    t_c = time.time()
    print(f"Loading raw func_before & func_after from CSV: {csv_path}", flush=True)
    df_code = pd.read_csv(csv_path, usecols=["func_before", "func_after"], low_memory=False)
    raw_before_map, raw_after_map = {}, {}
    for idx, (fb, fa) in enumerate(zip(df_code["func_before"].tolist(), df_code["func_after"].tolist())):
        if isinstance(fb, str) and fb.strip():
            raw_before_map[str(idx)] = fb
        if isinstance(fa, str) and fa.strip():
            raw_after_map[str(idx)] = fa
    del df_code
    gc.collect()
    print(f"Loaded {len(raw_before_map):,} func_before & {len(raw_after_map):,} func_after in {time.time()-t_c:.1f}s", flush=True)

    t0 = time.time()
    records = []
    opener = gzip.open if str(jsonl_path).endswith(".gz") else open
    with opener(jsonl_path, "rt", encoding="utf-8") as f:
        for line in f:
            if max_rows > 0 and len(records) >= max_rows:
                break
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
            raw_code = raw_before_map.get(rec_id)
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
                "parser_source": str(obj.get("parser_source", "joern")),
                "cpg": {
                    "stmt_texts": stmt_texts,
                    "stmt_types": stmt_types,
                    "line_numbers": sorted_lns,
                    "char_spans": spans,
                    "edges": edges,
                },
            })
    del raw_before_map
    gc.collect()
    print(f"Loaded {len(records):,} Joern graphs in {time.time()-t0:.1f}s", flush=True)

    # Strict Commit-Level Stratified Split (80/10/10, exact seed=1000)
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

    # Build patched counterpart G_after for Train vulnerable functions & Test vulnerable functions (for P-C/P-V/P-B/P-R)
    t_p = time.time()
    train_after_items, test_after_items = [], []
    for r in clean_train:
        if r["label"] == 1:
            fa = raw_after_map.get(r["id"])
            pa = build_patched_counterpart_cpg(r, fa, max_nodes=max_nodes)
            if pa is not None:
                train_after_items.append(pa)
    for r in clean_test:
        if r["label"] == 1:
            fa = raw_after_map.get(r["id"])
            pa = build_patched_counterpart_cpg(r, fa, max_nodes=max_nodes)
            if pa is not None:
                test_after_items.append(pa)
    del raw_after_map
    gc.collect()
    print(
        f"Built patched counterparts in {time.time()-t_p:.1f}s: "
        f"train_pairs={len(train_after_items):,} | test_pairs={len(test_after_items):,}",
        flush=True,
    )

    stats = {
        "train": len(clean_train), "train_pos": sum(x["label"] for x in clean_train),
        "train_patched_pairs": len(train_after_items),
        "val": len(clean_val), "val_pos": sum(x["label"] for x in clean_val),
        "test": len(clean_test), "test_pos": sum(x["label"] for x in clean_test),
        "test_patched_pairs": len(test_after_items),
    }
    return clean_train, clean_val, clean_test, train_after_items, test_after_items, stats


# =============================================================================
# 2. FROZEN 2-CHUNK CONTEXTUAL UNIXCODER ENCODING
# =============================================================================
@torch.no_grad()
def encode_contextual_function_nodes(all_items, model_name: str, device: torch.device, batch_size: int = 64, max_len: int = 512):
    offsets = []
    total_nodes = 0
    for item in all_items:
        offsets.append(total_nodes)
        total_nodes += len(item["cpg"]["stmt_texts"])

    if model_name == "hash_debug":
        embs = torch.randn(total_nodes, 64, dtype=torch.float16)
        return embs, offsets

    from transformers import AutoModel, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    encoder = AutoModel.from_pretrained(model_name).to(device)
    encoder.eval()
    emb_dim = encoder.config.hidden_size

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
        t_p = time.time()
        n_jobs = len(job_list)
        for b_start in range(0, n_jobs, eff_bs):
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
            step = b_start // eff_bs + 1
            if step % 200 == 0 or (b_start + eff_bs) >= n_jobs:
                done = min(b_start + eff_bs, n_jobs)
                print(f"  [{pass_name}] {done:,}/{n_jobs:,} ({done/max(1e-3, time.time()-t_p):.1f} funcs/s)", flush=True)

    run_pass([(idx, 0) for idx in order], "Chunk-1")
    if overflow_jobs:
        overflow_jobs.sort(key=lambda pair: len(all_items[pair[0]]["code"]) - pair[1])
        run_pass(overflow_jobs, "Chunk-2")
    print(f"2-Chunk encoding done in {time.time()-t0:.1f}s | shape={node_embs.shape} | cov={100.0*node_covered.sum()/max(1,total_nodes):.1f}%", flush=True)
    del encoder, tokenizer, node_covered
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return torch.from_numpy(node_embs), offsets


def pack_graphs(items, offsets_slice):
    packed = []
    num_rels = len(EDGE_RELATIONS)
    for item, off in zip(items, offsets_slice):
        cpg = item["cpg"]
        n = len(cpg["stmt_texts"])
        s_types = torch.tensor(cpg["stmt_types"], dtype=torch.long)
        lines = cpg["line_numbers"]
        max_ln = max(1, max(lines))
        rel_pos = torch.tensor([ln / max_ln for ln in lines], dtype=torch.float32).unsqueeze(-1)
        in_deg = torch.zeros((n, num_rels), dtype=torch.float32)
        out_deg = torch.zeros((n, num_rels), dtype=torch.float32)
        edges = cpg["edges"]
        if edges:
            src = torch.tensor([e[0] for e in edges], dtype=torch.long)
            etype = torch.tensor([e[1] for e in edges], dtype=torch.long)
            dst = torch.tensor([e[2] for e in edges], dtype=torch.long)
            for s_i, r_i, d_i in edges:
                out_deg[s_i, r_i] += 1.0
                in_deg[d_i, r_i] += 1.0
        else:
            src = torch.zeros(0, dtype=torch.long)
            etype = torch.zeros(0, dtype=torch.long)
            dst = torch.zeros(0, dtype=torch.long)
        struct_f = torch.cat([rel_pos, torch.log1p(in_deg), torch.log1p(out_deg)], dim=-1).to(torch.float16)
        packed.append({
            "id": item["id"], "pair_of": item.get("pair_of", ""),
            "project": item["project"], "commit_id": item["commit_id"],
            "cwe": item["cwe"], "flaw_lines": item["flaw_lines"], "line_numbers": lines,
            "node_offset": int(off), "num_nodes": n,
            "stmt_types": s_types, "struct_f": struct_f,
            "src": src, "etype": etype, "dst": dst,
            "y": item["label"],
        })
    return packed


def collate_batch(batch, node_emb_table, num_stmt_types, device,
                  augment: bool = False, drop_edge_p: float = 0.15, feat_noise_std: float = 0.03, feat_mask_p: float = 0.15):
    xs, srcs, dsts, etypes, bidx, ys, is_hdr = [], [], [], [], [], [], []
    offset = 0
    for i, g in enumerate(batch):
        n = g["num_nodes"]
        o = g["node_offset"]
        sem = node_emb_table[o : o + n].float()
        typ = F.one_hot(g["stmt_types"], num_classes=num_stmt_types).float()
        sf = g["struct_f"].float()
        xs.append(torch.cat([sem, typ, sf], dim=-1))
        if g["src"].numel() > 0:
            srcs.append(g["src"] + offset)
            dsts.append(g["dst"] + offset)
            etypes.append(g["etype"])
        bidx.append(torch.full((n,), i, dtype=torch.long))
        hdr = torch.zeros(n, dtype=torch.bool)
        if n > 1:
            hdr[0] = True
        is_hdr.append(hdr)
        ys.append(g["y"])
        offset += n

    x = torch.cat(xs, dim=0).to(device, non_blocking=True)
    if srcs:
        src = torch.cat(srcs, dim=0).to(device, non_blocking=True)
        dst = torch.cat(dsts, dim=0).to(device, non_blocking=True)
        etype = torch.cat(etypes, dim=0).to(device, non_blocking=True)
    else:
        src = torch.zeros(0, dtype=torch.long, device=device)
        dst = torch.zeros(0, dtype=torch.long, device=device)
        etype = torch.zeros(0, dtype=torch.long, device=device)

    if augment:
        if feat_mask_p > 0:
            x = x * (torch.rand(x.size(0), 1, device=device) >= feat_mask_p).float()
        if feat_noise_std > 0:
            x = x + torch.randn_like(x) * feat_noise_std
        if drop_edge_p > 0 and src.numel() > 0:
            keep_probs = torch.where(etype == EDGE_RELATIONS["DDG"], 1.0 - (drop_edge_p * 0.5), 1.0 - drop_edge_p)
            keep_mask = torch.rand(src.numel(), device=device) < keep_probs
            if keep_mask.any():
                src, dst, etype = src[keep_mask], dst[keep_mask], etype[keep_mask]

    batch_idx = torch.cat(bidx, dim=0).to(device, non_blocking=True)
    header_mask = torch.cat(is_hdr, dim=0).to(device, non_blocking=True)
    y = torch.tensor(ys, dtype=torch.long, device=device)
    return x, src, dst, etype, batch_idx, header_mask, y, len(batch)


# =============================================================================
# 3. WEIGHTED R-GCN WITH HEADER-MASKED SPARSE ATTENTION READOUT
# =============================================================================
class WeightedRGCNLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, num_relations: int = 4, num_bases: int = 4):
        super().__init__()
        self.num_relations = num_relations
        self.out_dim = out_dim
        self.bases = nn.Parameter(torch.empty(num_bases, in_dim, out_dim))
        self.comp = nn.Parameter(torch.empty(num_relations, num_bases))
        self.self_loop = nn.Linear(in_dim, out_dim, bias=True)
        nn.init.xavier_uniform_(self.bases)
        nn.init.xavier_uniform_(self.comp)
        nn.init.xavier_uniform_(self.self_loop.weight)
        nn.init.zeros_(self.self_loop.bias)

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
            h = F.dropout(h, p=self.dropout, training=self.training)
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

        # Entropy of attention distribution per graph (lower = sharper focus on fewer lines)
        ent_terms = -alpha * torch.log(alpha.clamp(min=1e-8)) * w_act
        attn_ent = torch.zeros(num_graphs, device=h.device, dtype=h.dtype)
        attn_ent.index_add_(0, batch_idx, ent_terms)
        return torch.cat([mean_pool, max_pool, attn_pool], dim=-1), attn_ent.mean()

    def forward(self, x, src, dst, etype, batch_idx, num_graphs, edge_weight=None, header_mask=None):
        h = self.encode_nodes(x, src, dst, etype, edge_weight=edge_weight)
        g_emb, attn_ent = self.pool(h, batch_idx, num_graphs, header_mask=header_mask)
        logits = self.classifier(g_emb)
        return logits, g_emb, h, attn_ent


# =============================================================================
# 4. EVALUATION (STANDARD + PRIMEVUL PAIRWISE P-C / P-V / P-B / P-R)
# =============================================================================
@torch.no_grad()
def evaluate_split(model, graphs, node_emb_table, num_stmt_types, device, batch_size: int = 64, threshold: float = 0.5):
    model.eval()
    all_y, all_p, prob_by_id = [], [], {}
    total_loss, total_n = 0.0, 0
    for i in range(0, len(graphs), batch_size):
        batch = graphs[i : i + batch_size]
        x, src, dst, etype, bidx, hmask, y, n_g = collate_batch(batch, node_emb_table, num_stmt_types, device, augment=False)
        logits, _, _, _ = model(x, src, dst, etype, bidx, n_g, header_mask=hmask)
        total_loss += float(F.cross_entropy(logits, y, reduction="sum").item())
        total_n += n_g
        probs = F.softmax(logits, dim=-1)[:, 1].cpu().numpy()
        y_np = y.cpu().numpy()
        all_y.append(y_np)
        all_p.append(probs)
        for g, pr in zip(batch, probs):
            prob_by_id[g["id"]] = float(pr)

    y_true = np.concatenate(all_y)
    y_prob = np.concatenate(all_p)
    y_pred = (y_prob >= threshold).astype(int)
    roc = roc_auc_score(y_true, y_prob) * 100.0 if len(set(y_true.tolist())) > 1 else 0.0
    pr_auc = average_precision_score(y_true, y_prob) * 100.0 if len(set(y_true.tolist())) > 1 else 0.0
    fpr, tpr, _ = roc_curve(y_true, y_prob) if len(set(y_true.tolist())) > 1 else (np.array([0.0]), np.array([0.0]), None)
    idx5 = np.where(fpr <= 0.05)[0]
    rec5 = float(tpr[idx5[-1]] * 100.0) if len(idx5) else 0.0
    metrics = {
        "threshold": threshold, "loss": total_loss / max(1, total_n),
        "accuracy": float(accuracy_score(y_true, y_pred) * 100.0),
        "precision": float(precision_score(y_true, y_pred, zero_division=0) * 100.0),
        "recall": float(recall_score(y_true, y_pred, zero_division=0) * 100.0),
        "f1": float(f1_score(y_true, y_pred, zero_division=0) * 100.0),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred) * 100.0),
        "roc_auc": float(roc), "pr_auc": float(pr_auc),
        "recall_at_5pct_fpr": rec5, "mcc": float(matthews_corrcoef(y_true, y_pred)),
    }
    return metrics, prob_by_id, y_true, y_prob


@torch.no_grad()
def evaluate_pairwise_primevul(model, test_prob_by_id, test_after_graphs, node_emb_table, num_stmt_types, device, batch_size=64, threshold=0.5):
    """Official PrimeVul (ICSE 2025) Pairwise Metrics: P-C, P-V, P-B, P-R."""
    model.eval()
    pc = pv = pb = pr_rev = 0
    margin_diffs = []
    for i in range(0, len(test_after_graphs), batch_size):
        batch = test_after_graphs[i : i + batch_size]
        x, src, dst, etype, bidx, hmask, _, n_g = collate_batch(batch, node_emb_table, num_stmt_types, device, augment=False)
        logits, _, _, _ = model(x, src, dst, etype, bidx, n_g, header_mask=hmask)
        probs_after = F.softmax(logits, dim=-1)[:, 1].cpu().numpy()
        for g_a, p_a in zip(batch, probs_after):
            p_b = test_prob_by_id.get(g_a["pair_of"])
            if p_b is None:
                continue
            pred_b = 1 if p_b >= threshold else 0
            pred_a = 1 if float(p_a) >= threshold else 0
            margin_diffs.append(p_b - float(p_a))
            if pred_b == 1 and pred_a == 0:
                pc += 1
            elif pred_b == 1 and pred_a == 1:
                pv += 1
            elif pred_b == 0 and pred_a == 0:
                pb += 1
            else:
                pr_rev += 1
    tot = max(1, pc + pv + pb + pr_rev)
    return {
        "total_pairs": int(pc + pv + pb + pr_rev),
        "P-C_pct": round(100.0 * pc / tot, 2),
        "P-V_pct": round(100.0 * pv / tot, 2),
        "P-B_pct": round(100.0 * pb / tot, 2),
        "P-R_pct": round(100.0 * pr_rev / tot, 2),
        "mean_prob_gap_before_minus_after": round(float(np.mean(margin_diffs)) if margin_diffs else 0.0, 4),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--joern-path", type=Path, required=True)
    parser.add_argument("--csv-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tag", default="v5.7b_joern_pairwise_frozen")
    parser.add_argument("--arch", default="rgcn", choices=["rgcn", "rgat", "ggnn"])
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--encoder", default="microsoft/unixcoder-base")
    parser.add_argument("--encode-batch-size", type=int, default=64)
    parser.add_argument("--epoch-benign-ratio", type=float, default=2.5)
    parser.add_argument("--mixup-alpha", type=float, default=2.0)
    parser.add_argument("--pairwise-weight", type=float, default=0.5, help="Weight on pairwise hard-negative CE + margin loss")
    parser.add_argument("--pairwise-margin", type=float, default=1.0, help="Margin between logit_diff(G_before) and logit_diff(G_after)")
    parser.add_argument("--pairwise-cos-weight", type=float, default=0.25, help="Weight on cosine separation between g_before and g_after")
    parser.add_argument("--attn-ent-weight", type=float, default=0.02, help="Sparsity entropy reg on readout attention")
    parser.add_argument("--mask-header-readout", action="store_true", default=True)
    parser.add_argument("--drop-edge-p", type=float, default=0.15)
    parser.add_argument("--feat-noise-std", type=float, default=0.03)
    parser.add_argument("--feat-mask-p", type=float, default=0.15)
    parser.add_argument("--max-nodes", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--num-bases", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.45)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--weight-decay", type=float, default=3e-3)
    parser.add_argument("--max-rows", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"=== {args.tag} | Pairwise (func_before, func_after) Weighted R-GCN | Device={device} ===", flush=True)

    train_items, val_items, test_items, tr_after_items, te_after_items, stats = load_joern_commit_split_with_pairs(
        args.joern_path, args.csv_path, args.seed, max_nodes=args.max_nodes, max_rows=args.max_rows
    )

    all_items = train_items + val_items + test_items + tr_after_items + te_after_items
    node_emb_table, all_offsets = encode_contextual_function_nodes(
        all_items, args.encoder, device, batch_size=args.encode_batch_size, max_len=512
    )

    c1 = len(train_items)
    c2 = c1 + len(val_items)
    c3 = c2 + len(test_items)
    c4 = c3 + len(tr_after_items)
    train_graphs = pack_graphs(train_items, all_offsets[:c1])
    val_graphs = pack_graphs(val_items, all_offsets[c1:c2])
    test_graphs = pack_graphs(test_items, all_offsets[c2:c3])
    tr_after_graphs = pack_graphs(tr_after_items, all_offsets[c3:c4])
    te_after_graphs = pack_graphs(te_after_items, all_offsets[c4:])
    tr_pair_map = {g["pair_of"]: g for g in tr_after_graphs}
    del train_items, val_items, test_items, tr_after_items, te_after_items, all_items
    gc.collect()

    train_pos_graphs = [g for g in train_graphs if g["y"] == 1]
    train_neg_graphs = [g for g in train_graphs if g["y"] == 0]

    num_stmt_types = len(STMT_TYPES)
    struct_dim = 1 + 2 * len(EDGE_RELATIONS)
    in_dim = node_emb_table.size(1) + num_stmt_types + struct_dim
    model = PairwiseWeightedRGCN(
        in_dim=in_dim, hidden_dim=args.hidden_dim, num_relations=len(EDGE_RELATIONS),
        num_bases=args.num_bases, num_layers=args.num_layers, dropout=args.dropout,
        mask_header_readout=args.mask_header_readout, arch=args.arch, num_heads=args.num_heads,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def lr_lambda(ep_idx: int):
        if args.warmup_epochs > 0 and ep_idx < args.warmup_epochs:
            return float(ep_idx + 1) / float(args.warmup_epochs)
        progress = float(ep_idx - args.warmup_epochs) / float(max(1, args.epochs - args.warmup_epochs))
        return max(0.02, 0.5 * (1.0 + np.cos(np.pi * min(1.0, progress))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    ema_model = copy.deepcopy(model).to(device)
    ema_model.eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    random.shuffle(train_neg_graphs)
    neg_per_epoch = min(len(train_neg_graphs), max(len(train_pos_graphs), int(len(train_pos_graphs) * args.epoch_benign_ratio)))
    neg_cursor = 0
    beta_dist = torch.distributions.Beta(args.mixup_alpha, args.mixup_alpha) if args.mixup_alpha > 0 else None
    history, best_score, best_epoch, best_state = [], -1.0, 0, None
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        if len(train_neg_graphs) > 0:
            end_c = neg_cursor + neg_per_epoch
            if end_c <= len(train_neg_graphs):
                ep_negs = train_neg_graphs[neg_cursor:end_c]
                neg_cursor = end_c % len(train_neg_graphs)
            else:
                ov = end_c - len(train_neg_graphs)
                tail = train_neg_graphs[neg_cursor:]
                random.shuffle(train_neg_graphs)
                ep_negs = tail + train_neg_graphs[:ov]
                neg_cursor = ov
        else:
            ep_negs = []
        ep_graphs = train_pos_graphs + ep_negs
        random.shuffle(ep_graphs)

        tr_loss, tr_pair_loss, n_seen = 0.0, 0.0, 0
        for i in range(0, len(ep_graphs), args.batch_size):
            batch = ep_graphs[i : i + args.batch_size]
            x, src, dst, etype, bidx, hmask, y, n_g = collate_batch(
                batch, node_emb_table, num_stmt_types, device,
                augment=True, drop_edge_p=args.drop_edge_p,
                feat_noise_std=args.feat_noise_std, feat_mask_p=args.feat_mask_p,
            )
            optimizer.zero_grad()
            logits, g_emb, _, attn_ent = model(x, src, dst, etype, bidx, n_g, header_mask=hmask)

            # Same-Class Manifold Mixup on positive graphs
            pos_mask = y == 1
            n_pos = int(pos_mask.sum().item())
            if beta_dist is not None and n_pos >= 2:
                g_pos = g_emb[pos_mask]
                perm = torch.randperm(n_pos, device=device)
                lam = beta_dist.sample((n_pos, 1)).to(device)
                g_syn = lam * g_pos + (1.0 - lam) * g_pos[perm]
                syn_logits = model.classifier(g_syn)
                ce_loss = F.cross_entropy(torch.cat([logits, syn_logits], dim=0), torch.cat([y, torch.ones(n_pos, dtype=torch.long, device=device)], dim=0))
            else:
                ce_loss = F.cross_entropy(logits, y)

            # Pairwise Contrastive + Hard-Negative Loss on (G_before, G_after) pairs in this batch
            pair_indices, pair_after_batch = [], []
            for bi, g in enumerate(batch):
                if g["y"] == 1 and g["id"] in tr_pair_map:
                    pair_indices.append(bi)
                    pair_after_batch.append(tr_pair_map[g["id"]])

            pair_loss = torch.tensor(0.0, device=device)
            if pair_after_batch and args.pairwise_weight > 0:
                xa, srca, dsta, etypea, bidxa, hmaska, ya, n_ga = collate_batch(
                    pair_after_batch, node_emb_table, num_stmt_types, device,
                    augment=True, drop_edge_p=args.drop_edge_p,
                    feat_noise_std=args.feat_noise_std, feat_mask_p=args.feat_mask_p,
                )
                logits_a, g_emb_a, _, _ = model(xa, srca, dsta, etypea, bidxa, n_ga, header_mask=hmaska)
                p_idx_t = torch.tensor(pair_indices, dtype=torch.long, device=device)
                logits_b = logits[p_idx_t]
                g_emb_b = g_emb[p_idx_t]

                # 1. Hard-Negative CE on patched counterpart (y=0)
                ce_after = F.cross_entropy(logits_a, ya)
                # 2. Pairwise Margin Ranking: score(G_before) - score(G_after) >= margin
                diff_b = logits_b[:, 1] - logits_b[:, 0]
                diff_a = logits_a[:, 1] - logits_a[:, 0]
                margin_loss = F.relu(args.pairwise_margin - (diff_b - diff_a)).mean()
                # 3. Cosine Separation in graph embedding space
                cos_sim = F.cosine_similarity(g_emb_b, g_emb_a, dim=-1)
                sep_loss = F.relu(cos_sim - 0.3).mean()
                pair_loss = 0.5 * ce_after + margin_loss + args.pairwise_cos_weight * sep_loss

            loss = ce_loss + args.pairwise_weight * pair_loss + args.attn_ent_weight * attn_ent
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            global_step += 1

            if args.ema_decay > 0:
                d = min(args.ema_decay, float(1 + global_step) / float(10 + global_step))
                with torch.no_grad():
                    for p_ema, p_cur in zip(ema_model.parameters(), model.parameters()):
                        p_ema.mul_(d).add_(p_cur, alpha=1.0 - d)
                    for b_ema, b_cur in zip(ema_model.buffers(), model.buffers()):
                        b_ema.copy_(b_cur)

            tr_loss += float(loss.item()) * n_g
            tr_pair_loss += float(pair_loss.item()) * n_g
            n_seen += n_g
        scheduler.step()

        eval_net = ema_model if args.ema_decay > 0 else model
        val_m, _, _, _ = evaluate_split(eval_net, val_graphs, node_emb_table, num_stmt_types, device, args.batch_size, 0.5)
        sel = 0.5 * val_m["roc_auc"] + 0.5 * val_m["pr_auc"]
        if sel > best_score:
            best_score, best_epoch = sel, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in eval_net.state_dict().items()}
        history.append({"epoch": epoch, "train_loss": tr_loss / max(1, n_seen), "pair_loss": tr_pair_loss / max(1, n_seen), "valid": val_m})
        print(
            f"Epoch {epoch:02d}/{args.epochs} | loss={tr_loss/max(1,n_seen):.4f} pair={tr_pair_loss/max(1,n_seen):.4f} val_loss={val_m['loss']:.4f} | "
            f"val_auc={val_m['roc_auc']:.2f}% val_pr={val_m['pr_auc']:.2f}% val_f1={val_m['f1']:.2f}% val_mcc={val_m['mcc']:.3f}",
            flush=True,
        )

    model.load_state_dict(best_state)
    ckpt_name = f"{args.arch}_pairwise_backbone.pt"
    torch.save({
        "model_state_dict": best_state,
        "config": {
            "version": args.tag, "arch": args.arch, "in_dim": in_dim, "hidden_dim": args.hidden_dim,
            "num_relations": len(EDGE_RELATIONS), "num_bases": args.num_bases, "num_heads": args.num_heads,
            "num_layers": args.num_layers, "dropout": args.dropout, "mask_header_readout": args.mask_header_readout,
            "pairwise_weight": args.pairwise_weight, "pairwise_margin": args.pairwise_margin,
        },
    }, args.output_dir / ckpt_name)

    val_05, _, y_val, p_val = evaluate_split(model, val_graphs, node_emb_table, num_stmt_types, device, args.batch_size, 0.5)
    test_05, test_prob_by_id, y_te, p_te = evaluate_split(model, test_graphs, node_emb_table, num_stmt_types, device, args.batch_size, 0.5)
    pairwise_m = evaluate_pairwise_primevul(model, test_prob_by_id, te_after_graphs, node_emb_table, num_stmt_types, device, args.batch_size, 0.5)

    # Save full history, test predictions, metrics, and publication plots (training_curves.png + roc_pr_curves.png)
    (args.output_dir / "training_history.json").write_text(json.dumps({"best_epoch": best_epoch, "history": history}, indent=2), encoding="utf-8")
    out_metrics = {
        "best_epoch": best_epoch, "stats": stats,
        "valid_at_0.5": val_05, "test_at_0.5": test_05, "test_pairwise_primevul": pairwise_m,
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(out_metrics, indent=2), encoding="utf-8")
    test_recs = [
        {"id": g["id"], "project": g["project"], "commit_id": g["commit_id"], "cwe": g["cwe"],
         "flaw_lines": g["flaw_lines"], "num_nodes": g["num_nodes"], "num_edges": int(g["src"].numel()),
         "target": int(g["y"]), "probability": float(test_prob_by_id[g["id"]]),
         "prediction": int(test_prob_by_id[g["id"]] >= 0.5)}
        for g in test_graphs
    ]
    (args.output_dir / "test_predictions.json").write_text(json.dumps(test_recs, indent=2), encoding="utf-8")

    # Plot 1: training_curves.png (matching v5.6 branches with Train Loss, Pair Loss, Valid CE Loss + Val Metrics)
    eps = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=150)
    axes[0].plot(eps, [h["train_loss"] for h in history], marker="o", ms=3.5, label="Total Train Loss")
    axes[0].plot(eps, [h["pair_loss"] for h in history], marker="^", ms=3.5, ls=":", label="Pairwise Loss")
    axes[0].plot(eps, [h["valid"]["loss"] for h in history], marker="s", ms=3.5, ls="--", label="Valid CE Loss")
    axes[0].axvline(best_epoch, color="gray", ls=":", lw=1.2)
    axes[0].set_title(f"BigVul Joern Line-CPG ({args.tag}) — Loss")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss"); axes[0].grid(alpha=0.3); axes[0].legend()

    axes[1].plot(eps, [h["valid"]["roc_auc"] for h in history], marker="o", ms=3.5, label="Valid ROC-AUC (%)")
    axes[1].plot(eps, [h["valid"]["pr_auc"] for h in history], marker="s", ms=3.5, ls="--", label="Valid PR-AUC (%)")
    axes[1].plot(eps, [h["valid"]["f1"] for h in history], marker="d", ms=3.5, ls=":", label="Valid F1 (%)")
    axes[1].axvline(best_epoch, color="gray", ls=":", lw=1.2)
    axes[1].set_title(f"BigVul Joern Line-CPG ({args.tag}) — Validation Metrics")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Score (%)"); axes[1].grid(alpha=0.3); axes[1].legend()
    plt.tight_layout()
    plt.savefig(args.output_dir / "training_curves.png", dpi=150)
    plt.close()

    # Plot 2: roc_pr_curves.png (exact same style as v5.6 branches)
    fpr, tpr, _ = roc_curve(y_te, p_te)
    prec_c, rec_c, _ = precision_recall_curve(y_te, p_te)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=150)
    axes[0].plot(fpr, tpr, lw=2.2, color="#2563EB", label=f"ROC-AUC = {test_05['roc_auc']/100.0:.3f}")
    axes[0].plot([0, 1], [0, 1], ls="--", color="#94A3B8")
    axes[0].set_title(f"Joern Line-CPG ({args.tag}) Test — ROC")
    axes[0].set_xlabel("FPR"); axes[0].set_ylabel("TPR"); axes[0].grid(alpha=0.3); axes[0].legend()

    axes[1].plot(rec_c, prec_c, lw=2.2, color="#DC2626", label=f"PR-AUC = {test_05['pr_auc']/100.0:.3f}")
    axes[1].set_title(f"Joern Line-CPG ({args.tag}) Test — PR")
    axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision"); axes[1].grid(alpha=0.3); axes[1].legend()
    plt.tight_layout()
    plt.savefig(args.output_dir / "roc_pr_curves.png", dpi=150)
    plt.close()

    print("\n[PAIRWISE R-GCN TEST @0.5]", json.dumps(test_05, indent=2), flush=True)
    print("[PRIMEVUL PAIRWISE METRICS]", json.dumps(pairwise_m, indent=2), flush=True)


if __name__ == "__main__":
    main()
