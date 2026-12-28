#!/usr/bin/env python3
"""
Plan B v5.6 (Backbone ONLY, NO XAI):
Official BigVul Joern Line-Level CPG (93.82% Joern coverage, 0% shortcut)
+ Strict Commit-Level Split (80/10/10) + SHA-256 Deduplication
+ 2-Chunk Sliding Window Contextual UniXcoder Pooling (100% Frozen for v5.6a, or Stage-1 2-Layer Adapt for v5.6b)
+ 3-Layer Weighted R-GCN (Mean + Max + Gated Attention) + Same-Class Manifold Mixup + Optional SupCon + EMA.
"""

import argparse
import copy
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

EDGE_RELATIONS = {
    "AST": 0,
    "CFG": 1,
    "CDG": 2,
    "DDG": 3,
}

STMT_TYPES = [
    "function_header",
    "declaration",
    "assignment_statement",
    "call_statement",
    "expression_statement",
    "if_statement",
    "else_clause",
    "for_statement",
    "while_statement",
    "do_statement",
    "switch_statement",
    "case_statement",
    "return_statement",
    "break_continue_goto",
    "other",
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
    """Return 1-indexed list of (char_start, char_end) for each physical line in original raw func_before."""
    spans = [(0, 0)]
    pos = 0
    for line in code.splitlines(keepends=True):
        spans.append((pos, pos + len(line)))
        pos += len(line)
    if len(spans) == 1:
        spans.append((0, len(code)))
    return spans


# =============================================================================
# 1. LOAD CLEAN JOERN LINE-CPG DATASET (STRICT COMMIT-LEVEL SPLIT + SHA-256 DEDUP)
# =============================================================================
def load_joern_line_cpg_commit_split(jsonl_gz_path: Path, seed: int, max_nodes: int = 200, max_rows: int = 0, csv_path: Path | None = None):
    raw_code_map = {}
    if csv_path is not None and csv_path.is_file():
        import pandas as pd
        t_c = time.time()
        print(f"Loading raw func_before from CSV for intact UniXcoder context: {csv_path}", flush=True)
        df_code = pd.read_csv(csv_path, usecols=["func_before"], low_memory=False)
        for idx, val in enumerate(df_code["func_before"].tolist()):
            if isinstance(val, str) and val.strip():
                raw_code_map[str(idx)] = val
        del df_code
        gc.collect()
        print(f"Loaded {len(raw_code_map):,} raw functions in {time.time()-t_c:.1f}s", flush=True)

    print(f"Loading clean Joern Line-CPG dataset: {jsonl_gz_path}", flush=True)
    t0 = time.time()
    records = []
    matched_raw = 0
    opener = gzip.open if str(jsonl_gz_path).endswith(".gz") else open
    with opener(jsonl_gz_path, "rt", encoding="utf-8") as f:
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
            raw_code = raw_code_map.get(rec_id)
            if raw_code is not None:
                matched_raw += 1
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

            raw_edges = obj.get("edges") or []
            edges = []
            for e in raw_edges:
                s_ln, r, d_ln = int(e[0]), int(e[1]), int(e[2])
                if s_ln in ln_to_idx and d_ln in ln_to_idx and s_ln != d_ln and 0 <= r < len(EDGE_RELATIONS):
                    edges.append((ln_to_idx[s_ln], r, ln_to_idx[d_ln]))

            cid = str(obj.get("commit_id", "")).strip()
            if not cid or cid.lower() == "nan":
                cid = f"no_commit_{rec_id}"
            code_hash = obj.get("code_hash") or hashlib.sha256(re.sub(r"\s+", " ", code.strip()).encode("utf-8", errors="ignore")).hexdigest()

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

    del raw_code_map
    gc.collect()
    print(f"Loaded {len(records):,} Joern graphs in {time.time()-t0:.1f}s (matched raw func_before: {matched_raw:,})", flush=True)

    # Strict Commit-Level Stratified Split (80/10/10)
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

    # Strict SHA-256 cross-split deduplication (protect Test & Val)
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
    removed_leak = 0
    for r in raw_train:
        h = r["code_hash"]
        if h in test_h or h in val_h:
            removed_leak += 1
            continue
        if h not in train_h:
            train_h.add(h)
            clean_train.append(r)

    all_clean = clean_train + clean_val + clean_test
    rel_counts = defaultdict(int)
    for r in all_clean:
        for _, rel, _ in r["cpg"]["edges"]:
            rel_counts[rel] += 1
    inv_rel = {v: k for k, v in EDGE_RELATIONS.items()}

    stats = {
        "raw_total": len(records),
        "commit_counts": {"vul_commits": len(vul_commits), "ben_commits": len(ben_commits)},
        "removed_train_leakage": removed_leak,
        "clean_counts": {
            "train": len(clean_train), "train_pos": sum(x["label"] for x in clean_train),
            "val": len(clean_val), "val_pos": sum(x["label"] for x in clean_val),
            "test": len(clean_test), "test_pos": sum(x["label"] for x in clean_test),
            "test_pos_with_flaw_lines": sum(1 for x in clean_test if x["label"] == 1 and bool(x["flaw_lines"])),
            "joern_rate_pct": round(100.0 * sum(1 for x in all_clean if x["parser_source"] == "joern") / max(1, len(all_clean)), 2),
        },
        "edge_counts": {inv_rel[k]: int(v) for k, v in sorted(rel_counts.items())},
        "avg_nodes": float(np.mean([len(x["cpg"]["stmt_texts"]) for x in all_clean])),
        "avg_edges": float(np.mean([len(x["cpg"]["edges"]) for x in all_clean])),
    }
    print("Joern BigVul commit-split stats:", json.dumps(stats), flush=True)
    return clean_train, clean_val, clean_test, stats


# =============================================================================
# 2. OPTIONAL STAGE-1 ADAPTATION + STAGE-2 FROZEN 2-CHUNK CONTEXTUAL POOLING
# =============================================================================
class _Stage1Adapter(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(encoder.config.hidden_size, 2))

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return self.head(pooled)


def adapt_encoder_stage1(
    train_items, model_name: str, device: torch.device, out_dir: Path,
    epochs: int = 0, batch_size: int = 32, unfreeze_layers: int = 2,
    benign_ratio: float = 2.0, lr_enc: float = 3e-5, lr_head: float = 3e-4, max_len: int = 512, seed: int = 1000,
):
    from transformers import AutoModel, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    encoder = AutoModel.from_pretrained(model_name).to(device)
    if epochs <= 0 or unfreeze_layers <= 0:
        encoder.eval()
        for p in encoder.parameters():
            p.requires_grad_(False)
        return encoder, tokenizer

    for p in encoder.parameters():
        p.requires_grad_(False)
    layers = encoder.encoder.layer
    start_layer = max(0, len(layers) - unfreeze_layers)
    for li in range(start_layer, len(layers)):
        for p in layers[li].parameters():
            p.requires_grad_(True)
    if hasattr(encoder, "pooler") and encoder.pooler is not None:
        for p in encoder.pooler.parameters():
            p.requires_grad_(False)

    adapter = _Stage1Adapter(encoder).to(device)
    n_gpus = torch.cuda.device_count() if device.type == "cuda" else 0
    if n_gpus > 1:
        adapter_run = nn.DataParallel(adapter)
        eff_bs = batch_size * n_gpus
    else:
        adapter_run = adapter
        eff_bs = batch_size

    enc_params = [p for p in adapter.encoder.parameters() if p.requires_grad]
    head_params = list(adapter.head.parameters())
    opt = torch.optim.AdamW(
        [{"params": enc_params, "lr": lr_enc}, {"params": head_params, "lr": lr_head}],
        weight_decay=0.01,
    )
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    pos_items = [x for x in train_items if x["label"] == 1]
    neg_items = [x for x in train_items if x["label"] == 0]
    rng = random.Random(seed)
    rng.shuffle(neg_items)
    neg_per_ep = min(len(neg_items), max(len(pos_items), int(len(pos_items) * benign_ratio)))
    neg_cur = 0
    total_steps = epochs * max(1, (len(pos_items) + neg_per_ep + eff_bs - 1) // eff_bs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)

    print(
        f"[Stage-1 Adaptation] Unfreezing last {unfreeze_layers} layers ({sum(p.numel() for p in enc_params):,} params) | "
        f"epochs={epochs} | per ep: {len(pos_items)} pos + {neg_per_ep} neg",
        flush=True,
    )
    t0 = time.time()
    for ep in range(1, epochs + 1):
        adapter_run.train()
        end_c = neg_cur + neg_per_ep
        if end_c <= len(neg_items):
            ep_negs = neg_items[neg_cur:end_c]
            neg_cur = end_c % len(neg_items)
        else:
            ov = end_c - len(neg_items)
            tail = neg_items[neg_cur:]
            rng.shuffle(neg_items)
            ep_negs = tail + neg_items[:ov]
            neg_cur = ov
        ep_data = pos_items + ep_negs
        rng.shuffle(ep_data)

        ep_loss, ep_n = 0.0, 0
        for i in range(0, len(ep_data), eff_bs):
            chunk = ep_data[i : i + eff_bs]
            enc = tokenizer([x["code"] for x in chunk], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
            input_ids = enc["input_ids"].to(device, non_blocking=True)
            attn_mask = enc["attention_mask"].to(device, non_blocking=True)
            y = torch.tensor([x["label"] for x in chunk], dtype=torch.long, device=device)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = adapter_run(input_ids, attn_mask)
                loss = F.cross_entropy(logits, y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(enc_params + head_params, 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            ep_loss += loss.item() * len(chunk)
            ep_n += len(chunk)
        print(f"  [Stage-1] Epoch {ep}/{epochs} | train_ce={ep_loss/max(1,ep_n):.4f} | elapsed={time.time()-t0:.1f}s", flush=True)

    adapted_state = {f"encoder.layer.{li}": layers[li].state_dict() for li in range(start_layer, len(layers))}
    torch.save({"model_name": model_name, "start_layer": start_layer, "layers_state": adapted_state}, out_dir / "stage1_adapted_last2.pt")
    del adapter_run, adapter, opt, scaler, sched
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad_(False)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return encoder, tokenizer


@torch.no_grad()
def encode_contextual_function_nodes(
    all_items, model_name: str, device: torch.device,
    batch_size: int = 64, max_len: int = 512, preloaded_encoder=None, preloaded_tokenizer=None,
):
    num_funcs = len(all_items)
    offsets = np.zeros(num_funcs, dtype=np.int64)
    total_nodes = 0
    for i, item in enumerate(all_items):
        offsets[i] = total_nodes
        total_nodes += len(item["cpg"]["stmt_texts"])

    if model_name == "hash_debug":
        emb_dim = 64
        node_embs = np.zeros((total_nodes, emb_dim), dtype=np.float16)
        for i, item in enumerate(all_items):
            func_v = np.zeros(emb_dim, dtype=np.float32)
            for tok in re.findall(r"[A-Za-z_0-9]+", item["code"]):
                func_v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % emb_dim] += 1.0
            fn_norm = np.linalg.norm(func_v)
            if fn_norm > 0:
                func_v /= fn_norm
            base = offsets[i]
            for j, s in enumerate(item["cpg"]["stmt_texts"]):
                v = func_v * 0.3
                for tok in re.findall(r"[A-Za-z_0-9]+", s):
                    v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % emb_dim] += 1.0
                nv = np.linalg.norm(v)
                if nv > 0:
                    v /= nv
                node_embs[base + j] = v.astype(np.float16)
        return torch.from_numpy(node_embs), offsets

    from transformers import AutoModel, AutoTokenizer
    print(f"2-Chunk Contextual encoding: {num_funcs:,} funcs, {total_nodes:,} nodes with {model_name}...", flush=True)
    tokenizer = preloaded_tokenizer if preloaded_tokenizer is not None else AutoTokenizer.from_pretrained(model_name, use_fast=True)
    encoder = preloaded_encoder if preloaded_encoder is not None else AutoModel.from_pretrained(model_name).to(device)
    encoder.eval()
    emb_dim = encoder.config.hidden_size
    n_gpus = torch.cuda.device_count() if device.type == "cuda" else 0
    if n_gpus > 1:
        print(f"Using DataParallel across {n_gpus} GPUs!", flush=True)
        encoder = nn.DataParallel(encoder)
        eff_bs = batch_size * n_gpus
    else:
        eff_bs = batch_size

    node_embs = np.zeros((total_nodes, emb_dim), dtype=np.float16)
    node_covered = np.zeros(total_nodes, dtype=np.bool_)
    order = sorted(range(num_funcs), key=lambda idx: len(all_items[idx]["code"]))
    use_amp = device.type == "cuda"
    t0 = time.time()
    overflow_jobs = []

    def run_encode_pass(job_list, pass_name: str):
        nonlocal node_embs, node_covered
        n_jobs = len(job_list)
        if n_jobs == 0:
            return
        t_p = time.time()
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

                any_uncovered_after = False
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
                                any_uncovered_after = True

                if s_off == 0 and any_uncovered_after and max_cov_char < len(all_items[func_idx]["code"]):
                    next_off = max(0, max_cov_char - 256)
                    if next_off > 0:
                        overflow_jobs.append((func_idx, next_off))

            step = b_start // eff_bs + 1
            if step % 200 == 0 or (b_start + eff_bs) >= n_jobs:
                done = min(b_start + eff_bs, n_jobs)
                print(f"  [{pass_name}] {done:,}/{n_jobs:,} ({done/max(1e-3, time.time()-t_p):.1f} funcs/s, {time.time()-t_p:.1f}s)", flush=True)

    run_encode_pass([(idx, 0) for idx in order], "Chunk-1")
    cov1 = 100.0 * int(node_covered.sum()) / max(1, total_nodes)
    print(f"After Chunk-1: direct token-span coverage={cov1:.1f}% | Chunk-2 queued={len(overflow_jobs):,}", flush=True)
    if overflow_jobs:
        overflow_jobs.sort(key=lambda pair: len(all_items[pair[0]]["code"]) - pair[1])
        run_encode_pass(overflow_jobs, "Chunk-2")
    cov2 = 100.0 * int(node_covered.sum()) / max(1, total_nodes)
    print(f"2-Chunk encoding done in {time.time()-t0:.1f}s | shape={node_embs.shape} | coverage={cov2:.1f}%", flush=True)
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
            "id": item["id"], "project": item["project"], "commit_id": item["commit_id"],
            "cwe": item["cwe"], "flaw_lines": item["flaw_lines"], "line_numbers": lines,
            "parser_source": item["parser_source"],
            "node_offset": int(off), "num_nodes": n,
            "stmt_types": s_types, "struct_f": struct_f,
            "src": src, "etype": etype, "dst": dst,
            "y": item["label"],
        })
    return packed


def collate_batch(
    batch, node_emb_table, num_stmt_types, device,
    augment: bool = False, drop_edge_p: float = 0.15, feat_noise_std: float = 0.03, feat_mask_p: float = 0.15,
):
    xs, srcs, dsts, etypes, bidx, ys = [], [], [], [], [], []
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
    y = torch.tensor(ys, dtype=torch.long, device=device)
    return x, src, dst, etype, batch_idx, y, len(batch)


# =============================================================================
# 3. WEIGHTED R-GCN BACKBONE (100% GRAPHXAI-COMPATIBLE)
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
    """Vectorized Relational GATv2 layer (Brody et al., ICLR 2022 + relation-aware attention)
    with full continuous edge_weight support for Grad-CAM, DeepLIFT, GNNExplainer, and PGExplainer.
    """
    def __init__(self, in_dim: int, out_dim: int, num_relations: int = 4, num_heads: int = 4, attn_dropout: float = 0.2):
        super().__init__()
        assert out_dim % num_heads == 0, f"out_dim ({out_dim}) must be divisible by num_heads ({num_heads})"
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

        # GATv2 dynamic relation-conditioned attention logits: (E, H)
        e_feat = F.leaky_relu(h_s[src] + h_d[dst] + r_e, negative_slope=0.2)
        logits = (e_feat * self.attn_vec[etype]).sum(dim=-1)

        # Numerically stable softmax grouped by destination node (dst)
        max_l = torch.full((num_nodes, self.num_heads), -1e9, device=x.device, dtype=x.dtype)
        max_l.scatter_reduce_(0, dst.unsqueeze(-1).expand_as(logits), logits, reduce="amax", include_self=True)
        exp_l = torch.exp((logits - max_l[dst]).clamp(min=-20.0, max=20.0))
        if edge_weight is not None:
            exp_l = exp_l * edge_weight.unsqueeze(-1)
        denom = torch.zeros(num_nodes, self.num_heads, device=x.device, dtype=x.dtype)
        denom.index_add_(0, dst, exp_l)
        alpha = exp_l / denom[dst].clamp(min=1e-8)
        if self.training and self.attn_dropout > 0:
            alpha = F.dropout(alpha, p=self.attn_dropout, training=True)

        msg = (h_s[src] + r_e) * alpha.unsqueeze(-1)  # (E, H, D_h)
        agg = torch.zeros(num_nodes, self.num_heads, self.head_dim, device=x.device, dtype=x.dtype)
        agg.index_add_(0, dst, msg)
        return out_self + self.out_proj(agg.reshape(num_nodes, self.out_dim))


class WeightedGGNNPropagator(nn.Module):
    """Multi-Relational Gated Graph Neural Network (Li et al., ICLR 2016 / Devign / ReVeal)
    with shared per-relation message transforms + GRUCell gating and continuous edge_weight support.
    """
    def __init__(self, hidden_dim: int, num_relations: int = 4, num_steps: int = 3, dropout: float = 0.45):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_relations = num_relations
        self.num_steps = num_steps
        self.dropout = dropout
        self.rel_linears = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim, bias=True) for _ in range(num_relations)])
        self.gru = nn.GRUCell(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        for lin in self.rel_linears:
            nn.init.xavier_uniform_(lin.weight)
            nn.init.zeros_(lin.bias)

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


class WeightedRGCNBackbone(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 256, num_relations: int = 4, num_bases: int = 4, num_layers: int = 3, dropout: float = 0.45, arch: str = "rgcn", num_heads: int = 4):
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
            h = F.dropout(h, p=self.dropout, training=self.training)
        return h

    def pool(self, h, batch_idx, num_graphs):
        mean_pool = torch.zeros(num_graphs, h.size(1), device=h.device, dtype=h.dtype)
        counts = torch.zeros(num_graphs, device=h.device, dtype=h.dtype)
        mean_pool.index_add_(0, batch_idx, h)
        counts.index_add_(0, batch_idx, torch.ones(h.size(0), device=h.device, dtype=h.dtype))
        mean_pool = mean_pool / counts.clamp(min=1.0).unsqueeze(-1)

        max_pool = torch.full((num_graphs, h.size(1)), -1e9, device=h.device, dtype=h.dtype)
        max_pool.scatter_reduce_(0, batch_idx.unsqueeze(-1).expand_as(h), h, reduce="amax", include_self=True)

        raw_scores = self.attn_gate(h).squeeze(-1)
        max_s = torch.full((num_graphs,), -1e9, device=h.device, dtype=h.dtype)
        max_s.scatter_reduce_(0, batch_idx, raw_scores, reduce="amax", include_self=True)
        exp_s = torch.exp((raw_scores - max_s[batch_idx]).clamp(min=-20.0, max=20.0))
        sum_exp = torch.zeros(num_graphs, device=h.device, dtype=h.dtype)
        sum_exp.index_add_(0, batch_idx, exp_s)
        alpha = exp_s / sum_exp[batch_idx].clamp(min=1e-8)
        attn_pool = torch.zeros(num_graphs, h.size(1), device=h.device, dtype=h.dtype)
        attn_pool.index_add_(0, batch_idx, h * alpha.unsqueeze(-1))
        return torch.cat([mean_pool, max_pool, attn_pool], dim=-1)

    def forward(self, x, src, dst, etype, batch_idx, num_graphs, edge_weight=None):
        h = self.encode_nodes(x, src, dst, etype, edge_weight=edge_weight)
        g_emb = self.pool(h, batch_idx, num_graphs)
        return self.classifier(g_emb), g_emb, h


def supcon_loss(g_emb: torch.Tensor, labels: torch.Tensor, temperature: float = 0.10) -> torch.Tensor:
    n = g_emb.size(0)
    if n < 3:
        return g_emb.new_tensor(0.0)
    z = F.normalize(g_emb, dim=-1)
    sim = torch.matmul(z, z.t()) / temperature
    sim_max, _ = sim.max(dim=1, keepdim=True)
    logits = sim - sim_max.detach()
    eye = torch.eye(n, device=g_emb.device, dtype=torch.bool)
    pos_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)) & (~eye)
    exp_logits = torch.exp(logits) * (~eye).float()
    log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True).clamp(min=1e-8))
    pos_cnt = pos_mask.sum(dim=1)
    valid = pos_cnt > 0
    if not valid.any():
        return g_emb.new_tensor(0.0)
    return -((pos_mask.float() * log_prob).sum(dim=1)[valid] / pos_cnt[valid].float()).mean()


def find_best_f1_threshold(y_true, y_prob):
    prec, rec, thresh = precision_recall_curve(y_true, y_prob)
    if len(thresh) == 0:
        return 0.5
    f1s = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-8)
    return float(thresh[int(np.argmax(f1s))])


def recall_at_fpr(y_true, y_prob, target_fpr=0.05):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    valid = np.where(fpr <= target_fpr)[0]
    return float(tpr[valid[-1]] * 100.0) if len(valid) > 0 else 0.0


@torch.no_grad()
def evaluate_split(model, samples, node_emb_table, num_stmt_types, device, batch_size=64, threshold=0.5):
    model.eval()
    probs, targets, records = [], [], []
    total_loss, total_n = 0.0, 0
    for i in range(0, len(samples), batch_size):
        batch = samples[i : i + batch_size]
        x, src, dst, etype, bidx, y, n_g = collate_batch(batch, node_emb_table, num_stmt_types, device, augment=False)
        logits, _, _ = model(x, src, dst, etype, bidx, n_g)
        total_loss += F.cross_entropy(logits, y).item() * n_g
        total_n += n_g
        p = F.softmax(logits, dim=-1)[:, 1].cpu().numpy()
        probs.extend(p.tolist())
        targets.extend(y.cpu().numpy().tolist())
        for g, pi in zip(batch, p):
            records.append({
                "id": g["id"], "project": g["project"], "commit_id": g["commit_id"],
                "cwe": g["cwe"], "flaw_lines": g["flaw_lines"], "parser_source": g["parser_source"],
                "num_nodes": int(g["num_nodes"]), "num_edges": int(g["src"].numel()),
                "target": int(g["y"]), "probability": float(pi), "prediction": int(pi >= threshold),
            })
    y_true, y_prob = np.array(targets), np.array(probs)
    y_pred = (y_prob >= threshold).astype(int)
    has_both = len(set(targets)) > 1
    metrics = {
        "threshold": float(threshold),
        "loss": total_loss / max(1, total_n),
        "accuracy": float(accuracy_score(y_true, y_pred) * 100.0),
        "precision": float(precision_score(y_true, y_pred, zero_division=0) * 100.0),
        "recall": float(recall_score(y_true, y_pred, zero_division=0) * 100.0),
        "f1": float(f1_score(y_true, y_pred, zero_division=0) * 100.0),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred) * 100.0) if has_both else 50.0,
        "roc_auc": float(roc_auc_score(y_true, y_prob) * 100.0) if has_both else 50.0,
        "pr_auc": float(average_precision_score(y_true, y_prob) * 100.0) if has_both else 0.0,
        "recall_at_5pct_fpr": recall_at_fpr(y_true, y_prob, 0.05) if has_both else 0.0,
        "mcc": float(matthews_corrcoef(y_true, y_pred)) if has_both else 0.0,
        "samples": int(total_n), "positives": int(y_true.sum()),
    }
    return metrics, records, y_true, y_prob


def save_plots(history, y_true_te, y_prob_te, out_dir: Path, tag: str):
    ep = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    axes[0].plot(ep, [h["train_loss"] for h in history], "-o", ms=4, label="Train Loss")
    axes[0].plot(ep, [h["valid"]["loss"] for h in history], "--s", ms=4, label="Valid CE Loss")
    axes[0].set_title(f"BigVul Joern Line-CPG ({tag}) — Loss")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss"); axes[0].legend()
    axes[1].plot(ep, [h["valid"]["roc_auc"] for h in history], "-o", ms=4, label="Valid ROC-AUC (%)")
    axes[1].plot(ep, [h["valid"]["pr_auc"] for h in history], "--s", ms=4, label="Valid PR-AUC (%)")
    axes[1].plot(ep, [h["valid"]["f1"] for h in history], ":d", ms=4, label="Valid F1 (%)")
    axes[1].set_title(f"BigVul Joern Line-CPG ({tag}) — Validation")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Score (%)"); axes[1].legend()
    fig.tight_layout(); fig.savefig(out_dir / "training_curves.png", dpi=160); plt.close(fig)

    if len(set(y_true_te.tolist())) > 1:
        fpr, tpr, _ = roc_curve(y_true_te, y_prob_te)
        prec, rec, _ = precision_recall_curve(y_true_te, y_prob_te)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
        axes[0].plot(fpr, tpr, lw=2, color="#2563EB", label=f"ROC-AUC = {roc_auc_score(y_true_te, y_prob_te):.3f}")
        axes[0].plot([0, 1], [0, 1], "--", color="#9CA3AF")
        axes[0].set_title(f"Joern Line-CPG ({tag}) Test — ROC"); axes[0].set_xlabel("FPR"); axes[0].set_ylabel("TPR"); axes[0].legend()
        axes[1].plot(rec, prec, lw=2, color="#DC2626", label=f"PR-AUC = {average_precision_score(y_true_te, y_prob_te):.3f}")
        axes[1].set_title(f"Joern Line-CPG ({tag}) Test — PR"); axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision"); axes[1].legend()
        fig.tight_layout(); fig.savefig(out_dir / "roc_pr_curves.png", dpi=160); plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--joern-path", type=Path, required=True)
    parser.add_argument("--csv-path", type=Path, default=None, help="Optional MSR_data_cleaned.csv for original raw func_before context")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tag", default="v5.6a_joern_frozen")
    parser.add_argument("--encoder", default="microsoft/unixcoder-base")
    parser.add_argument("--stage1-epochs", type=int, default=0, help="0 = v5.6a (100% Frozen); 2 = v5.6b (2-Stage Adapt)")
    parser.add_argument("--stage1-unfreeze-layers", type=int, default=2)
    parser.add_argument("--stage1-batch-size", type=int, default=32)
    parser.add_argument("--stage1-lr-enc", type=float, default=3e-5)
    parser.add_argument("--supcon-weight", type=float, default=0.0, help="0.0 for v5.6a; 0.15 for v5.6b")
    parser.add_argument("--supcon-temp", type=float, default=0.10)
    parser.add_argument("--encode-batch-size", type=int, default=64)
    parser.add_argument("--epoch-benign-ratio", type=float, default=2.5)
    parser.add_argument("--mixup-alpha", type=float, default=2.0)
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
    parser.add_argument("--arch", default="rgcn", choices=["rgcn", "rgat", "ggnn"], help="GNN backbone: rgcn, rgat, or ggnn")
    parser.add_argument("--num-heads", type=int, default=4, help="Attention heads for --arch rgat")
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
    print(f"Plan B {args.tag} (Joern Line-CPG + 2-Chunk Pool + Attn-RGCN + Mixup + EMA) | Device={device}", flush=True)

    train_items, val_items, test_items, stats = load_joern_line_cpg_commit_split(
        args.joern_path, args.seed, max_nodes=args.max_nodes, max_rows=args.max_rows, csv_path=args.csv_path
    )
    stats["tag"] = args.tag
    stats["stage1_epochs"] = args.stage1_epochs
    stats["supcon_weight"] = args.supcon_weight

    pre_enc, pre_tok = None, None
    if args.encoder != "hash_debug" and args.stage1_epochs > 0:
        pre_enc, pre_tok = adapt_encoder_stage1(
            train_items, args.encoder, device, args.output_dir,
            epochs=args.stage1_epochs, batch_size=args.stage1_batch_size,
            unfreeze_layers=args.stage1_unfreeze_layers, benign_ratio=2.0,
            lr_enc=args.stage1_lr_enc, max_len=512, seed=args.seed,
        )

    all_items = train_items + val_items + test_items
    node_emb_table, all_offsets = encode_contextual_function_nodes(
        all_items, args.encoder, device, batch_size=args.encode_batch_size,
        max_len=512, preloaded_encoder=pre_enc, preloaded_tokenizer=pre_tok,
    )
    del pre_enc, pre_tok
    gc.collect()

    n_tr, n_va = len(train_items), len(val_items)
    train_graphs = pack_graphs(train_items, all_offsets[:n_tr])
    val_graphs = pack_graphs(val_items, all_offsets[n_tr : n_tr + n_va])
    test_graphs = pack_graphs(test_items, all_offsets[n_tr + n_va :])
    del train_items, val_items, test_items, all_items
    gc.collect()

    train_pos_graphs = [g for g in train_graphs if g["y"] == 1]
    train_neg_graphs = [g for g in train_graphs if g["y"] == 0]

    num_stmt_types = len(STMT_TYPES)
    struct_dim = 1 + 2 * len(EDGE_RELATIONS)
    in_dim = node_emb_table.size(1) + num_stmt_types + struct_dim
    model = WeightedRGCNBackbone(
        in_dim=in_dim, hidden_dim=args.hidden_dim, num_relations=len(EDGE_RELATIONS),
        num_bases=args.num_bases, num_layers=args.num_layers, dropout=args.dropout,
        arch=args.arch, num_heads=args.num_heads,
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
    print(
        f"Training {args.tag} | in_dim={in_dim} | stage1_ep={args.stage1_epochs} | supcon_w={args.supcon_weight} | "
        f"Per ep: {len(train_pos_graphs)} pos (+1x mixup) + {neg_per_epoch}/{len(train_neg_graphs)} rotating neg",
        flush=True,
    )

    history, best_score, best_epoch, best_state = [], -1.0, 0, None
    beta_dist = torch.distributions.Beta(args.mixup_alpha, args.mixup_alpha) if args.mixup_alpha > 0 else None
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

        tr_loss, n_seen = 0.0, 0
        for i in range(0, len(ep_graphs), args.batch_size):
            batch = ep_graphs[i : i + args.batch_size]
            x, src, dst, etype, bidx, y, n_g = collate_batch(
                batch, node_emb_table, num_stmt_types, device,
                augment=True, drop_edge_p=args.drop_edge_p,
                feat_noise_std=args.feat_noise_std, feat_mask_p=args.feat_mask_p,
            )
            optimizer.zero_grad()
            logits, g_emb, _ = model(x, src, dst, etype, bidx, n_g)

            pos_mask = y == 1
            n_pos = int(pos_mask.sum().item())
            if beta_dist is not None and n_pos >= 2:
                g_pos = g_emb[pos_mask]
                perm = torch.randperm(n_pos, device=device)
                lam = beta_dist.sample((n_pos, 1)).to(device)
                g_syn = lam * g_pos + (1.0 - lam) * g_pos[perm]
                syn_logits = model.classifier(g_syn)
                syn_y = torch.ones(n_pos, dtype=torch.long, device=device)
                all_logits = torch.cat([logits, syn_logits], dim=0)
                all_y = torch.cat([y, syn_y], dim=0)
                ce_loss = F.cross_entropy(all_logits, all_y)
                all_g = torch.cat([g_emb, g_syn], dim=0)
            else:
                ce_loss = F.cross_entropy(logits, y)
                all_g, all_y = g_emb, y

            loss = ce_loss + args.supcon_weight * supcon_loss(all_g, all_y, temperature=args.supcon_temp) if args.supcon_weight > 0 else ce_loss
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

            tr_loss += loss.item() * n_g
            n_seen += n_g
        scheduler.step()

        eval_net = ema_model if args.ema_decay > 0 else model
        val_m, _, _, _ = evaluate_split(eval_net, val_graphs, node_emb_table, num_stmt_types, device, args.batch_size, 0.5)
        sel = 0.5 * val_m["roc_auc"] + 0.5 * val_m["pr_auc"]
        if sel > best_score:
            best_score, best_epoch = sel, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in eval_net.state_dict().items()}
        history.append({"epoch": epoch, "train_loss": tr_loss / max(1, n_seen), "valid": val_m})
        print(
            f"Epoch {epoch:02d}/{args.epochs} | lr={optimizer.param_groups[0]['lr']:.2e} | train_loss={tr_loss/max(1,n_seen):.4f} | "
            f"val_auc={val_m['roc_auc']:.2f}% val_pr_auc={val_m['pr_auc']:.2f}% val_f1={val_m['f1']:.2f}% val_mcc={val_m['mcc']:.3f}",
            flush=True,
        )

    model.load_state_dict(best_state)
    torch.save({
        "model_state_dict": best_state,
        "config": {
            "version": args.tag, "graph_source": "joern_line_cpg", "arch": args.arch, "num_heads": args.num_heads,
            "in_dim": in_dim, "hidden_dim": args.hidden_dim, "num_relations": len(EDGE_RELATIONS),
            "num_bases": args.num_bases, "num_layers": args.num_layers, "dropout": args.dropout,
            "encoder": args.encoder, "edge_relations": EDGE_RELATIONS, "stmt_types": STMT_TYPES,
            "struct_dim": struct_dim, "stage1_epochs": args.stage1_epochs, "supcon_weight": args.supcon_weight,
        },
    }, args.output_dir / "rgcn_joern_backbone.pt")

    val_05, _, y_val, p_val = evaluate_split(model, val_graphs, node_emb_table, num_stmt_types, device, args.batch_size, 0.5)
    opt_th = find_best_f1_threshold(y_val, p_val) if len(set(y_val.tolist())) > 1 else 0.5
    val_opt, val_recs, _, _ = evaluate_split(model, val_graphs, node_emb_table, num_stmt_types, device, args.batch_size, opt_th)
    test_05, _, _, _ = evaluate_split(model, test_graphs, node_emb_table, num_stmt_types, device, args.batch_size, 0.5)
    test_opt, test_recs, y_te, p_te = evaluate_split(model, test_graphs, node_emb_table, num_stmt_types, device, args.batch_size, opt_th)

    (args.output_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    (args.output_dir / "training_history.json").write_text(json.dumps({"best_epoch": best_epoch, "history": history}, indent=2), encoding="utf-8")
    (args.output_dir / "metrics.json").write_text(json.dumps({
        "best_epoch": best_epoch, "optimal_val_threshold": opt_th,
        "valid_at_0.5": val_05, "valid_at_opt": val_opt, "test_at_0.5": test_05, "test_at_opt": test_opt,
    }, indent=2), encoding="utf-8")
    (args.output_dir / "valid_predictions.json").write_text(json.dumps(val_recs, indent=2), encoding="utf-8")
    (args.output_dir / "test_predictions.json").write_text(json.dumps(test_recs, indent=2), encoding="utf-8")
    save_plots(history, y_te, p_te, args.output_dir, args.tag)

    print(
        f"\n[JOERN {args.tag} TEST @0.5] ROC-AUC={test_05['roc_auc']:.2f}% | PR-AUC={test_05['pr_auc']:.2f}% | "
        f"F1={test_05['f1']:.2f}% | MCC={test_05['mcc']:.3f} | Recall@5%FPR={test_05['recall_at_5pct_fpr']:.2f}%",
        flush=True,
    )
    print(
        f"[JOERN {args.tag} TEST @opt={opt_th:.3f}] F1={test_opt['f1']:.2f}% | "
        f"Prec={test_opt['precision']:.2f}% | Rec={test_opt['recall']:.2f}% | MCC={test_opt['mcc']:.3f}",
        flush=True,
    )
    print("ALL DONE! Results saved to", args.output_dir, flush=True)


if __name__ == "__main__":
    main()
