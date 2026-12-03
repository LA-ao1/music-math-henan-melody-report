"""Supplementary quantitative experiments for the course research paper.

Runs strictly without modifying existing Stage 5 artifacts (`results/stage5/`)
or `evaluate.py`. Saves all reproducible arrays, JSON summaries, and 4 figures
under `results/paper_supplements/`:
    1. Scaling laws & prior verification (3 seeds, per-sample mask bins,
       surviving vs resampled contour decomposition, REST-free sounding contour,
       zero-parameter JS ~ gamma^2 test with split-half noise floor, train vs
       test vs t=50 pitch distributions, token-category match decomposition).
    2. Rhythmic syntax pathology & sampler ablation at t=50 (2x2 factorial:
       order {random, confidence} x quota {bernoulli, deterministic_quota},
       plus time-remapped extended schedules T'=64, 128 and temperature sweep,
       pre-registered collapse census across all t, and henan:842 step-by-step
       unmasking trajectory diagnostics).
    3. Paired structured inpainting (bars 3-6 = 32 steps masked vs exact 32-step
       random masking) with Wilcoxon signed-rank test and motif borrowing rate.
    4. Pitch-class bigram transition TV distance, Bar-8 cadence distribution,
       and debiased motif repetition rate (>=2 pitch onsets per 4-gram).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from melody_diffusion.codec import (
    HOLD_ID,
    MASK_ID,
    PENTATONIC_MOD12,
    REST_ID,
    SEQ_LEN,
    STEPS_PER_BAR,
    compute_sequence_metrics,
    token_to_midi,
)
from melody_diffusion.diffusion import MaskedDiffusion
from melody_diffusion.evaluate import (
    contour_correlation,
    extract_pitch_contour_track,
    js_divergence,
    pitch_class_histogram,
)
from melody_diffusion.model import MelodyTransformerDenoiser
from melody_diffusion.prepare_henan import seq_to_readable_jianpu

plt.rcParams["font.sans-serif"] = [
    "Noto Sans CJK SC",
    "Microsoft YaHei",
    "SimHei",
    "PingFang SC",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False

PC_LABELS = ["C(1)", "#C", "D(2)", "bE", "E(3)", "F(4)", "#F", "G(5)", "#G", "A(6)", "bB", "B(7)"]
SEEDS = [2026, 2027, 2028]
STEPS_GRID = [5, 15, 25, 35, 45, 50]


def wilcoxon_signed_rank(x: np.ndarray, y: np.ndarray) -> dict:
    """Two-sided paired Wilcoxon signed-rank test (normal approximation with tie handling)."""
    diff = np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    nonzero = diff[np.abs(diff) > 1e-12]
    n = len(nonzero)
    if n == 0:
        return {"n": 0, "w_plus": 0.0, "z": 0.0, "p_value": 1.0, "mean_diff": 0.0}
    abs_d = np.abs(nonzero)
    order = np.argsort(abs_d)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    tie_corr = 0.0
    while i < n:
        j = i
        while j + 1 < n and abs(abs_d[order[j + 1]] - abs_d[order[i]]) <= 1e-12:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        t_cnt = j - i + 1
        if t_cnt > 1:
            tie_corr += t_cnt * (t_cnt * t_cnt - 1)
        i = j + 1

    w_plus = float(ranks[nonzero > 0].sum())
    mean_w = n * (n + 1) / 4.0
    var_w = (n * (n + 1) * (2 * n + 1) - 0.5 * tie_corr) / 24.0
    if var_w <= 1e-12:
        return {"n": n, "w_plus": w_plus, "z": 0.0, "p_value": 1.0, "mean_diff": float(diff.mean())}
    z = (w_plus - mean_w) / math.sqrt(var_w)
    p_val = math.erfc(abs(z) / math.sqrt(2.0))
    return {
        "n": int(n),
        "w_plus": round(w_plus, 2),
        "z": round(z, 3),
        "p_value": float(p_val),
        "mean_diff": round(float(diff.mean()), 4),
        "median_diff": round(float(np.median(diff)), 4),
    }


def extract_sounding_pitch_array(seq: Sequence[int]) -> np.ndarray:
    """Return length-64 float array with NaN on REST/MASK/orphan-HOLD (no cross-REST interpolation)."""
    arr = np.full(len(seq), np.nan, dtype=np.float64)
    active = np.nan
    for i, tok in enumerate(seq):
        tok = int(tok)
        if 2 <= tok < MASK_ID:
            active = float(token_to_midi(tok))
            arr[i] = active
        elif tok == HOLD_ID and not np.isnan(active):
            arr[i] = active
        else:
            active = np.nan
    return arr


def sounding_contour_corr(seq_a: Sequence[int], seq_b: Sequence[int]) -> float:
    """Pearson correlation strictly on positions sounding in BOTH sequences (no REST interpolation)."""
    ta = extract_sounding_pitch_array(seq_a)
    tb = extract_sounding_pitch_array(seq_b)
    valid = (~np.isnan(ta)) & (~np.isnan(tb))
    if valid.sum() < 4:
        return 0.0
    va = ta[valid] - ta[valid].mean()
    vb = tb[valid] - tb[valid].mean()
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom < 1e-8:
        return 0.0
    return float(np.dot(va, vb) / denom)


def onset_pitch_class_histogram(seqs: np.ndarray) -> np.ndarray:
    """Normalized 12-semitone pitch-class distribution counting only note ONSETS (unweighted by HOLD)."""
    counts = np.zeros(12, dtype=np.float64)
    for seq in seqs:
        for tok in seq.tolist():
            if 2 <= tok < MASK_ID:
                counts[token_to_midi(tok) % 12] += 1.0
    total = counts.sum()
    return counts / total if total > 0 else np.ones(12) / 12.0


def onset_pentatonic_ratio(seqs: np.ndarray) -> float:
    """Unweighted pentatonic ratio over note onsets only."""
    hits = 0
    total = 0
    for seq in seqs:
        for tok in seq.tolist():
            if 2 <= tok < MASK_ID:
                total += 1
                if (token_to_midi(tok) % 12) in PENTATONIC_MOD12:
                    hits += 1
    return hits / total if total else 0.0


def sequence_collapse_flags(seq: Sequence[int]) -> Tuple[bool, bool, bool, float, float]:
    """Pre-registered collapse check: orphan_hold_ratio > 0.20 OR rest_ratio > 0.50."""
    m = compute_sequence_metrics([seq])
    oh = m["orphan_hold_ratio"]
    rr = m["rest_ratio"]
    oh_flag = oh > 0.20
    rest_flag = rr > 0.50
    return (oh_flag or rest_flag), oh_flag, rest_flag, oh, rr


def extended_metrics_from_batch(
    orig: np.ndarray,
    recon: np.ndarray,
    masked: Optional[np.ndarray] = None,
) -> dict:
    """Compute cleaned + decomposed metrics for a batch of reconstructed sequences."""
    N = orig.shape[0]
    base = compute_sequence_metrics(recon.tolist())
    onset_penta = onset_pentatonic_ratio(recon)

    bar_downbeats = 0
    beat_heads = 0
    total_onsets = 0
    stepwise_hits = 0
    total_intervals = 0

    corr_interp_list = []
    corr_sounding_list = []
    cov_xz_list = []
    var_x_list = []
    var_z_list = []
    surv_corr_contrib = []
    resamp_corr_contrib = []

    collapse_any = 0
    collapse_oh = 0
    collapse_rest = 0

    for i in range(N):
        s_orig = orig[i].tolist()
        s_rec = recon[i].tolist()
        corr_interp_list.append(contour_correlation(s_orig, s_rec))
        corr_sounding_list.append(sounding_contour_corr(s_orig, s_rec))

        c_any, c_o, c_r, _, _ = sequence_collapse_flags(s_rec)
        collapse_any += int(c_any)
        collapse_oh += int(c_o)
        collapse_rest += int(c_r)

        # Decompose contour tracks on surviving vs resampled positions
        tx = extract_pitch_contour_track(s_orig)
        ty = extract_pitch_contour_track(s_rec)
        vx = float(np.var(tx))
        var_x_list.append(vx)
        if masked is not None:
            m_pos = masked[i] == MASK_ID
            s_pos = ~m_pos
            if m_pos.sum() >= 2 and s_pos.sum() >= 2:
                # Variance on resampled positions & Cov(X, Z) on masked positions
                xm = tx[m_pos] - tx[m_pos].mean()
                zm = ty[m_pos] - ty[m_pos].mean()
                var_z_list.append(float(np.var(ty[m_pos])))
                cov_xz_list.append(float(np.mean(xm * zm)))

                # Additive decomposition of global centered dot product
                tx_c = tx - tx.mean()
                ty_c = ty - ty.mean()
                denom = float(np.linalg.norm(tx_c) * np.linalg.norm(ty_c))
                if denom > 1e-8:
                    surv_corr_contrib.append(float(np.dot(tx_c[s_pos], ty_c[s_pos]) / denom))
                    resamp_corr_contrib.append(float(np.dot(tx_c[m_pos], ty_c[m_pos]) / denom))
            elif m_pos.sum() == SEQ_LEN:
                var_z_list.append(float(np.var(ty)))
                tx_c = tx - tx.mean()
                ty_c = ty - ty.mean()
                cov_xz_list.append(float(np.mean(tx_c * ty_c)))
                surv_corr_contrib.append(0.0)
                denom = float(np.linalg.norm(tx_c) * np.linalg.norm(ty_c))
                resamp_corr_contrib.append(float(np.dot(tx_c, ty_c) / denom) if denom > 1e-8 else 0.0)

        onset_midis = []
        for idx, tok in enumerate(s_rec):
            if 2 <= tok < MASK_ID:
                total_onsets += 1
                if idx % STEPS_PER_BAR == 0:
                    bar_downbeats += 1
                if idx % 4 == 0:
                    beat_heads += 1
                onset_midis.append(token_to_midi(tok))
        for j in range(1, len(onset_midis)):
            total_intervals += 1
            if abs(onset_midis[j] - onset_midis[j - 1]) <= 2:
                stepwise_hits += 1

    # Token-category match decomposition
    is_pitch_o = (orig >= 2) & (orig < MASK_ID)
    is_hold_o = orig == HOLD_ID
    is_rest_o = orig == REST_ID
    match = orig == recon

    total_steps = float(orig.size)
    pitch_match_share = float((match & is_pitch_o).sum() / total_steps)
    hold_match_share = float((match & is_hold_o).sum() / total_steps)
    rest_match_share = float((match & is_rest_o).sum() / total_steps)

    mean_vx = float(np.mean(var_x_list)) if var_x_list else 1.0
    mean_vz = float(np.mean(var_z_list)) if var_z_list else mean_vx
    mean_cov = float(np.mean(cov_xz_list)) if cov_xz_list else 0.0

    return {
        "token_match_rate": round(float(match.mean()), 4),
        "pitch_match_share": round(pitch_match_share, 4),
        "hold_match_share": round(hold_match_share, 4),
        "rest_match_share": round(rest_match_share, 4),
        "pitch_recall": round(float((match & is_pitch_o).sum() / max(1, is_pitch_o.sum())), 4),
        "hold_recall": round(float((match & is_hold_o).sum() / max(1, is_hold_o.sum())), 4),
        "rest_recall": round(float((match & is_rest_o).sum() / max(1, is_rest_o.sum())), 4),
        "pentatonic_ratio_dur": round(base["pentatonic_ratio"], 4),
        "pentatonic_ratio_onset": round(onset_penta, 4),
        "contour_corr_interp": round(float(np.mean(corr_interp_list)), 4),
        "contour_corr_sounding": round(float(np.mean(corr_sounding_list)), 4),
        "surv_corr_contrib": round(float(np.mean(surv_corr_contrib)), 4) if surv_corr_contrib else None,
        "resamp_corr_contrib": round(float(np.mean(resamp_corr_contrib)), 4) if resamp_corr_contrib else None,
        "var_ratio_r": round(mean_vz / max(1e-8, mean_vx), 4),
        "cov_xz_norm": round(mean_cov / max(1e-8, mean_vx), 4),
        "stepwise_ratio": round(stepwise_hits / max(1, total_intervals), 4),
        "bar_downbeat_ratio": round(bar_downbeats / max(1, total_onsets), 4),
        "beat_head_ratio": round(beat_heads / max(1, total_onsets), 4),
        "onsets_per_bar": round((total_onsets / N) / 8.0, 3),
        "orphan_hold_ratio": round(base["orphan_hold_ratio"], 4),
        "rest_ratio": round(base["rest_ratio"], 4),
        "hold_ratio": round(base["hold_ratio"], 4),
        "collapse_any_rate": round(collapse_any / N, 4),
        "collapse_orphan_rate": round(collapse_oh / N, 4),
        "collapse_rest_rate": round(collapse_rest / N, 4),
    }


@torch.no_grad()
def custom_reverse_sample(
    model: MelodyTransformerDenoiser,
    x_init: torch.Tensor,
    T_model: int = 50,
    T_sample: int = 50,
    t_start: Optional[int] = None,
    order_mode: str = "random",
    count_mode: str = "bernoulli",
    temperature: float = 0.9,
    generator: Optional[torch.Generator] = None,
    track_idx: Optional[int] = None,
) -> Tuple[torch.Tensor, Optional[dict]]:
    """Generalized reverse sampler supporting 2x2 factorial & time-remapped schedules.

    order_mode: 'random' | 'confidence'
    count_mode: 'bernoulli' | 'quota' (deterministic ceil(remaining / k))
    """
    if t_start is None:
        t_start = T_sample
    x = x_init.clone()
    B, L = x.shape

    traj_records = []
    first_orphan_events = []

    for k in range(t_start, 0, -1):
        t_mapped = max(1, min(T_model, int(round(T_model * float(k) / float(T_sample)))))
        t_tensor = torch.full((B,), t_mapped, device=x.device, dtype=torch.long)
        logits = model(x, t_tensor).clone()
        logits[..., MASK_ID] = -1e9

        if temperature <= 0.0:
            probs = F.softmax(logits, dim=-1)
            pred_tokens = logits.argmax(dim=-1)
        else:
            probs = F.softmax(logits / temperature, dim=-1)
            pred_tokens = torch.multinomial(
                probs.view(-1, probs.size(-1)), num_samples=1, generator=generator
            ).view(B, L)

        # Confidence score for each position (max predicted prob over valid tokens)
        conf_scores = probs.max(dim=-1).values  # (B, L)
        still_masked = x == MASK_ID

        if count_mode == "bernoulli":
            p_unmask = 1.0 if k == 1 else (1.0 / float(k))
            if order_mode == "random":
                rand = torch.rand((B, L), device=x.device, dtype=torch.float32, generator=generator)
                unmask_now = still_masked & (rand < p_unmask)
            elif order_mode == "confidence":
                unmask_now = torch.zeros_like(still_masked)
                for b in range(B):
                    m_idx = torch.nonzero(still_masked[b], as_tuple=False).squeeze(1)
                    n_rem = int(m_idx.numel())
                    if n_rem == 0:
                        continue
                    if k == 1:
                        k_pick = n_rem
                    else:
                        # Match Binomial(n_rem, 1/k) count distribution while ranking by confidence
                        k_pick = int((torch.rand((n_rem,), device=x.device, generator=generator) < p_unmask).sum().item())
                    if k_pick > 0:
                        top_local = torch.topk(conf_scores[b, m_idx], k=min(k_pick, n_rem)).indices
                        unmask_now[b, m_idx[top_local]] = True
            else:
                raise ValueError(f"Unknown order_mode: {order_mode}")
        elif count_mode == "quota":
            unmask_now = torch.zeros_like(still_masked)
            for b in range(B):
                m_idx = torch.nonzero(still_masked[b], as_tuple=False).squeeze(1)
                n_rem = int(m_idx.numel())
                if n_rem == 0:
                    continue
                k_pick = n_rem if k == 1 else min(n_rem, math.ceil(n_rem / float(k)))
                if order_mode == "random":
                    perm = torch.randperm(n_rem, device=x.device, generator=generator)[:k_pick]
                    unmask_now[b, m_idx[perm]] = True
                elif order_mode == "confidence":
                    top_local = torch.topk(conf_scores[b, m_idx], k=k_pick).indices
                    unmask_now[b, m_idx[top_local]] = True
                else:
                    raise ValueError(f"Unknown order_mode: {order_mode}")
        else:
            raise ValueError(f"Unknown count_mode: {count_mode}")

        # Track trajectory diagnostics for one selected sample
        if track_idx is not None:
            b_prev = x[track_idx].detach().cpu().numpy().copy()
            b_umask = unmask_now[track_idx].detach().cpu().numpy()
            b_pred = pred_tokens[track_idx].detach().cpu().numpy()
            n_new = int(b_umask.sum())
            committed_positions = np.where(b_umask)[0].tolist()

            for pos in committed_positions:
                tok = int(b_pred[pos])
                if tok == HOLD_ID:
                    if pos == 0:
                        left_state = "START"
                    else:
                        ltok = int(b_prev[pos - 1])
                        if ltok == MASK_ID:
                            left_state = "MASK"
                        elif ltok == REST_ID:
                            left_state = "REST"
                        elif ltok == HOLD_ID:
                            left_state = "HOLD"
                        else:
                            left_state = "PITCH"
                    # Check whether left_state makes this HOLD orphaned at commit time (or after this step)
                    left_after = "START" if pos == 0 else ("MASK" if int(b_prev[pos - 1]) == MASK_ID and not b_umask[pos - 1] else "COMMITTED")
                    first_orphan_events.append(
                        {
                            "step_k": int(k),
                            "pos": int(pos),
                            "left_before_step": left_state,
                            "left_status": left_after,
                            "batch_commit_size": n_new,
                        }
                    )

        x = torch.where(unmask_now, pred_tokens, x)

        if track_idx is not None:
            cur_seq = x[track_idx].detach().cpu().numpy()
            m_cur = compute_sequence_metrics([cur_seq.tolist()])
            traj_records.append(
                {
                    "step_k": int(k),
                    "t_model": int(t_mapped),
                    "remaining_mask": int((cur_seq == MASK_ID).sum()),
                    "rest_count": int((cur_seq == REST_ID).sum()),
                    "hold_count": int((cur_seq == HOLD_ID).sum()),
                    "pitch_count": int(((cur_seq >= 2) & (cur_seq < MASK_ID)).sum()),
                    "orphan_hold_count": int(m_cur["orphan_hold_count"]),
                }
            )

    diag = None
    if track_idx is not None:
        diag = {
            "trajectory": traj_records,
            "hold_commit_events": first_orphan_events,
            "final_seq": x[track_idx].detach().cpu().numpy().tolist(),
        }
    return x, diag


def compute_bigram_tv(seqs: np.ndarray, ref_matrix: np.ndarray) -> Tuple[float, np.ndarray]:
    """12x12 onset pitch-class transition matrix & mean row-wise / global TV distance to ref_matrix."""
    mat = np.zeros((12, 12), dtype=np.float64)
    for seq in seqs:
        pcs = [token_to_midi(int(t)) % 12 for t in seq.tolist() if 2 <= int(t) < MASK_ID]
        for a, b in zip(pcs[:-1], pcs[1:]):
            mat[a, b] += 1.0
    total = mat.sum()
    joint = mat / total if total > 0 else np.ones((12, 12)) / 144.0
    tv = 0.5 * float(np.abs(joint - ref_matrix).sum())
    return tv, joint


def compute_cadence_dist(seqs: np.ndarray) -> dict:
    """Distribution of the final sounding pitch class in Bar 8 (steps 56..63, or whole seq fallback)."""
    cats = {"C(1)": 0, "D(2)": 0, "E(3)": 0, "G(5)": 0, "A(6)": 0, "Non-Penta": 0, "Silent": 0}
    pc_map = {0: "C(1)", 2: "D(2)", 4: "E(3)", 7: "G(5)", 9: "A(6)"}
    for seq in seqs:
        last_pc = None
        active = None
        for idx, tok in enumerate(seq.tolist()):
            if 2 <= tok < MASK_ID:
                active = token_to_midi(tok) % 12
                last_pc = active
            elif tok == HOLD_ID and active is not None:
                last_pc = active
            else:
                active = None
        if last_pc is None:
            cats["Silent"] += 1
        elif last_pc in pc_map:
            cats[pc_map[last_pc]] += 1
        else:
            cats["Non-Penta"] += 1
    n = max(1, seqs.shape[0])
    return {k: round(v / n, 4) for k, v in cats.items()}


def debiased_motif_rep_rate(seqs: np.ndarray) -> float:
    """4-gram repetition rate excluding HOLD-dominated grams (require >=2 pitch onsets in 4-gram)."""
    rates = []
    for seq in seqs:
        s = seq.tolist()
        grams = []
        for pos in range(0, SEQ_LEN - 3, 2):
            g = tuple(s[pos : pos + 4])
            n_onsets = sum(1 for t in g if 2 <= t < MASK_ID)
            if n_onsets >= 2:
                grams.append(g)
        if not grams:
            rates.append(0.0)
            continue
        counts: Dict[tuple, int] = {}
        for g in grams:
            counts[g] = counts.get(g, 0) + 1
        rep = sum(1 for g in grams if counts[g] >= 2)
        rates.append(rep / len(grams))
    return float(np.mean(rates)) if rates else 0.0


def structured_borrowing_metrics(orig: np.ndarray, recon: np.ndarray, masked: np.ndarray) -> dict:
    """Measure 4-gram & 8-step-bar motif borrowing from surviving positions into masked positions."""
    fourgram_borrow_rates = []
    bar_borrow_rates = []
    masked_match_rates = []
    masked_contour_corrs = []
    masked_penta_rates = []

    for i in range(orig.shape[0]):
        s_rec = recon[i].tolist()
        s_orig = orig[i].tolist()
        m_mask = masked[i] == MASK_ID

        # Surviving vs masked 4-grams (stride 2)
        surv_4grams = set()
        mask_4grams = []
        for pos in range(0, SEQ_LEN - 3, 2):
            g = tuple(s_rec[pos : pos + 4])
            if sum(1 for t in g if 2 <= t < MASK_ID) < 2:
                continue
            if not m_mask[pos : pos + 4].any():
                surv_4grams.add(g)
            elif m_mask[pos : pos + 4].all():
                mask_4grams.append(g)

        if mask_4grams and surv_4grams:
            hits = sum(1 for g in mask_4grams if g in surv_4grams)
            fourgram_borrow_rates.append(hits / len(mask_4grams))

        # Surviving vs masked 8-step bars
        surv_bars = set()
        mask_bars = []
        for b in range(8):
            sl = slice(b * 8, (b + 1) * 8)
            bar_toks = tuple(s_rec[sl])
            if not m_mask[sl].any():
                surv_bars.add(bar_toks)
            elif m_mask[sl].all():
                mask_bars.append(bar_toks)
        if mask_bars and surv_bars:
            bar_borrow_rates.append(sum(1 for bt in mask_bars if bt in surv_bars) / len(mask_bars))

        masked_match_rates.append(float((orig[i][m_mask] == recon[i][m_mask]).mean()))
        masked_contour_corrs.append(contour_correlation(s_orig, s_rec))
        masked_penta_rates.append(compute_sequence_metrics([s_rec])["pentatonic_ratio"])

    return {
        "masked_token_match_arr": masked_match_rates,
        "contour_corr_arr": masked_contour_corrs,
        "fourgram_borrow_arr": fourgram_borrow_rates,
        "masked_token_match_mean": round(float(np.mean(masked_match_rates)), 4),
        "contour_corr_mean": round(float(np.mean(masked_contour_corrs)), 4),
        "pentatonic_mean": round(float(np.mean(masked_penta_rates)), 4),
        "fourgram_borrow_mean": round(float(np.mean(fourgram_borrow_rates)) if fourgram_borrow_rates else 0.0, 4),
        "bar_borrow_mean": round(float(np.mean(bar_borrow_rates)) if bar_borrow_rates else 0.0, 4),
    }


def make_figures(
    out_dir: Path,
    exp1: dict,
    exp2: dict,
    exp3: dict,
    exp4: dict,
    npz_data: dict,
    test_arr: np.ndarray,
    train_arr: np.ndarray,
) -> None:
    # --- Figure 1: Dual-Channel Scaling Laws (Contour Linear Law & JS Quadratic Law) ---
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    ax = axes[0]
    scatter_s = np.asarray(exp1["per_sample_survival_s"])
    scatter_c = np.asarray(exp1["per_sample_contour_interp"])
    # Jitter s slightly for visibility
    rng = np.random.default_rng(42)
    ax.scatter(
        scatter_s + rng.uniform(-0.008, 0.008, size=scatter_s.shape),
        scatter_c,
        s=10,
        alpha=0.14,
        color="#64748b",
        label="单样本散点 (N=116×3 seeds)",
    )
    rows = exp1["gradient_summary"]
    s_vals = np.array([1.0 - r["noise_pct"] / 100.0 for r in rows])
    c_mean = np.array([r["contour_corr_interp_mean"] for r in rows])
    c_std = np.array([r["contour_corr_interp_std"] for r in rows])
    c_sound = np.array([r["contour_corr_sounding_mean"] for r in rows])
    surv_c = np.array([r.get("surv_corr_contrib_mean", 1.0) for r in rows])
    res_c = np.array([r.get("resamp_corr_contrib_mean", 0.0) for r in rows])

    ax.errorbar(s_vals, c_mean, yerr=c_std, fmt="o-", color="#2563eb", lw=2.2, capsize=3, label="插值轮廓相关 (均值±SD)")
    ax.plot(s_vals, c_sound, "^--", color="#059669", lw=1.8, label="纯发声步轮廓相关 (去REST插值)")
    ax.plot(s_vals, surv_c, "s:", color="#7c3aed", lw=1.6, label="幸存位点贡献")
    ax.plot(s_vals, res_c, "d:", color="#f59e0b", lw=1.6, label="重采样位点贡献 (≈0)")

    # Theoretical zero-param curve using empirical mean variance ratio r at t=50
    r_emp = exp1["theory_fit"]["empirical_var_ratio_r_t50"]
    s_grid = np.linspace(0, 1, 101)
    c_theo = s_grid / np.sqrt(np.maximum(1e-8, s_grid + (1.0 - s_grid) * r_emp))
    ax.plot(s_grid, c_theo, "-", color="#dc2626", lw=1.5, alpha=0.85, label=f"零参数理论式 (r={r_emp:.2f})")
    ax.set_xlabel("有效留存比例 s = 1 - γ")
    ax.set_ylabel("轮廓 Pearson 相关系数")
    ax.set_title("(A) 旋律轮廓随留存率的线性/近似线性退化")
    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(-0.25, 1.08)
    ax.grid(alpha=0.28)
    ax.legend(fontsize=7.5, loc="upper left")

    ax = axes[1]
    gammas = np.array([r["noise_pct"] / 100.0 for r in rows])
    js_emp = np.array([r["js_div_mean"] for r in rows])
    js_std = np.array([r["js_div_std"] for r in rows])
    js_debiased = np.array([r["js_div_debiased_mean"] for r in rows])
    c_zero = exp1["theory_fit"]["js_zero_param_coeff_c"]
    c_fit = exp1["theory_fit"]["js_fitted_coeff_c"]
    g_grid = np.linspace(0, 1, 101)

    ax.errorbar(gammas, js_emp * 1000, yerr=js_std * 1000, fmt="o-", color="#2563eb", lw=2.2, capsize=3, label=r"实测 JS 散度 ($\times 10^{-3}$)")
    ax.plot(gammas, js_debiased * 1000, "s--", color="#059669", lw=1.8, label="扣噪后 JS (减去对半本底)")
    ax.plot(g_grid, (c_zero * (g_grid ** 2)) * 1000, "-", color="#dc2626", lw=1.8, label=f"无参数二次预言 {c_zero:.4f}γ²")
    ax.plot(g_grid, (c_fit * (g_grid ** 2)) * 1000, ":", color="#d97706", lw=1.8, label=f"经验二次拟合 {c_fit:.4f}γ²")
    ax.axhline(exp1["theory_fit"]["split_half_js_floor"] * 1000, color="#64748b", ls="--", lw=1.1, label=rf"测试集对半估计本底 ({exp1['theory_fit']['split_half_js_floor']*1000:.2f}$\times 10^{{-3}}$)")
    ax.set_xlabel("掩码噪声比例 γ = t / T")
    ax.set_ylabel(r"音级分布 JS 散度 ($\times 10^{-3}$ bits)")
    ax.set_title("(B) 音级分布 JS 散度的 γ² 二次标度律")
    ax.grid(alpha=0.28)
    ax.legend(fontsize=7.5, loc="upper left")

    fig.suptitle("图1  信息继承与先验再生双通道标度律验证 (N=116×3 seeds)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_scaling_laws.png", dpi=170)
    plt.close(fig)

    # --- Figure 2: Train vs Test vs t=50 Prior Drift & Token-Category Match Decomposition ---
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    ax = axes[0]
    x = np.arange(12)
    w = 0.2
    train_pc = np.array(exp1["pitch_distributions"]["train_dur"]) * 100
    test_pc = np.array(exp1["pitch_distributions"]["test_dur"]) * 100
    t25_pc = np.array(exp1["pitch_distributions"]["recon_t25_dur"]) * 100
    t50_pc = np.array(exp1["pitch_distributions"]["recon_t50_dur"]) * 100
    ax.bar(x - 1.5 * w, train_pc, width=w, label="训练集 (N=2,390)")
    ax.bar(x - 0.5 * w, test_pc, width=w, label="测试集 (N=116)")
    ax.bar(x + 0.5 * w, t25_pc, width=w, label="50% 掩码重建 (t=25)")
    ax.bar(x + 1.5 * w, t50_pc, width=w, label="100% 无条件生成 (t=50)")
    for xi in [0, 2, 4, 7, 9]:
        ax.axvspan(xi - 0.45, xi + 0.45, color="#3b82f6", alpha=0.07)
    ax.set_xticks(x)
    ax.set_xticklabels(PC_LABELS, fontsize=8.5)
    ax.set_ylabel("音级发声占比 (%)")
    ax.set_title("(A) 训练集、测试集与重建分布对比 (核查 G→C 漂移)")
    ax.grid(axis="y", alpha=0.28)
    ax.legend(fontsize=8)

    ax = axes[1]
    g_pcts = [r["noise_pct"] for r in rows]
    p_share = np.array([r["pitch_match_share_mean"] * 100 for r in rows])
    h_share = np.array([r["hold_match_share_mean"] * 100 for r in rows])
    r_share = np.array([r["rest_match_share_mean"] * 100 for r in rows])
    ax.bar(g_pcts, p_share, width=7.5, label="PITCH 起音吻合贡献", color="#2563eb")
    ax.bar(g_pcts, h_share, width=7.5, bottom=p_share, label="HOLD 延长吻合贡献", color="#10b981")
    ax.bar(g_pcts, r_share, width=7.5, bottom=p_share + h_share, label="REST 休止吻合贡献", color="#f59e0b")
    ax.set_xlabel("掩码噪声比例 (%)")
    ax.set_ylabel("占总步数精确吻合率 (%)")
    ax.set_title("(B) 精确吻合率按词元类别的分解")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.28)
    ax.legend(fontsize=8)

    fig.suptitle("图2  调式先验基准核查与词元类别吻合分解", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_train_vs_recon_priors.png", dpi=170)
    plt.close(fig)

    # --- Figure 3: 2x2 Sampler Ablation & henan:842 Trajectory Replay ---
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8))
    ax = axes[0]
    ab_rows = exp2["ablation_t50"]
    labels = [r["short_label"] for r in ab_rows]
    oh_vals = [r["orphan_hold_ratio_mean"] * 100 for r in ab_rows]
    col_vals = [r["collapse_any_rate_mean"] * 100 for r in ab_rows]
    xi = np.arange(len(labels))
    bw = 0.36
    ax.bar(xi - bw / 2, oh_vals, width=bw, label="孤立 HOLD 错误率 (%)", color="#2563eb")
    ax.bar(xi + bw / 2, col_vals, width=bw, label="坍缩样本比例 (%)", color="#ef4444", alpha=0.85)
    ax.set_xticks(xi)
    ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=8)
    ax.set_ylabel("百分比 (%)")
    ax.set_title("(A) t=50 采样器 2×2 析因与延拓调度消融")
    ax.grid(axis="y", alpha=0.28)
    ax.legend(fontsize=8)

    ax = axes[1]
    traj = exp2["henan842_trajectory"]["trajectory"]
    ks = [50 - r["step_k"] + 1 for r in traj]  # forward step index 1..50
    ax.plot(ks, [r["remaining_mask"] for r in traj], "--", color="#64748b", lw=1.6, label="剩余 [MASK]")
    ax.plot(ks, [r["rest_count"] for r in traj], "-", color="#ef4444", lw=2.0, label="已提交 REST")
    ax.plot(ks, [r["hold_count"] for r in traj], "-", color="#10b981", lw=2.0, label="已提交 HOLD")
    ax.plot(ks, [r["pitch_count"] for r in traj], "-", color="#2563eb", lw=2.0, label="已提交 PITCH")
    ax.plot(ks, [r["orphan_hold_count"] for r in traj], "o-", markersize=3, color="#d97706", lw=1.6, label="当前孤立 HOLD 数")
    ax.set_xlabel("反向采样推进步数 (t=50 → t=0)")
    ax.set_ylabel("序列内位点数 (L=64)")
    ax.set_title("(B) henan:842 (t=50, seed=2026) 级联坍缩轨迹回放")
    ax.grid(alpha=0.28)
    ax.legend(fontsize=7.5, loc="best")

    fig.suptitle("图3  高噪下节奏语法病理机理诊断与采样器消融", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "fig3_sampler_ablation_and_trajectory.png", dpi=170)
    plt.close(fig)

    # --- Figure 4: Paired Structured Inpainting & Transition/Cadence ---
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.7))
    ax = axes[0]
    metrics_names = ["掩码区吻合率", "全局轮廓相关", "五声纯度", "4-gram 借用率", "整小节借用率"]
    s_vals_bar = [
        exp3["structured_mid4"]["masked_token_match_mean"] * 100,
        exp3["structured_mid4"]["contour_corr_mean"] * 100,
        exp3["structured_mid4"]["pentatonic_mean"] * 100,
        exp3["structured_mid4"]["fourgram_borrow_mean"] * 100,
        exp3["structured_mid4"]["bar_borrow_mean"] * 100,
    ]
    r_vals_bar = [
        exp3["paired_random_32"]["masked_token_match_mean"] * 100,
        exp3["paired_random_32"]["contour_corr_mean"] * 100,
        exp3["paired_random_32"]["pentatonic_mean"] * 100,
        exp3["paired_random_32"]["fourgram_borrow_mean"] * 100,
        exp3["paired_random_32"]["bar_borrow_mean"] * 100,
    ]
    x4 = np.arange(len(metrics_names))
    ax.bar(x4 - 0.18, s_vals_bar, width=0.36, label="结构化中段掩码 (第3–6小节, 50%)", color="#2563eb")
    ax.bar(x4 + 0.18, r_vals_bar, width=0.36, label="配对等量随机掩码 (32步, 50%)", color="#f59e0b")
    ax.set_xticks(x4)
    ax.set_xticklabels(metrics_names, rotation=15, ha="right", fontsize=8.5)
    ax.set_ylabel("百分比 / 相关度×100")
    ax.set_title("(A) 配对 50% 掩码对照：结构化补全 vs 随机掩码")
    ax.grid(axis="y", alpha=0.28)
    ax.legend(fontsize=8)

    ax = axes[1]
    t_rows = exp4["transition_and_cadence"]
    pcts = [r["noise_pct"] for r in t_rows]
    tv_test = [r["bigram_tv_vs_test"] for r in t_rows]
    tv_rand = [r["bigram_tv_rand_vs_test"] for r in t_rows]
    cad_c = [r["cadence"]["C(1)"] * 100 for r in t_rows]
    cad_g = [r["cadence"]["G(5)"] * 100 for r in t_rows]
    ax2 = ax.twinx()
    ax.plot(pcts, tv_test, "o-", color="#2563eb", lw=2.0, label="重建音高 Bigram TV 距离")
    ax.plot(pcts, tv_rand, "s--", color="#64748b", lw=1.6, label="随机填充 Bigram TV 距离")
    ax2.plot(pcts, cad_c, "^-", color="#059669", lw=1.8, label="尾音落宫 C(1) 比例 (%)")
    ax2.plot(pcts, cad_g, "d--", color="#d97706", lw=1.8, label="尾音落徵 G(5) 比例 (%)")
    ax.set_xlabel("掩码噪声比例 (%)")
    ax.set_ylabel("转移矩阵总变差距离 (TV)")
    ax2.set_ylabel("乐段尾音落音比例 (%)")
    ax.set_title("(B) 局部音高转移统计稳定性与尾音调式锚定")
    ax.grid(alpha=0.28)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="upper left")

    fig.suptitle("图4  双向语境动机借用与音高转移/终止式先验分析", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "fig4_structured_inpainting_and_transitions.png", dpi=170)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run supplementary experiments for the research paper")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    root = args.project_root
    out_dir = args.out_dir if args.out_dir is not None else (root / "results" / "paper_supplements")
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(root / "checkpoints" / "best_model.pt", map_location=device, weights_only=False)
    model = MelodyTransformerDenoiser(**ckpt["model_config"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    diffusion = MaskedDiffusion(**ckpt.get("diffusion_config", {"num_steps": 50, "schedule": "linear"}))

    train_arr = np.load(root / "data" / "processed" / "train.npy").astype(np.int64)
    val_arr = np.load(root / "data" / "processed" / "val.npy").astype(np.int64)
    test_arr = np.load(root / "data" / "processed" / "test.npy").astype(np.int64)
    x0_tensor = torch.from_numpy(test_arr).long().to(device)

    train_pc_dur = pitch_class_histogram(train_arr)
    val_pc_dur = pitch_class_histogram(val_arr)
    test_pc_dur = pitch_class_histogram(test_arr)
    train_pc_onset = onset_pitch_class_histogram(train_arr)
    test_pc_onset = onset_pitch_class_histogram(test_arr)

    # Split-half finite-sample JS baseline on test_arr
    split_rng = np.random.default_rng(12345)
    split_js_vals = []
    for _ in range(50):
        perm = split_rng.permutation(test_arr.shape[0])
        h1 = pitch_class_histogram(test_arr[perm[:58]])
        h2 = pitch_class_histogram(test_arr[perm[58:]])
        split_js_vals.append(js_divergence(h1, h2))
    split_half_js_floor = float(np.mean(split_js_vals))

    # =========================================================================
    # Experiment 1: Multi-seed noise scan + NPZ saving + Scaling Laws
    # =========================================================================
    npz_store: Dict[str, np.ndarray] = {"orig": test_arr}
    per_sample_s: List[float] = []
    per_sample_c_interp: List[float] = []
    per_sample_c_sound: List[float] = []

    recon_by_seed_t: Dict[Tuple[int, int], np.ndarray] = {}
    masked_by_seed_t: Dict[Tuple[int, int], np.ndarray] = {}

    # Seed t=0 row
    t0_ext = extended_metrics_from_batch(test_arr, test_arr, masked=None)
    gradient_summary = [
        {
            "t": 0,
            "noise_pct": 0.0,
            "js_div_mean": 0.0,
            "js_div_std": 0.0,
            "js_div_debiased_mean": 0.0,
            "js_div_onset_mean": 0.0,
            **{f"{k}_mean": v for k, v in t0_ext.items() if v is not None},
            **{f"{k}_std": 0.0 for k, v in t0_ext.items() if v is not None},
        }
    ]

    for t_val in STEPS_GRID:
        seed_metrics = []
        js_vals = []
        js_onset_vals = []
        for s in SEEDS:
            gen = torch.Generator(device=device).manual_seed(s + t_val * 13)
            xm, _ = diffusion.forward_mask(x0_tensor, t=t_val, ensure_non_empty=True, generator=gen)
            xr = diffusion.reverse_sample(model, xm, t_start=t_val, temperature=0.9, generator=gen)
            xm_np = xm.cpu().numpy()
            xr_np = xr.cpu().numpy()
            recon_by_seed_t[(s, t_val)] = xr_np
            masked_by_seed_t[(s, t_val)] = xm_np
            npz_store[f"masked_s{s}_t{t_val}"] = xm_np
            npz_store[f"recon_s{s}_t{t_val}"] = xr_np

            ext = extended_metrics_from_batch(test_arr, xr_np, masked=xm_np)
            seed_metrics.append(ext)
            js_vals.append(js_divergence(pitch_class_histogram(xr_np), test_pc_dur))
            js_onset_vals.append(js_divergence(onset_pitch_class_histogram(xr_np), test_pc_onset))

            for i in range(test_arr.shape[0]):
                gamma_hat = float((xm_np[i] == MASK_ID).mean())
                per_sample_s.append(1.0 - gamma_hat)
                per_sample_c_interp.append(contour_correlation(test_arr[i].tolist(), xr_np[i].tolist()))
                per_sample_c_sound.append(sounding_contour_corr(test_arr[i].tolist(), xr_np[i].tolist()))

        row: dict = {
            "t": t_val,
            "noise_pct": round(100.0 * t_val / diffusion.T, 1),
            "js_div_mean": round(float(np.mean(js_vals)), 5),
            "js_div_std": round(float(np.std(js_vals, ddof=1)), 5),
            "js_div_debiased_mean": round(max(0.0, float(np.mean(js_vals)) - split_half_js_floor), 5),
            "js_div_onset_mean": round(float(np.mean(js_onset_vals)), 5),
        }
        keys = [k for k in seed_metrics[0].keys() if seed_metrics[0][k] is not None]
        for k in keys:
            vals = [m[k] for m in seed_metrics]
            row[f"{k}_mean"] = round(float(np.mean(vals)), 4)
            row[f"{k}_std"] = round(float(np.std(vals, ddof=1)), 4)
        gradient_summary.append(row)

    # Zero-parameter JS ~ c * gamma^2 verification
    t50_pc_pool = pitch_class_histogram(np.concatenate([recon_by_seed_t[(s, 50)] for s in SEEDS], axis=0))
    t25_pc_pool = pitch_class_histogram(np.concatenate([recon_by_seed_t[(s, 25)] for s in SEEDS], axis=0))
    # Support-safe chi-squared (if any bin in test_pc_dur is 0 while t50 > 0, use eps=1e-4 smoothed fallback too)
    mask_nonzero = test_pc_dur > 0
    chi2_raw = float(np.sum(((t50_pc_pool[mask_nonzero] - test_pc_dur[mask_nonzero]) ** 2) / test_pc_dur[mask_nonzero]))
    p_eps = np.clip(test_pc_dur, 1e-4, 1.0)
    p_eps /= p_eps.sum()
    chi2_eps = float(np.sum(((t50_pc_pool - p_eps) ** 2) / p_eps))
    c_zero = chi2_raw / (8.0 * math.log(2.0))

    gammas_arr = np.array([r["noise_pct"] / 100.0 for r in gradient_summary])
    js_arr = np.array([r["js_div_mean"] for r in gradient_summary])
    js_deb_arr = np.array([r["js_div_debiased_mean"] for r in gradient_summary])
    # Fit c_fit * gamma^2 without intercept
    g4 = float(np.sum(gammas_arr ** 4))
    c_fit = float(np.sum((gammas_arr ** 2) * js_arr) / g4)
    c_fit_deb = float(np.sum((gammas_arr ** 2) * js_deb_arr) / g4)
    ss_tot = float(np.sum((js_arr - js_arr.mean()) ** 2))
    js_r2_zero = 1.0 - float(np.sum((js_arr - c_zero * (gammas_arr ** 2)) ** 2)) / max(1e-12, ss_tot)
    js_r2_fit = 1.0 - float(np.sum((js_arr - c_fit * (gammas_arr ** 2)) ** 2)) / max(1e-12, ss_tot)

    # Linear regression on per-sample (s, contour_corr)
    s_np = np.asarray(per_sample_s)
    c_np = np.asarray(per_sample_c_interp)
    slope, intercept = np.polyfit(s_np, c_np, 1)
    c_pred_lin = slope * s_np + intercept
    r2_lin = 1.0 - float(np.sum((c_np - c_pred_lin) ** 2) / np.sum((c_np - c_np.mean()) ** 2))

    exp1 = {
        "gradient_summary": gradient_summary,
        "theory_fit": {
            "split_half_js_floor": round(split_half_js_floor, 5),
            "chi2_t50_vs_test_raw": round(chi2_raw, 5),
            "chi2_t50_vs_test_eps": round(chi2_eps, 5),
            "js_zero_param_coeff_c": round(c_zero, 5),
            "js_fitted_coeff_c": round(c_fit, 5),
            "js_fitted_coeff_c_debiased": round(c_fit_deb, 5),
            "js_r2_zero_param": round(js_r2_zero, 4),
            "js_r2_fitted": round(js_r2_fit, 4),
            "contour_linear_slope": round(float(slope), 4),
            "contour_linear_intercept": round(float(intercept), 4),
            "contour_linear_r2": round(float(r2_lin), 4),
            "empirical_var_ratio_r_t50": gradient_summary[-1]["var_ratio_r_mean"],
        },
        "pitch_distributions": {
            "train_dur": [round(float(x), 4) for x in train_pc_dur],
            "val_dur": [round(float(x), 4) for x in val_pc_dur],
            "test_dur": [round(float(x), 4) for x in test_pc_dur],
            "recon_t25_dur": [round(float(x), 4) for x in t25_pc_pool],
            "recon_t50_dur": [round(float(x), 4) for x in t50_pc_pool],
            "train_onset": [round(float(x), 4) for x in train_pc_onset],
            "test_onset": [round(float(x), 4) for x in test_pc_onset],
            "t50_onset": [round(float(x), 4) for x in onset_pitch_class_histogram(np.concatenate([recon_by_seed_t[(s, 50)] for s in SEEDS], axis=0))],
            "js_t50_vs_train": round(js_divergence(t50_pc_pool, train_pc_dur), 5),
            "js_t50_vs_test": round(js_divergence(t50_pc_pool, test_pc_dur), 5),
            "js_train_vs_test": round(js_divergence(train_pc_dur, test_pc_dur), 5),
        },
        "per_sample_survival_s": [round(float(x), 4) for x in per_sample_s],
        "per_sample_contour_interp": [round(float(x), 4) for x in per_sample_c_interp],
    }

    # =========================================================================
    # Experiment 2: 2x2 Sampler Ablation + Extended Schedules + Trajectory Replay
    # =========================================================================
    configs = [
        ("默认: 随机序×独立Bernoulli (T=50)", "R×Bern(T=50)", "random", "bernoulli", 50, 0.9),
        ("随机序×确定配额 (T=50)", "R×Quota(T=50)", "random", "quota", 50, 0.9),
        ("置信度序×独立Bernoulli (T=50)", "Conf×Bern(T=50)", "confidence", "bernoulli", 50, 0.9),
        ("置信度序×确定配额 (T=50)", "Conf×Quota(T=50)", "confidence", "quota", 50, 0.9),
        ("时间重映射延拓: 随机×配额 (T'=64)", "R×Quota(T'=64)", "random", "quota", 64, 0.9),
        ("时间重映射延拓: 置信度×配额 (T'=64)", "Conf×Quota(T'=64)", "confidence", "quota", 64, 0.9),
        ("时间重映射延拓: 随机×配额 (T'=128)", "R×Quota(T'=128)", "random", "quota", 128, 0.9),
        ("时间重映射延拓: 置信度×配额 (T'=128)", "Conf×Quota(T'=128)", "confidence", "quota", 128, 0.9),
        ("温度扫描: 默认采样器 (tau=0.7)", "Temp=0.7", "random", "bernoulli", 50, 0.7),
        ("温度扫描: 默认采样器 (tau=1.0)", "Temp=1.0", "random", "bernoulli", 50, 1.0),
    ]

    x_all_mask = torch.full_like(x0_tensor, MASK_ID)
    ablation_t50 = []
    henan842_traj = None

    for full_name, short_label, omode, cmode, t_samp, temp in configs:
        run_stats = []
        js_vs_train_list = []
        for s in SEEDS:
            gen = torch.Generator(device=device).manual_seed(s + 50 * 13)
            t_idx = 29 if (short_label == "R×Bern(T=50)" and s == 2026) else None
            xr, diag = custom_reverse_sample(
                model,
                x_all_mask,
                T_model=50,
                T_sample=t_samp,
                t_start=t_samp,
                order_mode=omode,
                count_mode=cmode,
                temperature=temp,
                generator=gen,
                track_idx=t_idx,
            )
            if diag is not None:
                henan842_traj = diag
            xr_np = xr.cpu().numpy()
            ext = extended_metrics_from_batch(test_arr, xr_np, masked=None)
            run_stats.append(ext)
            js_vs_train_list.append(js_divergence(pitch_class_histogram(xr_np), train_pc_dur))

        entry = {
            "label": full_name,
            "short_label": short_label,
            "order_mode": omode,
            "count_mode": cmode,
            "T_sample": t_samp,
            "temperature": temp,
            "js_vs_train_mean": round(float(np.mean(js_vs_train_list)), 5),
        }
        for k in ["pentatonic_ratio_dur", "pentatonic_ratio_onset", "stepwise_ratio", "orphan_hold_ratio",
                  "rest_ratio", "hold_ratio", "onsets_per_bar", "collapse_any_rate", "collapse_orphan_rate", "collapse_rest_rate"]:
            vals = [r[k] for r in run_stats]
            entry[f"{k}_mean"] = round(float(np.mean(vals)), 4)
            entry[f"{k}_std"] = round(float(np.std(vals, ddof=1)), 4)
        ablation_t50.append(entry)

    # Replay the exact stage5/Exp1 collapsed henan:842 trajectory (seed=2026, t=50, including forward_mask RNG draw)
    gen_842 = torch.Generator(device=device).manual_seed(2026 + 50 * 13)
    xm_842, _ = diffusion.forward_mask(x0_tensor, t=50, ensure_non_empty=True, generator=gen_842)
    _, henan842_traj = custom_reverse_sample(
        model,
        xm_842,
        T_model=50,
        T_sample=50,
        t_start=50,
        order_mode="random",
        count_mode="bernoulli",
        temperature=0.9,
        generator=gen_842,
        track_idx=29,
    )
    # Also inspect left-neighbor statistics for henan:842 hold commit events
    assert henan842_traj is not None
    left_counts: Dict[str, int] = {}
    orphan_commit_events = []
    for ev in henan842_traj["hold_commit_events"]:
        lb = ev["left_before_step"]
        left_counts[lb] = left_counts.get(lb, 0) + 1
        if lb in {"START", "MASK", "REST"}:
            orphan_commit_events.append(ev)

    exp2 = {
        "ablation_t50": ablation_t50,
        "henan842_trajectory": {
            "trajectory": henan842_traj["trajectory"],
            "total_hold_commits": len(henan842_traj["hold_commit_events"]),
            "left_neighbor_at_hold_commit": left_counts,
            "orphan_trigger_events": orphan_commit_events[:15],
            "final_jianpu": seq_to_readable_jianpu(np.asarray(henan842_traj["final_seq"])),
        },
    }

    # =========================================================================
    # Experiment 3: Paired Structured Inpainting (Bars 3-6) vs Exact 32-step Random
    # =========================================================================
    struct_mask_bool = np.zeros((test_arr.shape[0], SEQ_LEN), dtype=bool)
    struct_mask_bool[:, 16:48] = True  # Bars 3..6 (32 steps = 50%)

    struct_match_all, rand_match_all = [], []
    struct_corr_all, rand_corr_all = [], []
    struct_borrow_all, rand_borrow_all = [], []
    struct_batches, rand_batches = [], []
    struct_masked_batches, rand_masked_batches = [], []

    for s in SEEDS:
        rng_p = np.random.default_rng(s + 777)
        rand_mask_bool = np.zeros((test_arr.shape[0], SEQ_LEN), dtype=bool)
        for i in range(test_arr.shape[0]):
            cols = rng_p.choice(SEQ_LEN, size=32, replace=False)
            rand_mask_bool[i, cols] = True

        xm_struct = np.where(struct_mask_bool, MASK_ID, test_arr)
        xm_rand = np.where(rand_mask_bool, MASK_ID, test_arr)

        gen_s = torch.Generator(device=device).manual_seed(s + 900)
        gen_r = torch.Generator(device=device).manual_seed(s + 901)
        xr_struct = diffusion.reverse_sample(
            model, torch.from_numpy(xm_struct).long().to(device), t_start=25, temperature=0.9, generator=gen_s
        ).cpu().numpy()
        xr_rand = diffusion.reverse_sample(
            model, torch.from_numpy(xm_rand).long().to(device), t_start=25, temperature=0.9, generator=gen_r
        ).cpu().numpy()

        if s == 2026:
            npz_store["struct_masked"] = xm_struct
            npz_store["struct_recon"] = xr_struct
            npz_store["rand_paired_masked"] = xm_rand
            npz_store["rand_paired_recon"] = xr_rand

        ms = structured_borrowing_metrics(test_arr, xr_struct, xm_struct)
        mr = structured_borrowing_metrics(test_arr, xr_rand, xm_rand)
        struct_match_all.extend(ms["masked_token_match_arr"])
        rand_match_all.extend(mr["masked_token_match_arr"])
        struct_corr_all.extend(ms["contour_corr_arr"])
        rand_corr_all.extend(mr["contour_corr_arr"])
        struct_borrow_all.extend(ms["fourgram_borrow_arr"])
        rand_borrow_all.extend(mr["fourgram_borrow_arr"])
        struct_batches.append(xr_struct)
        rand_batches.append(xr_rand)
        struct_masked_batches.append(xm_struct)
        rand_masked_batches.append(xm_rand)

    struct_pool_rec = np.concatenate(struct_batches, axis=0)
    struct_pool_orig = np.tile(test_arr, (len(SEEDS), 1))
    struct_pool_mask = np.concatenate(struct_masked_batches, axis=0)
    rand_pool_rec = np.concatenate(rand_batches, axis=0)
    rand_pool_mask = np.concatenate(rand_masked_batches, axis=0)

    ms_pool = structured_borrowing_metrics(struct_pool_orig, struct_pool_rec, struct_pool_mask)
    mr_pool = structured_borrowing_metrics(struct_pool_orig, rand_pool_rec, rand_pool_mask)
    ms_ext = extended_metrics_from_batch(struct_pool_orig, struct_pool_rec, struct_pool_mask)
    mr_ext = extended_metrics_from_batch(struct_pool_orig, rand_pool_rec, rand_pool_mask)

    exp3 = {
        "structured_mid4": {
            "masked_token_match_mean": ms_pool["masked_token_match_mean"],
            "contour_corr_mean": ms_pool["contour_corr_mean"],
            "contour_corr_sounding": ms_ext["contour_corr_sounding"],
            "pentatonic_mean": ms_pool["pentatonic_mean"],
            "stepwise_ratio": ms_ext["stepwise_ratio"],
            "orphan_hold_ratio": ms_ext["orphan_hold_ratio"],
            "fourgram_borrow_mean": ms_pool["fourgram_borrow_mean"],
            "bar_borrow_mean": ms_pool["bar_borrow_mean"],
        },
        "paired_random_32": {
            "masked_token_match_mean": mr_pool["masked_token_match_mean"],
            "contour_corr_mean": mr_pool["contour_corr_mean"],
            "contour_corr_sounding": mr_ext["contour_corr_sounding"],
            "pentatonic_mean": mr_pool["pentatonic_mean"],
            "stepwise_ratio": mr_ext["stepwise_ratio"],
            "orphan_hold_ratio": mr_ext["orphan_hold_ratio"],
            "fourgram_borrow_mean": mr_pool["fourgram_borrow_mean"],
            "bar_borrow_mean": mr_pool["bar_borrow_mean"],
        },
        "wilcoxon_tests": {
            "masked_token_match_struct_vs_rand": wilcoxon_signed_rank(np.array(struct_match_all), np.array(rand_match_all)),
            "contour_corr_struct_vs_rand": wilcoxon_signed_rank(np.array(struct_corr_all), np.array(rand_corr_all)),
        },
    }

    # =========================================================================
    # Experiment 4: Bigram Transition TV, Bar-8 Cadence, Debiased Motif Rate
    # =========================================================================
    _, test_bigram = compute_bigram_tv(test_arr, np.zeros((12, 12)))
    train_bigram_tv, _ = compute_bigram_tv(train_arr, test_bigram)
    train_cadence = compute_cadence_dist(train_arr)
    train_motif_deb = debiased_motif_rep_rate(train_arr)

    trans_rows = []
    # t=0
    trans_rows.append(
        {
            "t": 0,
            "noise_pct": 0.0,
            "bigram_tv_vs_test": 0.0,
            "bigram_tv_rand_vs_test": 0.0,
            "cadence": compute_cadence_dist(test_arr),
            "debiased_motif_rep_rate": round(debiased_motif_rep_rate(test_arr), 4),
            "debiased_motif_rand": round(debiased_motif_rep_rate(test_arr), 4),
        }
    )
    for t_val in STEPS_GRID:
        tvs, r_tvs = [], []
        m_debs, r_m_debs = [], []
        pool_rec = []
        for s in SEEDS:
            xr_np = recon_by_seed_t[(s, t_val)]
            xm_np = masked_by_seed_t[(s, t_val)]
            pool_rec.append(xr_np)
            # Random fill baseline
            rng_rf = np.random.default_rng(s + t_val * 31)
            rnd = xm_np.copy()
            m = rnd == MASK_ID
            rnd[m] = rng_rf.integers(0, MASK_ID, size=int(m.sum()))

            tv, _ = compute_bigram_tv(xr_np, test_bigram)
            rtv, _ = compute_bigram_tv(rnd, test_bigram)
            tvs.append(tv)
            r_tvs.append(rtv)
            m_debs.append(debiased_motif_rep_rate(xr_np))
            r_m_debs.append(debiased_motif_rep_rate(rnd))

        pooled = np.concatenate(pool_rec, axis=0)
        trans_rows.append(
            {
                "t": t_val,
                "noise_pct": round(100.0 * t_val / diffusion.T, 1),
                "bigram_tv_vs_test": round(float(np.mean(tvs)), 4),
                "bigram_tv_rand_vs_test": round(float(np.mean(r_tvs)), 4),
                "cadence": compute_cadence_dist(pooled),
                "debiased_motif_rep_rate": round(float(np.mean(m_debs)), 4),
                "debiased_motif_rand": round(float(np.mean(r_m_debs)), 4),
            }
        )

    exp4 = {
        "train_baseline": {
            "bigram_tv_vs_test": round(train_bigram_tv, 4),
            "cadence": train_cadence,
            "debiased_motif_rep_rate": round(train_motif_deb, 4),
        },
        "transition_and_cadence": trans_rows,
    }

    # Save .npz, summary JSON, and 4 figures
    np.savez_compressed(out_dir / "all_reconstructions.npz", **npz_store)
    summary = {
        "seeds": SEEDS,
        "num_test": int(test_arr.shape[0]),
        "num_train": int(train_arr.shape[0]),
        "exp1_scaling_and_priors": exp1,
        "exp2_sampler_ablation_and_pathology": exp2,
        "exp3_structured_inpainting": exp3,
        "exp4_transitions_cadence_motif": exp4,
    }
    (out_dir / "paper_supplements_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    make_figures(out_dir, exp1, exp2, exp3, exp4, npz_store, test_arr, train_arr)

    # Compact console print (excluding huge per-sample arrays)
    compact = {
        "gradient_summary": exp1["gradient_summary"],
        "theory_fit": exp1["theory_fit"],
        "pitch_distributions": exp1["pitch_distributions"],
        "ablation_t50": exp2["ablation_t50"],
        "henan842_left_neighbor": exp2["henan842_trajectory"]["left_neighbor_at_hold_commit"],
        "exp3_structured": exp3,
        "exp4_transitions": exp4,
    }
    print(json.dumps(compact, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
