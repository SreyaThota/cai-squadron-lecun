"""
torchtpu_hbm_indexer.py
Mission 09 - Part 3: Data & Payload Specialist
TorchTPU bfloat16 ColBERT MaxSim indexer & Epistemic Contradiction Resolver

Starship Operational Unit: USSE Noosphere Bridge Crew     Squadron: LeCun
Course: Conversational AI - Winter Semester 2026/27
Subsystem 09: Intergalactic Relay Router & TorchTPU Adaptive Indexer

What this file delivers (see ps09 brief, Part 3)
------------------------------------------------
1. TorchTPUHBMIndexer   pins L2-normalised document token embeddings in device memory as one
       padded bfloat16 tensor [M docs, L_max tokens, d] plus a boolean padding mask.
2. compute_maxsim       MaxSim(Q, D) = sum_i max_j  E_Qi . E_Dj^T  for ALL M documents with one
       batched  torch.einsum("id,mjd->mij", Q, D)  and a padding mask (padding can never win the max).
3. EpistemicContradictionResolver
       W(c) = a_auth * Authority(c) + (1 - a_auth) * exp(-lambda (T_curr - T_pub))
       plus a hard TEMPORAL SUPERSESSION rule: a claim published before a known event that
       invalidated its stance is demoted, which resolves the Sanduleak -69 202 / SN 1987A paradox.

Hardware. The device comes from get_compute_device() (torch_tpu -> cuda -> cpu). This file was
verified on CPU: torch_tpu and a TPU were not available in the build environment, so the TPU
code path (torch.device("tpu")) is untested here. bfloat16 runs on all three devices.

Embeddings. ColBERT needs a trained token encoder; none is aboard, so token vectors are a
deterministic stand-in (sum of seeded random vectors of the token's character trigrams, L2
normalised) which makes similarly spelled tokens similar. The MaxSim math is the real thing.

Run
---
    python torchtpu_hbm_indexer.py

Memorizable patterns
--------------------
* Single-vector search squashes a document to one point. ColBERT keeps one vector per TOKEN and
  scores "for every query word, how well does its best-matching document word fit?", then adds
  those up. That is a sum of maxes: each query word gets to vote for its best partner.
* The einsum builds a score cube [docs, query tokens, doc tokens]; max over the last axis, sum over
  the middle one. Padding must be masked BEFORE the max, otherwise zeros can beat negative cosines.
* bfloat16 keeps float32's range but only ~3 significant digits: fine for ranking, so memory halves
  (16 GB HBM holds twice the index) and the systolic arrays run at full rate.
"""
from __future__ import annotations

import math
import re
import time
import zlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from adaptive_rag_tpu_router import get_compute_device

EMB_DIM = 128
TOKEN = re.compile(r"[a-z0-9]+")


# ----------------------------------------------------------------------------- embeddings
_VEC_CACHE: Dict[str, np.ndarray] = {}


def _gram_vec(g: str) -> np.ndarray:
    v = _VEC_CACHE.get(g)
    if v is None:
        v = np.random.default_rng(zlib.crc32(g.encode())).standard_normal(EMB_DIM).astype(np.float32)
        _VEC_CACHE[g] = v
    return v


def token_embedding(tok: str) -> np.ndarray:
    s = f"#{tok}#"
    v = np.sum([_gram_vec(s[i:i + 3]) for i in range(max(1, len(s) - 2))], axis=0)
    return v / (np.linalg.norm(v) + 1e-9)


def embed_tokens(text: str) -> np.ndarray:
    toks = TOKEN.findall(text.lower()) or ["#"]
    return np.stack([token_embedding(t) for t in toks]).astype(np.float32)


# ----------------------------------------------------------------------------- indexer
class TorchTPUHBMIndexer:
    def __init__(self, device: Optional[torch.device] = None, dtype: torch.dtype = torch.bfloat16):
        self.device = device or get_compute_device()[0]
        self.dtype = dtype
        self.docs: List[str] = []
        self.D: Optional[torch.Tensor] = None      # [M, L_max, d]  (pinned in device memory)
        self.mask: Optional[torch.Tensor] = None   # [M, L_max] True = real token

    def index_documents(self, docs: Sequence[str]) -> None:
        self.docs = list(docs)
        embs = [embed_tokens(d) for d in docs]
        lmax = max(e.shape[0] for e in embs)
        D = np.zeros((len(embs), lmax, EMB_DIM), dtype=np.float32)
        M = np.zeros((len(embs), lmax), dtype=bool)
        for i, e in enumerate(embs):
            D[i, : len(e)] = e
            M[i, : len(e)] = True
        self.set_tensors(torch.from_numpy(D), torch.from_numpy(M))

    def set_tensors(self, D: torch.Tensor, mask: torch.Tensor) -> None:
        D = torch.nn.functional.normalize(D.float(), dim=-1) * mask.unsqueeze(-1)   # unit tokens, zero padding
        self.D = D.to(self.device, self.dtype)
        self.mask = mask.to(self.device)

    @property
    def hbm_bytes(self) -> int:
        return self.D.numel() * self.D.element_size()

    def encode_query(self, query: str) -> torch.Tensor:
        return torch.from_numpy(embed_tokens(query)).to(self.device, self.dtype)

    def compute_maxsim(self, Q: torch.Tensor) -> torch.Tensor:
        """Q: [Lq, d] unit rows -> MaxSim score per document, shape [M] (float32)."""
        sim = torch.einsum("id,mjd->mij", Q.to(self.device, self.dtype), self.D)   # [M, Lq, Lmax] in bf16
        sim = sim.float().masked_fill(~self.mask.unsqueeze(1), float("-inf"))       # padding never wins
        return sim.max(dim=-1).values.sum(dim=-1)                                   # sum_i max_j

    def search(self, query: str, k: int = 3) -> List[Tuple[int, float]]:
        s = self.compute_maxsim(self.encode_query(query))
        top = torch.topk(s, min(k, len(self.docs)))
        return [(int(i), float(v)) for v, i in zip(top.values.cpu(), top.indices.cpu())]


def maxsim_reference(Q: np.ndarray, D_list: Sequence[np.ndarray]) -> np.ndarray:
    """Plain float64 double loop: the definition, no tricks."""
    out = []
    for D in D_list:
        s = 0.0
        for q in Q:
            s += max(float(q.astype(np.float64) @ d.astype(np.float64)) for d in D)
        out.append(s)
    return np.array(out)


# ----------------------------------------------------------------------------- contradictions
@dataclass
class Claim:
    text: str
    source: str
    authority: float            # 0..1
    pub_year: int
    subject: str                # claims about the same subject compete
    stance: str                 # what the claim asserts about the subject


@dataclass
class Resolution:
    subject: str
    winner: Claim
    ranked: List[Tuple[Claim, float, float, bool]]   # (claim, W raw, W final, superseded)
    explanation: str = ""


class EpistemicContradictionResolver:
    def __init__(self, alpha_auth: float = 0.6, lam: float = 0.02, t_curr: int = 2026, supersede_factor: float = 0.25):
        self.alpha, self.lam, self.t_curr, self.sf = alpha_auth, lam, t_curr, supersede_factor

    def weight(self, c: Claim) -> float:
        return self.alpha * c.authority + (1 - self.alpha) * math.exp(-self.lam * (self.t_curr - c.pub_year))

    def resolve(self, claims: Sequence[Claim], events: Optional[Dict[str, Tuple[int, str]]] = None) -> List[Resolution]:
        """events: {subject: (event_year, outdated_stance)}; a claim with that stance published
        BEFORE event_year describes a world the event ended, so it is superseded."""
        events = events or {}
        by_subject: Dict[str, List[Claim]] = {}
        for c in claims:
            by_subject.setdefault(c.subject, []).append(c)
        out = []
        for subj, group in by_subject.items():
            rows = []
            for c in group:
                raw = self.weight(c)
                sup = False
                if subj in events:
                    yr, stale = events[subj]
                    sup = c.stance == stale and c.pub_year < yr
                rows.append((c, raw, raw * (self.sf if sup else 1.0), sup))
            rows.sort(key=lambda r: -r[2])
            win = rows[0]
            why = (f"'{win[0].source}' wins with W = {win[2]:.3f}"
                   + "; " + "; ".join(f"'{r[0].source}' {'superseded (' + str(r[0].pub_year) + ' < event)' if r[3] else 'W = %.3f' % r[2]}"
                                      for r in rows[1:]))
            out.append(Resolution(subj, win[0], rows, why))
        return out


# =============================================================================
# Tests
# =============================================================================
def _ok(m): print(f"[PASS] {m}")


DOCS = [
    "SN 1987A neutrino burst reached Earth three hours before the optical brightening",
    "The Tarantula Nebula hosts the R136 super-star cluster with intense ultraviolet flux",
    "The progenitor Sanduleak was a blue supergiant that collapsed in 1987",
    "Crew galley stores freeze-dried meals and water recyclers",
    "Hull plating withstands micrometeorite impacts",
]


def test_maxsim_matches_reference(idx: TorchTPUHBMIndexer) -> None:
    q = "neutrino burst reached Earth"
    Qn = embed_tokens(q)
    ref = maxsim_reference(Qn, [embed_tokens(d) for d in DOCS])
    got = idx.compute_maxsim(idx.encode_query(q)).cpu().numpy()
    err = np.abs(got - ref).max()
    assert err < 0.05 * Qn.shape[0], err
    assert list(np.argsort(-got)) == list(np.argsort(-ref))
    _ok(f"bf16 einsum MaxSim == float64 loop: max abs error {err:.4f} over {Qn.shape[0]} query tokens "
        f"(~3 significant digits), identical ranking")


def test_padding_invariance() -> None:
    a = TorchTPUHBMIndexer(); a.index_documents(DOCS[:2])
    b = TorchTPUHBMIndexer(); b.index_documents(DOCS[:2] + ["x " * 80])   # forces a much larger L_max
    q = a.encode_query("ultraviolet flux Tarantula")
    sa, sb = a.compute_maxsim(q)[:2].cpu(), b.compute_maxsim(q)[:2].cpu()
    assert torch.allclose(sa, sb, atol=1e-6), (sa, sb)
    # masking matters: a negative-cosine doc must not be rescued by zero padding
    D = torch.tensor([[[-1.0, 0.0], [0.0, 0.0]]]); m = torch.tensor([[True, False]])
    ix = TorchTPUHBMIndexer(dtype=torch.float32); ix.set_tensors(D, m)
    s = ix.compute_maxsim(torch.tensor([[1.0, 0.0]]))
    assert abs(float(s) - (-1.0)) < 1e-6, float(s)
    _ok("padding mask: scores independent of L_max; a doc whose only real token has cosine -1 scores -1, not 0 "
        "(unmasked zero padding would give 0)")


def test_ranking_and_self_match(idx: TorchTPUHBMIndexer) -> None:
    for q, want in [("neutrino burst reached Earth", 0), ("R136 ultraviolet flux", 1), ("freeze-dried meals", 3)]:
        top = idx.search(q, 1)[0][0]
        assert top == want, (q, top)
    q = DOCS[2]
    s = idx.compute_maxsim(idx.encode_query(q)).cpu()
    n = embed_tokens(q).shape[0]
    assert int(s.argmax()) == 2 and abs(float(s[2]) - n) < 0.02 * n
    _ok(f"retrieval: 3/3 queries rank the right doc first; a doc queried with itself scores {float(s[2]):.2f} ~ |Q| = {n}")


def test_memory_and_speed() -> None:
    N, L = 2000, 48
    g = torch.Generator().manual_seed(0)
    D = torch.randn(N, L, EMB_DIM, generator=g)
    mask = torch.ones(N, L, dtype=torch.bool)
    Q = torch.nn.functional.normalize(torch.randn(8, EMB_DIM, generator=g), dim=-1)
    rows = []
    for dt in (torch.float32, torch.bfloat16):
        ix = TorchTPUHBMIndexer(dtype=dt); ix.set_tensors(D, mask)
        ix.compute_maxsim(Q)
        t0 = time.perf_counter()
        for _ in range(5):
            s = ix.compute_maxsim(Q)
        ms = (time.perf_counter() - t0) / 5 * 1e3
        rows.append((dt, ix.hbm_bytes, ms, s))
    (_, b32, m32, s32), (_, b16, m16, s16) = rows
    assert b16 * 2 == b32
    rel = float((s16.cpu() - s32.cpu()).abs().max() / s32.abs().max())
    assert rel < 0.02
    dev = TorchTPUHBMIndexer().device
    print(f"       device = {dev} | index {N} docs x {L} tokens x {EMB_DIM} dims | |Q| = 8")
    print(f"       float32: {b32/1e6:6.1f} MB  {m32:7.2f} ms/query | bfloat16: {b16/1e6:6.1f} MB  {m16:7.2f} ms/query "
          f"| max rel score diff {rel:.4f}")
    _ok("bfloat16 halves the pinned index (exactly 2x smaller) with <2% score difference; "
        "speed on CPU is NOT representative of TPU systolic arrays")


def test_resolver() -> None:
    catalog = Claim("Sanduleak -69 202 is an intact blue supergiant.", "Pre-1987 Milky Way star catalog",
                    0.75, 1983, "sanduleak_state", "intact")
    telemetry = Claim("Sanduleak -69 202 exploded as SN 1987A; the progenitor is gone.", "SN 1987A neutrino/optical telemetry",
                      0.90, 1987, "sanduleak_state", "exploded")
    ev = {"sanduleak_state": (1987, "intact")}
    r = EpistemicContradictionResolver().resolve([catalog, telemetry], ev)[0]
    assert r.winner is telemetry
    W_cat, W_tel = r.ranked[1][1], r.ranked[0][1]
    # worked numbers: 0.6*0.75 + 0.4*exp(-0.02*43) = 0.619 ; 0.6*0.90 + 0.4*exp(-0.02*39) = 0.723
    assert abs(W_cat - 0.6190) < 5e-4 and abs(W_tel - 0.7234) < 5e-4, (W_cat, W_tel)
    _ok(f"resolver worked example: W(catalog) = 0.6x0.75 + 0.4xe^(-0.02x43) = {W_cat:.3f}; "
        f"W(telemetry) = 0.6x0.90 + 0.4xe^(-0.02x39) = {W_tel:.3f} -> telemetry wins")
    # stress case: an over-trusted catalog (authority 0.95) beats the telemetry on W alone ...
    strong = Claim(catalog.text, catalog.source, 0.95, 1983, "sanduleak_state", "intact")
    w_only = EpistemicContradictionResolver().resolve([strong, telemetry])[0]
    assert w_only.winner is strong, "expected authority to win without the supersession rule"
    # ... and the temporal-supersession rule corrects it
    fixed = EpistemicContradictionResolver().resolve([strong, telemetry], ev)[0]
    assert fixed.winner is telemetry and fixed.ranked[1][3] is True
    _ok("stress case: with authority 0.95 the catalog wins on W alone (wrong); supersession (published 1983 < event 1987, "
        "stance 'intact') demotes it x0.25 and telemetry wins")
    print(f"       {fixed.explanation}")


def main() -> None:
    bar = "=" * 92
    dev, name = get_compute_device()
    print(f"{bar}\nUSSE NOOSPHERE - SUBSYSTEM 09: INTERGALACTIC RELAY ROUTER & TORCHTPU ADAPTIVE INDEXER\n"
          f"Role Deliverable: Part 3 - Data & Payload Specialist (bfloat16 ColBERT MaxSim, Contradiction Resolver)\n"
          f"Compute device: {name}\n{bar}\n")
    idx = TorchTPUHBMIndexer(); idx.index_documents(DOCS)
    test_maxsim_matches_reference(idx); test_padding_invariance(); test_ranking_and_self_match(idx)
    test_memory_and_speed(); test_resolver()
    print(f"\n[SUCCESS] Subsystem 09 TorchTPU HBM indexer validated on {name}.\n{bar}")


if __name__ == "__main__":
    main()
