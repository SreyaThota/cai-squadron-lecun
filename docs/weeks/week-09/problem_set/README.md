# Mission 09 — The Tarantula Relay & The TorchTPU Epistemic Router

**Squadron LeCun** · Conversational AI, Winter Semester 2026/27 · USSE Noosphere, Subsystem 09

| File | Station |
|---|---|
| `adaptive_rag_tpu_router.py` | Part 1 — Adaptive RAG router & TorchTPU dispatcher |
| `crag_selfrag_protocol.py` | Part 2 — CRAG + Self-RAG |
| `torchtpu_hbm_indexer.py` | Part 3 — bfloat16 ColBERT MaxSim indexer + contradiction resolver |
| `route_hijack_sentinel.py` | Part 4 — route-hijack firewall + Jaccard sponge guard |
| `run_mission09.py` | Squadron integration run |
| `mission-09-doc.md` / `.pdf` | Part 5 documentation (Moodle PDF) |
| `run_output.txt` | Output of all five runs (CPU fallback) |

Run any file with `python <file>` (needs `torch`, `numpy`). Verified on CPU; the `torch_tpu` path is not yet tested on a TPU. See section 1 of the doc for what is real and what is simulated.
