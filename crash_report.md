# Crash Diagnosis — Multimodal RAG OOM on RTX PRO 2000 Laptop

**Date:** 2026-08-04
**Branch:** `multimodal_dev`
**Symptom:** `RAG_MODE = "multimodal"` crashes on every run.
**Status:** Root cause identified. No code changed — diagnosis only.

---

## 1. Hardware Budget

| Resource | Value |
|---|---|
| GPU | NVIDIA RTX PRO 2000 Blackwell Generation Laptop GPU |
| VRAM total | **7.96 GiB** (8151 MiB) |
| VRAM held by desktop/Teams at idle | ~0.75–1.0 GiB |
| **VRAM actually usable** | **~6.9 GiB** |
| System RAM | 63.4 GiB total, 48.1 GiB available |
| Driver / CUDA | 596.58 / CUDA 13.2, `torch 2.11.0+cu128`, `transformers 5.5.0` |
| `TdrDelay` | Not set → **Windows default 2 s driver timeout** |

## 2. Model Footprints (measured, not estimated)

| Component | Loaded by | VRAM (bf16) |
|---|---|---|
| ColQwen2-v1.0-hf retriever | `main.py:20` at startup | **4.11 GiB** |
| Qwen2.5-VL-**7B**-Instruct generator | `config.py:71` on first question | **15.45 GiB** |
| **Both resident simultaneously** | current design | **19.6 GiB** |
| Available | | **7.96 GiB** |

The generator alone is **2.2× total VRAM**. Both together are **2.8× over**.

---

## 3. Root Cause: Three Failures Stacked

### Failure 1 — The 7B generator does not fit, and Windows hides it

Loading `Qwen2.5-VL-7B-Instruct` exactly as `config.py:71` does produces contradictory
accounting:

```
torch.memory_allocated = 15.48 GiB    (all 729 tensors report device cuda:0)
torch.memory_reserved  = 15.62 GiB
nvidia-smi             =  7.8 GiB used / 57 MiB free
parameter histogram    = {'cuda:0': 729}
```

Both readings are correct. On Windows the **WDDM** driver model permits CUDA to
oversubscribe VRAM by silently paging allocations into system RAM. With 63 GiB of host
RAM available, the allocation **succeeds instead of raising `OutOfMemoryError`**.
`device_map="cuda"` reports every weight on `cuda:0` while roughly **7.7 GiB physically
resides in host RAM**, reached over the PCIe bus.

Consequences:

- Every forward pass touching paged weights crosses PCIe — 10–50× slowdown.
- With `TdrDelay` at the 2 s default, a stalled kernel can trip **Timeout Detection and
  Recovery**: the display driver resets and the process dies.
- On Linux this would have been a clean OOM at load time, making the problem obvious
  immediately. On Windows it silently degrades instead.

**Crash signature note:** a driver-reset / black-flicker / hard app death points at TDR.
A Python `torch.cuda.OutOfMemoryError` traceback points at Failure 3. Both are in play;
the traceback determines which fires first on your machine.

### Failure 2 — Both models are held resident and never released

- `main.py:20` (`_ = multimodal_models.colqwen2`) preloads the retriever at startup: 4.11 GiB.
- `chat.py:61` (`multimodal_models.gen_model`) loads the generator on the first question: 15.45 GiB.
- The singleton at `config.py:40` caches both in `_colqwen2` / `_gen_model` and never frees either.

After the generator loads, VRAM sits at **57 MiB free** — before any real work begins.

Retrieval and generation are **strictly sequential**: retrieval selects pages, then
generation consumes them. They never need to be co-resident.

### Failure 3 — Retrieval embeds the entire corpus in a single forward pass

`retriever_multimodal.py:58-62` passes all **198 pages** to the processor and model at once.
Measured scaling with the retriever alone on an otherwise idle GPU:

| batch | peak total | activations | per page | VRAM free after |
|---:|---:|---:|---:|---:|
| 1 | 4.28 G | 0.16 G | 166 M | 2462 M |
| 2 | 4.43 G | 0.32 G | 163 M | 2166 M |
| 4 | 4.74 G | 0.62 G | 159 M | 1696 M |
| 8 | 5.34 G | 1.23 G | 157 M | 618 M |
| 16 | 6.56 G | 2.44 G | 156 M | **54 M** |

Cost is **linear at ~160 MiB per page with no plateau**. Extrapolating to the full corpus:

```
4.11 GiB weights + (198 × 160 MiB) = 34.4 GiB required
                                      7.96 GiB physical
                                    = 4.3× over budget
```

That is the retriever **alone**. With the generator also loaded there is nothing left at all.
The observed ceiling is **~14 pages**; the code requests 198.

This recurs on **every question** (`chat.py:80`) — no embeddings are cached, so the cost is
never amortized.

### Aggravating factor — fp32 pixel tensors

`ColQwen2Processor` emits `pixel_values` as `torch.float32` (13.4 MiB/page) while the model
runs in bf16:

```
pixel_values: shape=(1, 2976, 1176) dtype=torch.float32   → 13.4 MiB per page
vision grid:  t=1 h=62 w=48 → 2976 patches → 744 tokens after 2×2 merge
```

For 198 pages that is **~2.6 GiB of fp32 pixel data** before the forward pass starts.

---

## 4. Failure Sequence

1. Startup: ColQwen2 loads (4.11 GiB). 2.7 GiB free. **Succeeds.**
2. 198 PDF pages render to JPEG at 200 DPI. **Succeeds** (CPU only).
3. First question → `chat.py:61` loads the 7B generator. Needs 15.45 GiB with 2.7 GiB
   physically free. WDDM pages ~13 GiB to host RAM. VRAM pinned at ~57 MiB.
   **Succeeds, but the GPU is now full and thrashing over PCIe.**
4. `chat.py:80` → `retriever.retrieve(all 198 images)` requests ~30 GiB of activations with
   ~0 MiB free. → **CUDA OOM, or TDR driver reset. This is the crash.**

---

## 5. VRAM-Aware Chunking — Viability

**Verdict: viable, and the numbers are unusually favorable.**

`torch.cuda.mem_get_info()` supplies free bytes at runtime; the measured constant supplies
the rest:

```
safe_batch = (free_bytes − weights − headroom) / 160 MiB
           = (7110 − 4210 − 512) MiB / 160 MiB
           ≈ 14 pages
```

This predicts the empirically observed 14–16 page wall, so the model is grounded rather than
guessed. 198 pages → ~15 sequential chunks.

**Why chunking works cleanly here:** the *activations* are enormous but the *embeddings* are
tiny. ColQwen2 emits 744 tokens × 128 dims per page = **186 KiB in bf16**, so the entire
198-page corpus is **~37 MiB of embeddings**. Chunk → concatenate → persist once to disk.

Per-query cost then collapses from ~34 GiB to a single query embedding plus a scoring
matmul. The recurring OOM disappears.

### Important limitation

**Chunking resolves Failure 3 only.** It does nothing about 15.45 GiB of generator weights.
Necessary, not sufficient. Three changes address the remainder:

| Fix | Effect | Cost |
|---|---|---|
| **Free the retriever before loading the generator** (`del` + `empty_cache()`) | Reclaims 4.11 GiB | None — they are already sequential |
| **Qwen2.5-VL-7B in 4-bit NF4** | ~5.5 GiB — fits, tight | Some quality loss |
| **Qwen2.5-VL-3B in 4-bit** | ~2.8 GiB — comfortable with 3 pages of context | Smaller model |
| **Delegate generation to Ollama** | Manages its own offload; already a project dependency and already used by the text path | Different API surface |

---

## 6. Recommended Order of Work

1. **Cache page embeddings to disk** — one-time cost, ~37 MiB, removes the per-query
   re-embedding entirely. Largest single win.
2. **Chunk the embedding pass** using the runtime VRAM probe (~14 pages/batch).
3. **Release the retriever before loading the generator** — free, no quality impact.
4. **Reduce or relocate the generator** (4-bit, 3B, or Ollama) — required for generation to
   run at all on 8 GiB.
5. Optional: cast `pixel_values` to bf16 before transfer to drop ~2.6 GiB of host-side fp32.

---

## 7. Method

All figures measured on the target machine via read-only diagnostic scripts in the session
scratchpad (no project files modified):

- `diag_placement.py` — weight placement and WDDM oversubscription evidence
  (`nvidia-smi` vs `torch.memory_allocated` vs per-parameter device histogram).
- `diag_batch.py` — processor output shapes, then batch-size scaling of peak VRAM at
  batch ∈ {1, 2, 4, 8, 16} with OOM guards, extrapolated to the full 198-page corpus.

**Open item:** the crash signature was inferred from resource accounting, not from a captured
traceback. The actual error text distinguishes a retrieval-stage CUDA OOM from a TDR driver
reset and would confirm which fires first.
