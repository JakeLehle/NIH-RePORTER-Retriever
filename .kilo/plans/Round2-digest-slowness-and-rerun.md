# Round 2 — Digest slowness diagnosis + rerun plan

Hand-off: this run is pausing because the Phase‑2 digest loop is too slow for the
remaining job time. Code is untouched (only `config/config.yaml` edited by the user
to qwen3.8:27b, and `config/config_matchmaker.yaml` added). All Phase 0 + Phase 1
artifacts are written; digest caching is active, so a rerun after the code change
only re‑digests what needs re‑digesting.

## What we've done so far

- Pulled upstream (`d8551a0 → 51ead73`): `documents.py` (txt/docx/pdf reader),
  `upper_quartile` selection, `nih-reporter models`, per‑grant digest cache.
- Env synced (pypdf 7.2.0, python-docx 1.2.0); **pytest 39/39** green;
  `nih-reporter models` healthy.
- Created `config/config_matchmaker.yaml` on top of the pulled config;
  `output_dir: results_mm` (Round‑1 `results/` untouched — Round‑1 md5s captured).
- **Matchmaker (Phase 0)** live call succeeded. Selected officers (7, from 109 ranked):

  | Rank | Officer | Institute | Matched | Grants fetched |
  |---:|---|---|---:|---:|
  | 1 | Svetlana Kotliarova | NINDS | 4 | 104 |
  | 2 | Zhong Chen | NIDCR | 18 | 96 |
  | 3 | Connie Sommers | NCI | 4 | 84 |
  | 4 | Purevdorj Olkhanud | NCI | 5 | 78 |
  | 5 | Min‑Kyung H Song | NCI | 7 | 75 |
  | 6 | Leah Hubbard | NCI | 5 | 17 |
  | 7 | Wendy Wang | NCI | 4 | 13 |

  **7 portfolios / 467 grants / $307,363,071 latest‑FY. `manifest.json status: ok`
  with 0 errors, 0 warnings.**

- **Phase 2 (summarize) partially done** when paused:
  - `results_mm/summaries/po_hubbard_leah.{md,json}` ✅
  - `results_mm/summaries/po_song_min_kyung.{md,json}` ✅
  - `results_mm/summaries/cache/qwen3.8_27b/` — **92 digest JSON files** (safe to reuse
    if the code change doesn't alter `client.options`).
  - Not started: Kotliarova (104), Chen (96), Sommers (84), Olkhanud (78), Wang (13).

## Why digests are taking ~25–30s each (evidence)

Observed from `results_mm/logs/summarize/*.log`:

- **Hubbard** 17/17: **median 22s/digest**, range 15–40s.
- **Song** 75/75: **median 26s/digest**, **p90 166s, max 274s**, **14 digests >60s**,
  no retries, no errors.
- 467 grants × ~25s ≈ **~3h floor for digests alone** (plus 7 syntheses). That is
  already the entire remaining job time budget, and the slow tail makes it worse.

Real‑grant A/B on the actual pipeline endpoint (`/api/chat`, `qwen3.8:27b`,
`format: json`, real NIH abstract ~2.5k chars):

| Configuration | Median | Output | All 8 keys |
|---|---:|---:|:---:|
| Default (thinking ON) | **29.0s** | 4969 ch | ✅ |
| **Body `"think": false`** | **13.5s** | 3302 ch | ✅ |
| `options.chat_template_kwargs.enable_thinking=false` | 29.2s | 4964 ch | ✅ |

**Root causes (ranked by impact):**

1. **`qwen3.8` thinking mode ON** is the dominant cost. Qwen3.8 is a reasoning
   model whose default is to emit a `<thinking>` block before the answer — the
   pipeline strips it with `THINK_RE` (`llm.py:93`) but **still spends the time
   generating it**. On a real digest, thinking ON = 29.0s, thinking OFF = 13.5s —
   a **~2.1x** saving. (This is what pushed digests from ~llama3.1:8b territory
   up into "3x slower" territory.) Critically, on this Ollama build the documented
   `options.chat_template_kwargs.enable_thinking=false` does **not** take effect
   (29.2s ≈ ON); only the body‑level `"think": false` field actually disabled it.

2. **Serial execution** — `nih-reporter run … --cores 1`, `resources ollama=1`.
   One LLM call per grant, back‑to‑back. Even the fast path is ~3h.

3. **`num_ctx: 128768`** — a large KV reservation on a GPU that barely holds the
   27B Q4_K_M (24.7 GB) weights. My A/B showed context size barely moves per‑digest
   time (warm: 14.3s at 32k vs 14.5s at 128k), so it's not the headline — but a
   huge KV reservation plus a live model on a shared GPU plausibly explains the
   **60–274s slow tail** (transient GPU/memory pressure). `128768` is also an odd
   number — almost certainly a typo for `131072` (128k). Digests use ~600–1000
   input tokens + ~600 output tokens; **32768 is already ~30× headroom** and is
   what Round 1 ran with.

4. **Shared V100S‑32GB GPUs** (2×, ~14–16 GB already used at the samples taken;
   33–54% util at sample). Not the main cause, contributes to the tail.

## Recommended code changes (for the other coding session)

All changes are in `nih_reporter/`; the cache key (`summarize.py:98`) is
`sha256([client.model, client.options, prompt.digest, fields])`.

### 1. Disable thinking for the extraction call (biggest win, ~2x)

`nih_reporter/llm.py` — `OllamaClient.__init__` and `.chat()`:

```python
def __init__(self, ..., think: bool = True, ...):
    ...
    self.think = think          # Qwen3 / DeepSeek "thinking" toggle

class OllamaClient._chat:
    payload: dict[str, Any] = {
        "model": self.model,
        "messages": [...],
        "stream": False,
        "options": self.options,
        "keep_alive": self.keep_alive,
    }
    if json_mode:
        payload["format"] = "json"
    if not self.think:
        payload["think"] = False     # body-level; the only form that worked on
                                     # this Ollama build; chat_template_kwargs is
                                     # ignored by the installed server
```

And `.from_config`:

```python
think=bool(cfg.get("think", True)),
```

`config_matchmaker.yaml`:

```yaml
summarize:
  ollama:
    model: qwen3.8:27b
    num_ctx: 32768          # was 128768
    think: false            # NEW - kills the reasoning path (validated: 29s -> 13.5s)
```

> **Cache caveat** — if you fold `think` into `self.options` instead of a separate
> body field, **every one of the 92 cached digests invalidates** (their cache key
> includes `client.options`) and the whole re‑digest starts over. Keeping `think`
> as a distinct client attribute avoids that.

### 2. Drop `num_ctx` to 32768

Only frees KV headroom / reduces slow‑tail risk; A/B showed no per‑call win.
Do this anyway — `128768` is overkill and a probable typo.

### 3. Officer cutoff — "top 10%" instead of "top 25%"

Current `upper_quartile` is a **25th‑percentile‑of‑eligible‑with‑2+** (22 officers
in the live pool). We overrode to `min_projects=4` (7 officers, count ≥4). To
express "top 10% of the officers above the min‑projects bar" as a first‑class
method, add to `matchmaker.py`:

```python
METHODS = ("top_percent", "upper_quartile", "knee", "above_median",
           "min_projects", "top_n", "coverage")

# In select_officers, before the existing branches:
elif method == "top_percent":
    pct = float(value or 0.10)
    eligible = sorted([c for c in counts if c >= min_projects], reverse=True)
    if not eligible:
        t, why = max(min_projects, 1), "no officers above min_projects"
    else:
        k = max(1, round(pct * len(eligible)))
        t = eligible[k - 1]
        why = (f"top {k} of {len(eligible)} officers above the {min_projects}‑grant "
               f"floor ({pct:.0%}); threshold >= {t} (ties kept)")
```

`config_matchmaker.yaml` (rerun now, keep the proven 7‑officer set):

```yaml
matchmaker:
  selection:
    method: top_percent   # NEW - top 10% of officers with >=4 matched grants
    value: 0.10
    min_projects: 4
```

For the current pool (7 officers with ≥4 grants, 22 with ≥2), `top 10%` of ≥4 is
1; you'd want `min_projects: 2` (top 10% of 22 = 2). If "top ~7" is the intent,
**the simplest, proven config is `method: min_projects, value: 4`** — that is
exactly what we ran and got 7 officer summaries with 0 errors. Recommend keeping
that for the immediate rerun and adding `top_percent` as a future option.

### 4. (Optional, biggest structural win) Parallelize or batch digests

`llm.py` already uses one HTTP session; the workflow calls it serially under
`--resources ollama=1`. Two options, in order of least risk:

- **`--cores 2 --resources ollama=2`** — two concurrent digest streams through the
  same Ollama (Ollama does its own token batching). Should roughly halve Phase 2.
  Requires confirming no OOM; the 24.7 GB Q4 weights + 32k KV on a 32 GB V100 leaves
  little headroom but Round 1 already proved one model runs concurrently with the
  fetch workers.
- **Batch N grants per prompt** in `summarize.py:summarize_portfolio` — e.g. 3–4
  grants in one `/api/chat` call returns a JSON array. Cuts call count 3–4× and is
  robust to GPU pressure. More invasive, needs prompt update + parser tolerance.

## Rerun checklist (once the change is in)

1. `pytest tests/` **must pass** after any code change.
2. `nih-reporter models` still shows `qwen3.8:27b` (or the new model) healthy.
3. Optional: `nih-reporter matchmaker config/specific_aims.pdf --max-officers 5
   --out-dir results_mm_preview_rerun` — re‑checks the officer list before
   committing the long run. Expected: 7 officers, ≥4 matched grants.
4. `nih-reporter run config/config_matchmaker.yaml --cores 1 2>&1` (or `--cores 2`
   if you want option 4). **Waits are all checkpointed + cache‑keyed; digests
   already in `results_mm/summaries/cache/qwen3.8_27b/` are reused unless the
   cache key changes.**
5. Validation:
   - `results_mm/summaries/po_*.md` present for all 7 officers.
   - Each has the 5 required `## ` + a `## Appendix` table with **one row per
     grant** (96/104/84/78/75/17/13).
   - `cited_ids_not_in_portfolio` **empty** in each `po_*.json` (or list any
     violations explicitly — Round 1 had `U01`/`UM1` false positives).
   - `results_mm/grants/manifest.json` `status: ok` (already true, re‑confirm).
   - Round‑1 `results/po_pazin_michael.md` md5 still
     `947457e5f2252b7c78fb9d2f532a8fb9…` (we recorded the full baseline).
6. Report card:
   - Per officer: grants, `total_award_latest_fy` (Ch $53.0M; Hub $36.1M;
     Kot $49.6M; Olk $57.0M; Som $47.4M; Song $55.5M; W.W. $8.8M).
   - `aims_extracted.txt` fidelity (5556 chars, HPV‑oropharyngeal‑cancer /
     APOBEC3A / mRNA neoantigen vaccine — matches your PDF).
   - Selection cutoff line from `selection.md`.

## What we can reuse immediately (no rework)

- `config/specific_aims.pdf` and `config/config_matchmaker.yaml` (as‑is; just add
  `think: false` + fix `num_ctx: 32768`).
- `results_mm/matchmaker/` (aims text, officer list, selection.md) — re‑use or
  regenerate cheaply (the API call is ~30s).
- `results_mm/grants/**` and `results_mm/tables/**` — **already fetched and
  validated**; `manifest.json` is `ok`.
- `results_mm/summaries/cache/qwen3.8_27b/` — 92 digests, reusable if the cache
  key is unchanged (see caveat above).
