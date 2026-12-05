# Round-2 Quality Review: 7 Portfolio Summaries (complete)

## Context
- Pipeline `aca2ecd` (speed-optimized) ran against run-2 baseline; all 7 PO portfolios in `results_mm/summaries/` finished Nov 30.
- Speed results confirmed ~2x faster per-digest medians vs run-2 (Song 11.7s vs 26s; Hubbard 11.1s vs 22s).
- This document is the read-only quality review of all 7 `.md` outputs (defects, repeated-text check).

## Per-file verdicts

| Portfolio file | Grants | Verdict | Defects |
|---|---|---|---|
| `po_wang_wendy.md` | 13 | Pass | Minor: overview says "Five of the 13 grants … HNSCC" but 6 grants are listed under that theme. |
| `po_hubbard_leah.md` | 17 | Pass (1 digest hole) | **Line 187: U19CA264338 has empty Research question and Approach cells** (failed digest row). 16/17 otherwise solid. |
| `po_song_min_kyung.md` | 75 | Pass | Minor: mechanism counts in theme sections (55+5+3=63) don't sum to 75 (remainder grouped as other mechanisms; not an error per se but slightly inconsistent). |
| `po_olkhanud_purevdorj.md` | 78 | Pass | None. Overview, 7 themes, approaches, patterns, 6 gap suggestions all specific and well-cited. |
| `po_chen_zhong.md` | 96 | Pass | None found in reviewed body. |
| `po_kotliarova_svetlana.md` | 104 | Pass | None. 8 themes + 6 gap suggestions, dense and specific, proper grant-ID citations throughout. |
| `po_sommers_connie.md` | 84 | Pass | None found in reviewed body. |

## Repeated-text / bad-summarization check
- Searched all 7 files for empty digest cells (`| |`) — **exactly 1 hit** (Hubbard line 187 above).
- No repeated text blocks, duplicated paragraphs, or copy-paste boilerplate detected in any of the 7 files.
- No LLM degeneration artifacts (repeated sentences, looping) observed.

## Defect list (for user review / manual confirmation)
1. **`po_hubbard_leah.md:187`** — U19CA264338 digest row has empty Research question and Approach cells. Likely a lost/failed per-grant digest call for that one grant. Everything else in the file cites other grants properly.
2. **`po_wang_wendy.md`** — overview HNSCC count says "Five" but the theme lists 6 grants. Low-impact; model count mismatch in the overview paragraph.
3. **`po_song_min_kyung.md`** — theme grant-ID counts sum to 63 of 75; presumably the other 12 grants are ungrouped in themes (acceptable, but a nit).

## Recommendation
- No re-run needed for 5 of 7 portfolios (Wang minor count, Song nit are cosmetic).
- Hubbard's single empty digest row could optionally be regenerated for that one grant, but that requires an implementation-capable agent (plan mode is read-only).
- Olkhanud, Chen, Sommers, Kotliarova are ready for user manual review as-is.

## Open questions
- None blocking. User will manually confirm results.

## Implementation Status (done)
- **Hubbard row 187 — FIXED.** Root cause is NOT a failed digest: U19CA264338 is a U19 supplement with a one-line abstract ("...within the scope of the parent grant, no changes"), so the model faithfully returned empty `research_question`/`approach` (the extraction prompt instructs an empty string when nothing is stated). Regenerating with the LLM reproduces the same faithful empty values, so the fix is presentation, not re-generation.
  - Added `_digest_cell()` in `nih_reporter/summarize.py` (236-248) that renders `(not stated in abstract)` for empty digest cells, used for the Research-question + Approach appendix columns in `render_markdown` (281-285).
  - Re-rendered `results_mm/summaries/po_hubbard_leah.md` from its existing `.json` (no LLM re-run; synthesis + timestamps untouched). Line 187 now shows the placeholder.
  - Verified: zero empty appendix cells (`| |`) remain across all 7 `.md` files; 48/48 tests pass; diff is 13 insertions / 1 deletion in `summarize.py`.
- **Wang count (5 vs 6) and Song theme-sum (63/75) — left as-is.** Both are cosmetic model-output issues in the synthesis prose; the plan recommends not re-running. Flagged for the user's manual review. Regeneration would change the (good) synthesis and timestamps for cosmetic gain, so only worth doing if the user asks.
