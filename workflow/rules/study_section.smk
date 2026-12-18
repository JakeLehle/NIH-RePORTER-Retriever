# Study-section mode (included from the Snakefile when study_section.enabled).
#
#   aims -> ss_similar  (Matchmaker similar grants + their study sections; no LLM)
#        -> ss_overlap  (embeddings + local LLM side-by-side; skipped if overlap.enabled false)
#        -> ss_sections (ranked study sections; stops here if the overlap gate says STOP)
#
# Run only this part:  nih-reporter run CONFIG study_section
# (or: snakemake -s workflow/Snakefile --configfile CONFIG study_section)

from nih_reporter import studysection as ss_mod
from nih_reporter import overlap as ss_overlap_mod

SS = ss_mod.settings(config)
SS_DIR = ss_mod.out_dir(config)
SS_OVERLAP = bool(SS["overlap"].get("enabled", True))
SS_SECTIONS = SS_DIR / "sections" / "section_ranking.md"


def ss_targets(wildcards=None):
    return [SS_SECTIONS]


rule study_section:
    input:
        ss_targets,


rule ss_similar:
    input:
        aims=SS.get("aims") or "STUDY_SECTION_AIMS_FILE_NOT_SET",
    output:
        similar=SS_DIR / "similar" / "similar_grants.json",
        text=SS_DIR / "similar" / "aims_extracted.txt",
    params:
        cfg=json.dumps(SS["similar"], sort_keys=True),
    log:
        OUT / "logs" / "study_section" / "similar.log",
    run:
        h = log_to(log[0])
        try:
            ss_mod.run_similar(read_document(input.aims), SS, SS_DIR)
        finally:
            release(h)


rule ss_overlap:
    input:
        similar=SS_DIR / "similar" / "similar_grants.json",
        text=SS_DIR / "similar" / "aims_extracted.txt",
    output:
        result=SS_DIR / "overlap" / "overlap.json",
        report=SS_DIR / "overlap" / "overlap_report.md",
    params:
        cfg=json.dumps({"overlap": SS["overlap"], "embed_model": SS["embed_model"],
                        "llm": json.loads(summarize_content_cfg()).get("ollama")}, sort_keys=True),
    log:
        OUT / "logs" / "study_section" / "overlap.log",
    resources:
        ollama=1,
    run:
        h = log_to(log[0])
        try:
            client = OllamaClient.from_config(SUMMARIZE_CFG.get("ollama") or {})
            ss_mod.run_overlap(ss_mod.load_json(input.similar), Path(input.text).read_text(), SS, SS_DIR, client)
        finally:
            release(h)


rule ss_sections:
    input:
        similar=SS_DIR / "similar" / "similar_grants.json",
        overlap=[SS_DIR / "overlap" / "overlap.json"] if SS_OVERLAP else [],
    output:
        ranking=SS_DIR / "sections" / "sections.json",
        table=SS_DIR / "sections" / "section_ranking.csv",
        report=SS_SECTIONS,
    params:
        cfg=json.dumps(SS["sections"], sort_keys=True),
    log:
        OUT / "logs" / "study_section" / "sections.log",
    run:
        h = log_to(log[0])
        try:
            ov = ss_overlap_mod.check_gate(input.overlap[0]) if input.overlap else None
            ss_mod.run_sections(ss_mod.load_json(input.similar), SS, SS_DIR, ov)
        finally:
            release(h)
