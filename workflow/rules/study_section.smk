# Study-section mode (included from the Snakefile when study_section.enabled).
#
#   aims -> ss_similar  (Matchmaker similar grants + their study sections; no LLM)
#        -> ss_overlap  (embeddings + local LLM side-by-side; skipped if overlap.enabled false)
#        -> ss_sections (ranked study sections; stops here if the overlap gate says STOP)
#        -> ss_rosters  (checkpoint: rosters of the selected sections -> members.json)
#        -> ss_member   (one job per member: RePORTER profile, grants, PubMed papers)
#        -> ss_members  (members.md / members.tsv / unresolved.csv)
#
# Run only this part:  nih-reporter run CONFIG --target study_section
# (or: snakemake -s workflow/Snakefile --configfile CONFIG study_section)

from nih_reporter import studysection as ss_mod
from nih_reporter import overlap as ss_overlap_mod

SS = ss_mod.settings(config)
SS_DIR = ss_mod.out_dir(config)
SS_OVERLAP = bool(SS["overlap"].get("enabled", True))
SS_SECTIONS = SS_DIR / "sections" / "section_ranking.md"
SS_ROSTERS = bool(SS["roster"].get("enabled", True))
SS_MEMBERS_REPORT = SS_DIR / "members" / "members.md"


def ss_targets(wildcards=None):
    return [SS_MEMBERS_REPORT] if SS_ROSTERS else [SS_SECTIONS]


def ss_member_keys():
    roster = checkpoints.ss_rosters.get().output.members
    return [m["key"] for m in ss_mod.load_json(roster)["members"]]


def ss_member_record(key):
    roster = ss_mod.load_json(SS_DIR / "rosters" / "members.json")
    return next(m for m in roster["members"] if m["key"] == key)


wildcard_constraints:
    rvid="rv_[A-Za-z0-9_\\-]+",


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


checkpoint ss_rosters:
    input:
        ranking=SS_DIR / "sections" / "sections.json",
    output:
        members=SS_DIR / "rosters" / "members.json",
        report=SS_DIR / "rosters" / "rosters.md",
    params:
        cfg=json.dumps(SS["roster"], sort_keys=True),
    log:
        OUT / "logs" / "study_section" / "rosters.log",
    run:
        h = log_to(log[0])
        try:
            ss_mod.run_rosters(ss_mod.load_json(input.ranking), SS, SS_DIR)
        finally:
            release(h)


# One job per member. Reruns when that member's roster entry or the member settings change.
rule ss_member:
    input:
        roster=SS_DIR / "rosters" / "members.json",
    output:
        record=SS_DIR / "members" / "{rvid}" / "member.json",
        pubs=SS_DIR / "members" / "{rvid}" / "pubs.json",
        grants=SS_DIR / "grants" / "{rvid}.json",
    params:
        member=lambda wc: json.dumps({k: v for k, v in ss_member_record(wc.rvid).items() if k != "sections"},
                                     sort_keys=True),
        cfg=json.dumps({"members": SS["members"], "ncbi": {k: v for k, v in SS["ncbi"].items()}},
                       sort_keys=True),
    log:
        OUT / "logs" / "study_section" / "members" / "{rvid}.log",
    run:
        h = log_to(log[0])
        try:
            ss_mod.run_member(ss_member_record(wildcards.rvid), SS, SS_DIR, force=True)
        finally:
            release(h)


rule ss_members:
    input:
        roster=SS_DIR / "rosters" / "members.json",
        records=lambda wc: expand(SS_DIR / "members" / "{rvid}" / "member.json", rvid=ss_member_keys()),
    output:
        report=SS_MEMBERS_REPORT,
        table=SS_DIR / "members" / "members.tsv",
        unresolved=SS_DIR / "members" / "unresolved.csv",
    log:
        OUT / "logs" / "study_section" / "members.log",
    run:
        h = log_to(log[0])
        try:
            ss_mod.members_report(input.roster, SS_DIR)
        finally:
            release(h)
