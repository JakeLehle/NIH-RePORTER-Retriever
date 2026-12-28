# Study-section mode (included from the Snakefile when study_section.enabled).
#
#   aims -> ss_similar  (Matchmaker similar grants + their study sections; no LLM)
#        -> ss_overlap  (embeddings + local LLM side-by-side; skipped if overlap.enabled false)
#        -> ss_sections (ranked study sections; stops here if the overlap gate says STOP)
#        -> ss_rosters  (checkpoint: rosters of the selected sections -> members.json)
#        -> ss_member   (one job per member: RePORTER profile, grants, PubMed papers)
#        -> ss_members  (members.md / members.tsv / unresolved.csv)
#   S3 (study_section.reviewers; needs Ollama):
#        -> ss_summary      (one per member: grants + papers -> reviewer summary)
#        -> ss_card_content -> ss_card_render -> ss_card_deck   (reviewer flashcards)
#        -> ss_atlas_add    -> ss_atlas_build                   (reviewer network + your aims)
#   S4 (study_section.fit; needs Ollama):
#        -> ss_aims -> ss_fit (one per member) -> ss_section_fit   (fit/section_fit.md)
#        -> ss_sweetspot (with Matchmaker POs + summaries in the same run: sweet_spot.html)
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
SS_REVIEWERS = SS_ROSTERS and ss_mod.reviewers_enabled(config)
SS_RV = SS["reviewers"]
SS_CARDS = SS_REVIEWERS and bool(SS_RV.get("cards", True))
SS_ATLAS = SS_REVIEWERS and bool(SS_RV.get("atlas", True))
SS_CARD_CFG = ss_mod.card_settings(config)
SS_ATLAS_CFG = ss_mod.atlas_settings(config, SS_DIR)
SS_IMAGES = SS_CARDS and illustrate.enabled(SS_CARD_CFG.get("image"))
SS_IMAGE_MANIFEST = SS_DIR / "cards" / "images" / "manifest.json"
SS_DECK = SS_DIR / "cards" / "deck.pdf"
SS_ATLAS_BUILD = SS_DIR / "atlas_added" / "build.json"
SS_FIT = SS_REVIEWERS and ss_mod.fit_enabled(config)
SS_SECTION_FIT = SS_DIR / "fit" / "section_fit.json"
SS_SWEET = (SS_FIT and MATCHMAKER and SUMMARIZE and bool(SS["sweet_spot"].get("enabled", True)))
SS_SWEET_HTML = SS_DIR / "sweet_spot.html"


def ss_stamp(stage):
    """Input for a stage's rule: the settings it should run with (studysection.settings_stamp)."""
    text = None
    if stage == "similar":
        aims = SS.get("aims")
        if not aims or not Path(aims).exists():
            return []
        try:
            text = read_document(aims)
        except Exception:                  # the rule itself reports an unreadable aims file
            return []
    return [ss_mod.settings_stamp(SS, SS_DIR, stage, text)]


def ss_prompt(block, key="prompt"):
    """A prompt file as a rule input, so editing the prompt reruns the rule (the LLM caches
    are keyed on the prompt text, so an unchanged prompt costs nothing)."""
    p = ss_mod.resolve_prompt(SS[block].get(key))
    return [p] if p.exists() else []


def ss_targets(wildcards=None):
    if not SS_ROSTERS:
        return [SS_SECTIONS]
    t = [SS_MEMBERS_REPORT]
    if SS_REVIEWERS:
        t.append(SS_DIR / "summaries" / "reviewers.done")
    if SS_CARDS:
        t.append(SS_DECK)
    if SS_ATLAS:
        t.append(SS_ATLAS_BUILD)
    if SS_FIT:
        t.append(SS_SECTION_FIT)
    if SS_SWEET:
        t.append(SS_SWEET_HTML)
    return t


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
        stamp=ss_stamp("similar"),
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
        stamp=ss_stamp("sections"),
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
        stamp=ss_stamp("roster"),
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
        stamp=ss_stamp("members"),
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


# ------------------------------------------------------------------ S3: reviewers (Ollama)

rule ss_summary:
    input:
        record=SS_DIR / "members" / "{rvid}" / "member.json",
        pubs=SS_DIR / "members" / "{rvid}" / "pubs.json",
        grants=SS_DIR / "grants" / "{rvid}.json",
    output:
        json=SS_DIR / "summaries" / "{rvid}.json",
        md=SS_DIR / "summaries" / "{rvid}.md",
    params:
        cfg=lambda wc: summarize_content_cfg() + json.dumps(
            {k: SS_RV.get(k) for k in ("prompt", "max_paper_chars")}, sort_keys=True),
    log:
        OUT / "logs" / "study_section" / "summaries" / "{rvid}.log",
    resources:
        ollama=1,
    run:
        h = log_to(log[0])
        try:
            client = OllamaClient.from_config(SUMMARIZE_CFG.get("ollama") or {})
            ss_mod.run_reviewer_summary(wildcards.rvid, SS, SS_DIR, config, client)
        finally:
            release(h)


rule ss_summaries:
    input:
        lambda wc: expand(SS_DIR / "summaries" / "{rvid}.json", rvid=ss_member_keys()),
    output:
        touch(SS_DIR / "summaries" / "reviewers.done"),


rule ss_card_content:
    input:
        summary=SS_DIR / "summaries" / "{rvid}.json",
    output:
        SS_DIR / "cards" / "{rvid}.json",
    params:
        cfg=lambda wc: summarize_content_cfg() + json.dumps(SS_CARD_CFG.get("reviewer_prompt") or ""),
    log:
        OUT / "logs" / "study_section" / "cards" / "{rvid}.log",
    resources:
        ollama=1,
    run:
        h = log_to(log[0])
        try:
            client = OllamaClient.from_config(SUMMARIZE_CFG.get("ollama") or {})
            ss_mod.run_reviewer_card(wildcards.rvid, SS_DIR, config, client)
        finally:
            release(h)


rule ss_card_images:
    input:
        lambda wc: [SS_DIR / "cards" / f"{k}.json" for k in ss_member_keys()],
    output:
        SS_IMAGE_MANIFEST,
    params:
        cfg=json.dumps(SS_CARD_CFG.get("image"), sort_keys=True),
    log:
        OUT / "logs" / "study_section" / "cards" / "images.log",
    resources:
        ollama=1,
        gpu=1,
    run:
        h = log_to(log[0])
        try:
            client = OllamaClient.from_config(SUMMARIZE_CFG.get("ollama") or {})
            illustrate.illustrate_safely(list(input), SS_DIR / "cards", SS_CARD_CFG.get("image"), client)
        finally:
            release(h)


def ss_render_inputs(wildcards):
    d = {"card": SS_DIR / "cards" / f"{wildcards.rvid}.json"}
    if SS_IMAGES:
        d["images"] = SS_IMAGE_MANIFEST
    return d


rule ss_card_render:
    input:
        unpack(ss_render_inputs),
    output:
        SS_DIR / "cards" / "{rvid}_front.png",
        SS_DIR / "cards" / "{rvid}_back.png",
        SS_DIR / "cards" / "{rvid}.pdf",
    run:
        card = pipeline.read_json(input.card)
        if SS_IMAGES:
            card = illustrate.merge_illustration(card, pipeline.read_json(input.images), SS_DIR / "cards")
        cards.render_cards([(card, SS_DIR / "cards" / wildcards.rvid)], CARD_SIZE)


def ss_card_files(keys):
    return [SS_DIR / "cards" / f"{k}{suffix}" for k in keys for suffix in ("_front.png", "_back.png", ".pdf")]


rule ss_card_deck:
    input:
        lambda wc: [SS_DIR / "cards" / f"{k}.json" for k in ss_member_keys()] + ss_card_files(ss_member_keys()),
    output:
        SS_DIR / "cards" / "deck.pptx",
        SS_DECK,
    run:
        items = []
        for k in ss_member_keys():
            stem = SS_DIR / "cards" / k
            items.append((pipeline.read_json(f"{stem}.json"),
                          {"front": Path(f"{stem}_front.png"), "back": Path(f"{stem}_back.png"),
                           "pdf": Path(f"{stem}.pdf")}))
        cards.build_deck(items, output[0], output[1])


# Reviewer network: one store per study-section run (study_section.atlas.path to share one),
# never mixed with the officer atlas. The aims text is embedded as a fixed "Your aims" node.
# The store keeps reviewers across runs: each build records who is on the latest roster and
# when, and retires people unseen for longer than study_section.atlas.retire allows.
def ss_atlas_add_inputs(wildcards):
    d = {"summary": SS_DIR / "summaries" / f"{wildcards.rvid}.json",
         "grant": SS_DIR / "grants" / f"{wildcards.rvid}.json",
         "pubs": SS_DIR / "members" / wildcards.rvid / "pubs.json"}
    if SS_CARDS:
        d["card"] = SS_DIR / "cards" / f"{wildcards.rvid}.json"
    if SS_IMAGES:
        d["images"] = SS_IMAGE_MANIFEST
    return d


rule ss_atlas_add:
    input:
        unpack(ss_atlas_add_inputs),
    output:
        SS_DIR / "atlas_added" / "{rvid}.json",
    params:
        cfg=json.dumps({k: SS_ATLAS_CFG.get(k) for k in ("path", "embed_model", "synthesis_weight")},
                       sort_keys=True),
    log:
        OUT / "logs" / "study_section" / "atlas" / "{rvid}.log",
    resources:
        atlas=1,
        ollama=1,
    run:
        h = log_to(log[0])
        try:
            client = OllamaClient.from_config(SUMMARIZE_CFG.get("ollama") or {})
            with nratlas.Atlas(SS_ATLAS_CFG["path"]) as store:
                res = store.add_summary(input.summary, SS_ATLAS_CFG, client, grant_path=input.grant,
                                        card_path=getattr(input, "card", None),
                                        image_manifest=getattr(input, "images", None), pubs_path=input.pubs)
            pipeline.write_json(res, output[0])
        finally:
            release(h)


rule ss_atlas_build:
    input:
        added=lambda wc: expand(SS_DIR / "atlas_added" / "{rvid}.json", rvid=ss_member_keys()),
        text=SS_DIR / "similar" / "aims_extracted.txt",
        roster=SS_DIR / "rosters" / "members.json",
    output:
        SS_ATLAS_BUILD,
    params:
        cfg=json.dumps(SS_ATLAS_CFG, sort_keys=True),
    log:
        OUT / "logs" / "study_section" / "atlas" / "build.log",
    resources:
        atlas=1,
        ollama=1,
    run:
        h = log_to(log[0])
        try:
            client = OllamaClient.from_config(SUMMARIZE_CFG.get("ollama") or {})
            text = Path(input.text).read_text() if SS_ATLAS_CFG.get("anchor") else None
            anchor = {"label": "Your aims", "text": text,
                      "description": "Your Specific Aims, embedded with the same model."} if text else None
            # who is on the latest roster and when; people unseen too long leave the network
            hist = nratlas.update_reviewer_history(SS_ATLAS_CFG["path"], ss_mod.load_json(input.roster),
                                                   SS_ATLAS_CFG.get("retire"))
            res = nratlas.build(SS_ATLAS_CFG["path"], SS_ATLAS_CFG, client, anchor=anchor)
            res["retired_now"] = hist["retired_now"]
            pipeline.write_json(res, output[0])
        finally:
            release(h)


# ------------------------------------------------------------------ S4: fit + sweet spot (Ollama)

rule ss_aims:
    input:
        text=SS_DIR / "similar" / "aims_extracted.txt",
        prompt=ss_prompt("fit", "aims_prompt"),
    output:
        SS_DIR / "fit" / "aims.json",
    params:
        cfg=json.dumps({"fit": SS["fit"], "embed": SS_ATLAS_CFG.get("embed_model") if SS_ATLAS else None},
                       sort_keys=True),
    log:
        OUT / "logs" / "study_section" / "fit" / "aims.log",
    resources:
        ollama=1,
    run:
        h = log_to(log[0])
        try:
            client = OllamaClient.from_config(SUMMARIZE_CFG.get("ollama") or {})
            ss_mod.run_aims(Path(input.text).read_text(), SS_DIR, config, client)
        finally:
            release(h)


def ss_fit_inputs(wildcards):
    d = {"aims": SS_DIR / "fit" / "aims.json", "summary": SS_DIR / "summaries" / f"{wildcards.rvid}.json",
         "prompt": ss_prompt("fit")}
    if SS_ATLAS:
        d["atlas"] = SS_ATLAS_BUILD
    return d


rule ss_fit:
    input:
        unpack(ss_fit_inputs),
    output:
        SS_DIR / "fit" / "members" / "{rvid}.json",
    params:
        cfg=lambda wc: summarize_content_cfg() + json.dumps(SS["fit"], sort_keys=True),
    log:
        OUT / "logs" / "study_section" / "fit" / "{rvid}.log",
    resources:
        ollama=1,
    run:
        h = log_to(log[0])
        try:
            client = OllamaClient.from_config(SUMMARIZE_CFG.get("ollama") or {})
            ss_mod.run_member_fit(wildcards.rvid, SS_DIR, config, client)
        finally:
            release(h)


rule ss_section_fit:
    input:
        fits=lambda wc: expand(SS_DIR / "fit" / "members" / "{rvid}.json", rvid=ss_member_keys()),
        roster=SS_DIR / "rosters" / "members.json",
        overlap=[SS_DIR / "overlap" / "overlap.json"] if SS_OVERLAP else [],
        prompt=ss_prompt("fit", "section_prompt"),
    output:
        SS_SECTION_FIT,
        SS_DIR / "fit" / "section_fit.md",
        SS_DIR / "fit" / "member_fit.csv",
    params:
        cfg=json.dumps(SS["fit"], sort_keys=True),
    log:
        OUT / "logs" / "study_section" / "fit" / "sections.log",
    resources:
        ollama=1,
    run:
        h = log_to(log[0])
        try:
            client = OllamaClient.from_config(SUMMARIZE_CFG.get("ollama") or {})
            ss_mod.run_section_fit(SS_DIR, config, client)
        finally:
            release(h)


def ss_sweet_inputs(wildcards):
    d = {"fit": SS_SECTION_FIT, "officers": MM_DIR / "program_officers.tsv",
         "summaries": [OUT / "summaries" / f"{p}.json" for p in atlas_portfolios()],
         "prompt": ss_prompt("sweet_spot")}
    if ATLAS and atlas_portfolios():
        d["atlas"] = OUT / "atlas_added" / "build.json"
    return d


rule ss_sweetspot:
    input:
        unpack(ss_sweet_inputs),
    output:
        SS_SWEET_HTML,
        SS_DIR / "sweet_spot.md",
        SS_DIR / "sweet_spot.json",
    params:
        cfg=json.dumps(SS["sweet_spot"], sort_keys=True),
    log:
        OUT / "logs" / "study_section" / "sweet_spot.log",
    resources:
        ollama=1,
        atlas=1,
    run:
        h = log_to(log[0])
        try:
            from nih_reporter import sweetspot as ss_sweet
            client = OllamaClient.from_config(SUMMARIZE_CFG.get("ollama") or {})
            ss_sweet.build(OUT, SS_DIR, client, SS["sweet_spot"], atlas_path=ATLAS_PATH if ATLAS else None,
                           atlas_cfg=ATLAS_CFG)
        finally:
            release(h)
