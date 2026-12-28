"""Command line interface.

    nih-reporter create-config my_project/        # starter config + input tables
    nih-reporter run my_project/config.yaml       # run the Snakemake workflow
    nih-reporter run my_project/config.yaml --retrieve-only   # Phase 1 only (no LLM)
    nih-reporter search --po "Michael Pazin"      # quick one-off lookup, no Snakemake
    nih-reporter search --po-file my_pos.tsv      # same, for a table of officers
    nih-reporter matchmaker specific_aims.docx    # find officers for your aims (.txt/.docx/.pdf)
    nih-reporter studysection specific_aims.pdf   # overlap screen + which study section (alias: ss)
    nih-reporter sweetspot -c config.yaml         # program officer x study section + framing advice
    nih-reporter doctor                           # can this node reach every web service?
    nih-reporter models                           # Ollama models installed / used by the config
    nih-reporter cards results/summaries/         # flashcards (PNG/PDF) + deck.pptx
    nih-reporter setup                            # one-time: Chromium for the cards (inside the env)
    nih-reporter setup --images                   # + check/download the image model (GPU node)
    nih-reporter illustrate results/cards/        # (re)draw card illustrations
    nih-reporter atlas add results/summaries/     # officer network + atlas/network.html
    nih-reporter refresh my_project/config.yaml   # re-pull, re-run what changed, "what changed" report
    nih-reporter summarize results/grants/po_pazin_michael.json --model llama3.1:8b
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import sys
from pathlib import Path

import click
import yaml

from .database import build_database
from .landscape import build_grant_file, check_grant_files
from .pipeline import fetch_query, flatten_query, write_spec
from .queries import build_queries, build_queries_from_rows, groups_of, read_table
from .reports import write_reports

REPO_ROOT = Path(__file__).resolve().parent.parent
SNAKEFILE = REPO_ROOT / "workflow" / "Snakefile"
EXAMPLE_CONFIG_DIR = REPO_ROOT / "config"


@click.group()
@click.option("-v", "--verbose", is_flag=True)
def main(verbose):
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")


@main.command("create-config", help="Write a starter config.yaml and input tables into PROJECT_DIR.")
@click.argument("project_dir", type=click.Path(file_okay=False))
def create_config(project_dir):
    project = Path(project_dir)
    project.mkdir(parents=True, exist_ok=True)
    for name in ["program_officers.tsv", "opportunities.tsv", "text_searches.tsv", "specific_aims.txt"]:
        target = project / name
        if not target.exists():
            shutil.copy(EXAMPLE_CONFIG_DIR / name, target)
    cfg = yaml.safe_load((EXAMPLE_CONFIG_DIR / "config.yaml").read_text())
    cfg["output_dir"] = str(project / "results")
    cfg["inputs"] = {k: str(project / f"{k}.tsv") for k in cfg["inputs"]}
    cfg["matchmaker"]["aims_file"] = str(project / "specific_aims.txt")
    cfg["summarize"]["prompts"] = {k: str(REPO_ROOT / v) for k, v in cfg["summarize"]["prompts"].items()}
    cfg_path = project / "config.yaml"
    if cfg_path.exists():
        raise click.ClickException(f"{cfg_path} already exists")
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    click.echo(f"Wrote {cfg_path}. Edit the .tsv tables, then: nih-reporter run {cfg_path}")


def _snakemake_cmd(config_yaml: str, cores: int, dry_run: bool, refresh: bool, retrieve_only: bool,
                   snakemake_args: tuple, targets: tuple = (), study_section: bool = False) -> list[str]:
    # targets go right after "snakemake": options like --forcerun / --resources take a
    # variable number of values and would otherwise swallow them
    cmd = ["snakemake"] + (["retrieve"] if retrieve_only else []) + list(targets) + [
        "-s", str(SNAKEFILE), "--configfile", config_yaml, "--cores", str(cores)]
    if dry_run:
        cmd.append("-n")
    if refresh:
        cmd += ["--forcerun", "fetch_query", "matchmaker"] + (["ss_similar"] if study_section else [])
    cmd += ["--resources", "ollama=1", "atlas=1", "gpu=1"]
    return cmd + list(snakemake_args)


def _lock_hint(config_yaml: str, code: int) -> None:
    """After a failed run: explain a leftover Snakemake lock (from a run that was killed)."""
    locks = Path(".snakemake") / "locks"
    if code != 0 and locks.is_dir() and any(locks.iterdir()):
        click.echo(click.style(
            "\nSnakemake keeps a lock from a run that didn't finish (e.g. a killed job). If no other "
            f"run on this folder is going, clear it with:\n  nih-reporter run {config_yaml} --unlock\n"
            "then start the run again.", fg="yellow"), err=True)


def _preflight(cfg: dict, dry_run: bool, retrieve_only: bool) -> None:
    wants_cards = ((cfg.get("cards") or {}).get("enabled") and (cfg.get("summarize") or {}).get("enabled")
                   and not retrieve_only and not dry_run)
    image_cfg = (cfg.get("cards") or {}).get("image") or {}
    if wants_cards and image_cfg.get("backend") == "diffusers":
        try:
            import torch
            ok = torch.cuda.is_available()
        except ImportError:
            ok = False
        if not ok:
            click.echo(click.style("Note: cards.image.backend is diffusers but no CUDA GPU/PyTorch is visible "
                                   "here: cards will be made without illustrations.", fg="yellow"), err=True)
    if wants_cards:
        # Fail fast (before hours of LLM work) if the card renderer can't start.
        from .browser import BrowserError, check
        try:
            info = check()
            click.echo(f"Card renderer OK: Chromium {info['browser_version']}")
        except BrowserError as err:
            raise click.ClickException(f"{err}\n(or set cards.enabled: false to skip flashcards)")


@main.command("run", context_settings={"ignore_unknown_options": True},
              help="Run the Snakemake workflow. Extra arguments are passed to snakemake.")
@click.argument("config_yaml", type=click.Path(exists=True, dir_okay=False))
@click.option("--cores", default=1, show_default=True)
@click.option("--dry-run", "-n", is_flag=True)
@click.option("--refresh", is_flag=True, help="Re-query Matchmaker and the API even if results exist "
                                              "(see also: nih-reporter refresh).")
@click.option("--retrieve-only", is_flag=True, help="Phase 1 only: retrieval and grant files, no LLM.")
@click.option("--target", "targets", multiple=True,
              help="Snakemake target rule or file instead of everything, e.g. study_section or matchmaker. "
                   "Repeatable.")
@click.argument("snakemake_args", nargs=-1, type=click.UNPROCESSED)
def run(config_yaml, cores, dry_run, refresh, retrieve_only, targets, snakemake_args):
    cfg = yaml.safe_load(Path(config_yaml).read_text()) or {}
    if "--unlock" not in snakemake_args and not targets:
        _preflight(cfg, dry_run, retrieve_only)
    cmd = _snakemake_cmd(config_yaml, cores, dry_run, refresh, retrieve_only, snakemake_args, targets,
                         study_section=bool((cfg.get("study_section") or {}).get("enabled")))
    click.echo(" ".join(cmd))
    code = subprocess.call(cmd)
    _lock_hint(config_yaml, code)
    sys.exit(code)


@main.command("refresh", context_settings={"ignore_unknown_options": True},
              help="Re-pull everything (Matchmaker + RePORTER) for a config, re-run only what changed "
                   "(caches cover unchanged grants, summaries and cards), and write a 'what changed' "
                   "report to {output_dir}/refresh_report.md. Extra arguments are passed to snakemake.")
@click.argument("config_yaml", type=click.Path(exists=True, dir_okay=False))
@click.option("--cores", default=1, show_default=True)
@click.option("--dry-run", "-n", is_flag=True, help="Show what would run; no report.")
@click.argument("snakemake_args", nargs=-1, type=click.UNPROCESSED)
def refresh_cmd(config_yaml, cores, dry_run, snakemake_args):
    from datetime import datetime, timezone

    from .refresh import diff, snapshot, write_report

    cfg = yaml.safe_load(Path(config_yaml).read_text()) or {}
    out_dir = Path(cfg.get("output_dir", "results"))
    atlas_cfg = cfg.get("atlas") or {}
    atlas_path = Path(atlas_cfg.get("path") or "atlas") if atlas_cfg.get("enabled") else None
    _preflight(cfg, dry_run, False)
    cmd = _snakemake_cmd(config_yaml, cores, dry_run, True, False, snakemake_args,
                         study_section=bool((cfg.get("study_section") or {}).get("enabled")))
    if dry_run:
        click.echo(" ".join(cmd))
        sys.exit(subprocess.call(cmd))
    ss_dir = None
    if (cfg.get("study_section") or {}).get("enabled"):
        from .studysection import out_dir as ss_out_dir
        ss_dir = ss_out_dir(cfg)
    before = snapshot(out_dir, atlas_path, ss_dir)
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    click.echo(" ".join(cmd))
    code = subprocess.call(cmd)
    _lock_hint(config_yaml, code)
    after = snapshot(out_dir, atlas_path, ss_dir)
    report = diff(before, after, started_at=started)
    meta = {"config": config_yaml, "started_at": started,
            "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "status": "ok" if code == 0 else f"snakemake exited with {code}"}
    path = write_report(out_dir, report, meta)
    changed = sum(1 for p in report["portfolios"] if p["status"] != "unchanged")
    w = report["llm_work"]
    click.echo(f"Refresh {'finished' if code == 0 else 'FAILED'}: {len(report['portfolios'])} portfolios, "
               f"{changed} changed; {w['digests_run']} grant digests run ({w['digests_cached']} cached). "
               f"Report: {path}")
    sys.exit(code)


@main.command("search", help="One-off search without a config or Snakemake; writes the same "
                             "outputs (grant files, manifest, database, reports) to --out-dir.")
@click.option("--po", "po_names", multiple=True, help='Program officer: "First Last" or "Last, First M". Repeatable.')
@click.option("--po-file", "po_files", multiple=True, type=click.Path(exists=True, dir_okay=False),
              help="Table of program officers (TSV/CSV, as for the pipeline). Repeatable.")
@click.option("--opportunity", "opps", multiple=True, help="Opportunity number, e.g. RFA-HG-20-043. Repeatable.")
@click.option("--text", "texts", multiple=True, help="Free-text search (title/terms/abstract). Repeatable.")
@click.option("--include-inactive", is_flag=True, help="Include grants that are no longer active (default: active only).")
@click.option("--out-dir", default="results_search", show_default=True)
def search(po_names, po_files, opps, texts, include_inactive, out_dir):
    rows: dict[str, list[dict[str, str]]] = {
        "program_officers": [{"name": n} for n in po_names],
        "opportunities": [{"opportunity_number": o} for o in opps],
        "text_searches": [{"search_text": t} for t in texts],
    }
    for f in po_files:
        rows["program_officers"] += read_table(f)
    specs = build_queries_from_rows(rows, {"active_only": not include_inactive}, allow_empty=True)
    if not specs:
        raise click.UsageError("Give at least one --po, --po-file, --opportunity or --text")
    click.echo(f"{len(specs)} search(es): " + ", ".join(s.value for s in specs))
    out = Path(out_dir)
    raws = []
    for spec in specs:
        spec_path = out / "queries" / f"{spec.query_id}.json"
        raw_path = out / "raw" / f"{spec.query_id}.json"
        write_spec(spec, spec_path)
        fetch_query(spec_path, raw_path)
        flatten_query(raw_path, out / "tables" / f"{spec.query_id}.tsv")
        build_grant_file(raw_path, out / "grants" / f"{spec.query_id}.json")
        raws.append(raw_path)
    grant_files = [out / "grants" / f"{s.query_id}.json" for s in specs]
    manifest = check_grant_files(grant_files, raws, out / "grants" / "manifest.json")
    build_database(raws, out / "database")
    write_reports(out / "database", out / "reports")
    click.echo(f"Done: {manifest['n_grants_total']} grants in {len(grant_files)} file(s) under "
               f"{out / 'grants'}. Database: {out / 'database'}, reports: {out / 'reports'}")


@main.command("matchmaker", help="Send your Specific Aims (.txt, .docx or .pdf) to RePORTER Matchmaker, "
                                 "rank the program officers by actively funded similar grants and select "
                                 "those above a cutoff. Writes program_officers.tsv (selected), selection.md "
                                 "and aims_extracted.txt to --out-dir.")
@click.argument("aims_file", type=click.Path(exists=True, dir_okay=False))
@click.option("--method", type=click.Choice(["upper_percentile", "upper_quartile", "knee", "above_median",
                                             "min_projects", "top_n", "coverage"]),
              default="upper_percentile", show_default=True,
              help="How to choose the cutoff. upper_percentile: drop officers below --min-projects, keep those "
                   "at or above the --value percentile of the rest (default 0.90 = top 10%), rounded down.")
@click.option("--value", type=float, help="Percentile for upper_percentile (default 0.90), N for min_projects / "
                                          "top_n, fraction for coverage (e.g. 0.5).")
@click.option("--min-projects", type=int, default=2, show_default=True,
              help="Officers below this are dropped first (2 = drop officers with a single matching grant).")
@click.option("--max-officers", type=int, help="Optional hard cap on selected officers.")
@click.option("--include-inactive", is_flag=True, help="Match against all projects, not only active ones.")
@click.option("--count-source", type=click.Choice(["current", "matchmaker"]), default="current", show_default=True,
              help="current: credit each similar grant to its PO in the RePORTER API now; "
                   "matchmaker: use the website's counts (can be out of date).")
@click.option("--group", default="", help="Group label to give the selected officers.")
@click.option("--out-dir", default="results_matchmaker", show_default=True)
def matchmaker_cmd(aims_file, method, value, min_projects, max_officers, include_inactive, count_source,
                   group, out_dir):
    from .documents import DocumentError, read_document
    from .matchmaker import MatchmakerError, run_matchmaker

    try:
        text = read_document(aims_file)
    except DocumentError as err:
        raise click.ClickException(str(err))
    click.echo(f"Read {len(' '.join(text.split())):,} characters from {aims_file}")
    try:
        stats = run_matchmaker(text, out_dir,
                           active_only=not include_inactive, method=method, value=value,
                               min_projects=min_projects, max_officers=max_officers, group=group,
                               count_source=count_source)
    except MatchmakerError as err:
        raise click.ClickException(str(err))
    out = Path(out_dir)
    click.echo(f"{stats['n_officers']} officers; selected {stats['n_selected']} with >= "
               f"{stats['threshold']} matched grants ({stats['reason']}).")
    if stats["stale_matchmaker_officers"]:
        click.echo(f"{len(stats['stale_matchmaker_officers'])} officers Matchmaker credits manage none of the "
                   "similar grants today (ended or reassigned) - see selection.md.")
    click.echo(f"Review {out / 'selection.md'} (and {out / 'aims_extracted.txt'}); "
               f"selected list: {out / 'program_officers.tsv'}")
    click.echo(f"Next: nih-reporter search --po-file {out / 'program_officers.tsv'}   "
               f"(or list that file under inputs.program_officers in a config)")


@main.command("summarize", help="Summarise one grant file (grants/*.json) with a local Ollama model.")
@click.argument("grant_file", type=click.Path(exists=True, dir_okay=False))
@click.option("--config", "config_yaml", type=click.Path(exists=True, dir_okay=False),
              help="Take the summarize settings from this config; options below override it.")
@click.option("--model", help="Ollama model, e.g. llama3.1:8b")
@click.option("--host", help="Ollama host [default: http://localhost]")
@click.option("--port", type=int, help="Ollama port [default: 11434]")
@click.option("--num-ctx", type=int, help="Context window in tokens for the portfolio synthesis.")
@click.option("--parallel", type=int, help="Grant digests sent to Ollama at the same time [default: 1].")
@click.option("--think/--no-think", default=None,
              help="Turn the model's reasoning output on or off [default: off, from the config].")
@click.option("--out-dir", help="Default: summaries/ next to the grants/ folder.")
def summarize_cmd(grant_file, config_yaml, model, host, port, num_ctx, parallel, think, out_dir):
    from .summarize import summarize_portfolio

    cfg = {}
    if config_yaml:
        cfg = yaml.safe_load(Path(config_yaml).read_text()).get("summarize") or {}
    ollama = dict(cfg.get("ollama") or {})
    for key, val in {"model": model, "host": host, "port": port, "num_ctx": num_ctx, "think": think}.items():
        if val is not None:
            ollama[key] = val
    if parallel is not None:
        cfg["parallel_requests"] = parallel
    if not ollama.get("model"):
        raise click.UsageError("Give --model or a --config with summarize.ollama.model")
    cfg["ollama"] = ollama
    grant_path = Path(grant_file)
    out = Path(out_dir) if out_dir else grant_path.parent.parent / "summaries"
    out.mkdir(parents=True, exist_ok=True)
    manifest = grant_path.parent / "manifest.json"
    summarize_portfolio(grant_path, out / f"{grant_path.stem}.json", out / f"{grant_path.stem}.md", cfg,
                        cache_dir=out / "cache", manifest=manifest if manifest.exists() else None)
    click.echo(f"Wrote {out / (grant_path.stem + '.md')}")


@main.command("cards", help="Make study flashcards (PNG/PDF + pptx deck) from portfolio summaries. "
                            "Give summary .json files or a summaries/ folder.")
@click.argument("paths", nargs=-1, required=True, type=click.Path(exists=True))
@click.option("--config", "config_yaml", type=click.Path(dir_okay=False), default="config/config.yaml",
              show_default=True, help="Model settings (summarize.ollama) and card settings (cards).")
@click.option("--out-dir", help="Default: cards/ next to the summaries folder.")
@click.option("--include", help="Comma-separated portfolio kinds when a folder is given "
                                "(program_officer, opportunity, text, group). Default: from the config.")
@click.option("--model", help="Override summarize.ollama.model")
@click.option("--port", type=int, help="Override summarize.ollama.port")
@click.option("--no-deck", is_flag=True, help="Skip deck.pptx / deck.pdf.")
@click.option("--images/--no-images", default=None,
              help="Draw AI illustrations on the card fronts [default: on if cards.image.backend is set].")
def cards_cmd(paths, config_yaml, out_dir, include, model, port, no_deck, images):
    from .cards import CardError, make_cards, load_emails, portfolio_kind

    cfg_all = yaml.safe_load(Path(config_yaml).read_text()) if Path(config_yaml).exists() else {}
    cfg_all = cfg_all or {}
    card_cfg = dict(cfg_all.get("cards") or {})
    ollama = dict((cfg_all.get("summarize") or {}).get("ollama") or {})
    if model:
        ollama["model"] = model
    if port:
        ollama["port"] = port
    if not ollama.get("model"):
        raise click.UsageError("No model: give --model or a config with summarize.ollama.model")
    kinds = set((include.split(",") if include else card_cfg.get("include")) or ["program_officer"])

    files = []
    for p in map(Path, paths):
        if p.is_dir():
            files += [f for f in sorted(p.glob("*.json")) if portfolio_kind(f.stem) in kinds]
        else:
            files.append(p)
    if not files:
        raise click.UsageError(f"No summary .json files found for kinds {sorted(kinds)}")
    base = files[0].parent
    out = Path(out_dir) if out_dir else base.parent / "cards"
    emails = load_emails(base.parent / "matchmaker")
    click.echo(f"Making {len(files)} card(s) with {ollama['model']} -> {out}")
    try:
        from .illustrate import enabled as images_enabled
        image_cfg = dict(card_cfg.get("image") or {})
        if images and not images_enabled(image_cfg):
            image_cfg["backend"] = "diffusers"
        res = make_cards(files, out, {"ollama": ollama, "prompt": card_cfg.get("prompt"),
                                      "size": card_cfg.get("size"), "image": image_cfg},
                         emails=emails, deck=not no_deck, images=images)
    except CardError as err:
        raise click.ClickException(str(err))
    click.echo(f"Done: {res['cards']} card(s)" + (f", deck with {res['slides']} slides" if res.get("slides") else "")
               + f" in {out}")


@main.command("illustrate", help="(Re)draw the AI illustrations for existing cards (a cards/ folder), "
                                 "then re-render the cards and deck. Use after changing cards.image "
                                 "(model, style, steps) in the config.")
@click.argument("cards_dir", type=click.Path(exists=True, file_okay=False))
@click.option("--config", "config_yaml", default="config/config.yaml", show_default=True,
              help="Takes cards.image.* and summarize.ollama.* from this config.")
@click.option("--force", is_flag=True, help="Redraw even images that are cached.")
@click.option("--no-render", is_flag=True, help="Only draw images; don't re-render cards/deck.")
def illustrate_cmd(cards_dir, config_yaml, force, no_render):
    from . import illustrate
    from .cards import CardError, build_deck, render_cards
    from .llm import OllamaClient
    from .pipeline import read_json

    cfg = (yaml.safe_load(Path(config_yaml).read_text()) or {}) if Path(config_yaml).exists() else {}
    card_cfg = cfg.get("cards") or {}
    icfg = dict(card_cfg.get("image") or {})
    if not illustrate.enabled(icfg):
        icfg["backend"] = "diffusers"
    out = Path(cards_dir)
    paths = sorted(p for p in out.glob("*.json") if not p.name.startswith("deck"))
    if not paths:
        raise click.UsageError(f"No card JSON files in {out}")
    ollama = dict((cfg.get("summarize") or {}).get("ollama") or {})
    ollama.setdefault("model", "unused")
    client = OllamaClient.from_config(ollama)
    try:
        manifest = illustrate.illustrate_cards(paths, out, icfg, client, force=force)
    except illustrate.ImageError as err:
        raise click.ClickException(str(err))
    click.echo(f"{len(manifest)} of {len(paths)} cards have an illustration ({out / 'images'})")
    if no_render:
        return
    cards = [illustrate.merge_illustration(read_json(p), manifest, out) for p in paths]
    try:
        files = render_cards([(c, out / c["portfolio_id"]) for c in cards], tuple(card_cfg.get("size") or (1920, 1080)))
        n = build_deck(list(zip(cards, files)), out / "deck.pptx", out / "deck.pdf")
    except CardError as err:
        raise click.ClickException(str(err))
    click.echo(f"Re-rendered {len(cards)} cards and the deck ({n} slides). Update the network with: "
               "nih-reporter atlas add <summaries/>")


@main.command("setup", help="One-time setup check: installs headless Chromium for the flashcards inside "
                            "the active conda env (if missing) and checks that it starts.")
@click.option("--no-install", is_flag=True, help="Only check; don't download Chromium.")
@click.option("--images", is_flag=True, help="Also check the image model: PyTorch + CUDA + GPU support, "
                                              "download the model (first time ~7 GB) and draw one test image.")
@click.option("--config", "config_yaml", default="config/config.yaml", show_default=True,
              help="For --images: takes cards.image.* (model, cache_dir) from this config.")
def setup_cmd(no_install, images, config_yaml):
    import sys

    from .browser import BrowserError, check
    click.echo(f"Python env: {sys.prefix}")
    try:
        info = check(install=not no_install)
    except BrowserError as err:
        raise click.ClickException(str(err))
    click.echo(f"Chromium {info['browser_version']} OK (browsers in {info['browsers_path']})")
    try:
        import pptx  # noqa: F401
        click.echo("python-pptx OK")
    except ImportError:
        raise click.ClickException("python-pptx missing: rebuild the env from environment.yml")
    if images:
        from .illustrate import ImageError, check as check_images
        cfg = (yaml.safe_load(Path(config_yaml).read_text()) or {}) if Path(config_yaml).exists() else {}
        icfg = dict(((cfg.get("cards") or {}).get("image")) or {})
        click.echo(f"Checking the image model {icfg.get('model') or 'stabilityai/stable-diffusion-xl-base-1.0'} "
                   "(first run downloads it; this can take a while)...")
        try:
            info = check_images(icfg)
        except ImageError as err:
            raise click.ClickException(str(err))
        click.echo(f"PyTorch {info['torch']} (CUDA {info['torch_cuda']}) on {info['device']} "
                   f"({info['capability']}); fp16 OK: {info['fp16_matmul_ok']}")
        click.echo(f"Test image drawn in {info['test_seconds']}s: {info['test_image']}")
    click.echo("Ready. For the summaries and cards, also check the model: nih-reporter models")


# ------------------------------------------------------------------ atlas

def _atlas_settings(config_yaml: str | None, atlas_path: str | None, model: str | None = None,
                    port: int | None = None) -> tuple[dict, dict, str]:
    cfg_all = {}
    if config_yaml and Path(config_yaml).exists():
        cfg_all = yaml.safe_load(Path(config_yaml).read_text()) or {}
    atlas_cfg = dict(cfg_all.get("atlas") or {})
    ollama = dict((cfg_all.get("summarize") or {}).get("ollama") or {})
    if model:
        ollama["model"] = model
    if port:
        ollama["port"] = port
    ollama.setdefault("model", "unused-for-embeddings")
    path = atlas_path or atlas_cfg.get("path") or "atlas"
    return atlas_cfg, ollama, path


@main.group("atlas", help="The officer atlas: embeddings of officer summaries, the similarity "
                          "network and its modules, and the interactive network.html.")
def atlas_group():
    pass


_atlas_opts = [
    click.option("--config", "config_yaml", default="config/config.yaml", show_default=True,
                 help="Takes atlas.* and summarize.ollama.* (host/port) from this config."),
    click.option("--atlas", "atlas_path", help="Atlas folder [default: atlas.path from the config, else atlas/]."),
]


def _with_atlas_opts(f):
    for opt in reversed(_atlas_opts):
        f = opt(f)
    return f


@atlas_group.command("add", help="Add officer summaries (po_*.json files or a summaries/ folder) to the "
                                 "atlas. Unchanged grants are not re-embedded. Cards next to the "
                                 "summaries (../cards/) are picked up automatically.")
@click.argument("paths", nargs=-1, required=True, type=click.Path(exists=True))
@_with_atlas_opts
@click.option("--port", type=int, help="Override summarize.ollama.port")
@click.option("--no-build", is_flag=True, help="Don't rebuild the network afterwards.")
def atlas_add(paths, config_yaml, atlas_path, port, no_build):
    from .atlas import Atlas, AtlasError, build
    from .llm import LLMError, OllamaClient

    atlas_cfg, ollama, path = _atlas_settings(config_yaml, atlas_path, port=port)
    files = []
    for p in map(Path, paths):
        files += sorted(p.glob("po_*.json")) if p.is_dir() else [p]
    if not files:
        raise click.UsageError("No officer summaries (po_*.json) found")
    client = OllamaClient.from_config(ollama)
    try:
        with Atlas(path) as store:
            for f in files:
                r = store.add_summary(f, atlas_cfg, client)
                click.echo(f"{r['po_key']}: {'new version' if r['new_version'] else 'unchanged'}, "
                           f"{r['embedded']} text(s) embedded")
        if not no_build:
            res = build(path, atlas_cfg, client)
            click.echo(f"Network: {res['n_officers']} officers, {res['n_edges']} links, "
                       f"{res['n_modules']} modules -> {res['viewer']}")
    except (AtlasError, LLMError) as err:
        raise click.ClickException(str(err))


@atlas_group.command("build", help="Rebuild the similarity network, modules and network.html from "
                                   "everything in the atlas.")
@_with_atlas_opts
@click.option("--port", type=int, help="Override summarize.ollama.port")
def atlas_build(config_yaml, atlas_path, port):
    from .atlas import AtlasError, build
    from .llm import LLMError, OllamaClient

    atlas_cfg, ollama, path = _atlas_settings(config_yaml, atlas_path, port=port)
    try:
        res = build(path, atlas_cfg, OllamaClient.from_config(ollama))
    except (AtlasError, LLMError) as err:
        raise click.ClickException(str(err))
    mod = "n/a" if res["modularity"] is None else f"{res['modularity']:.2f}"
    click.echo(f"{res['n_officers']} officers, {res['n_edges']} links, {res['n_modules']} modules "
               f"(modularity {mod}) -> {res['viewer']}")


@atlas_group.command("list", help="Officers in the atlas, with their latest data and module.")
@_with_atlas_opts
def atlas_list(config_yaml, atlas_path):
    from .atlas import Atlas

    _, _, path = _atlas_settings(config_yaml, atlas_path)
    with Atlas(path) as store:
        df = store.list_officers()
    if df.empty:
        click.echo(f"The atlas at {path} is empty. Add summaries with: nih-reporter atlas add <summaries/>")
        return
    cols = [c for c in ["po_key", "name", "institute", "n_grants", "module", "n_versions", "retrieved_at"]
            if c in df.columns]
    click.echo(df[cols].to_string(index=False))


@atlas_group.command("remove", help="Remove an officer (by key, e.g. pazin_michael) from the atlas.")
@click.argument("po_key")
@_with_atlas_opts
def atlas_remove(po_key, config_yaml, atlas_path):
    from .atlas import Atlas

    _, _, path = _atlas_settings(config_yaml, atlas_path)
    with Atlas(path) as store:
        if not store.remove(po_key):
            raise click.ClickException(f"{po_key} is not in the atlas at {path}")
    click.echo(f"Removed {po_key}. Rebuild the network with: nih-reporter atlas build")


@atlas_group.command("networks", help="Write {output_dir}/networks.html: the officer network and the "
                                      "study-section reviewer network as tabs on one page (the pipeline "
                                      "writes it too).")
@click.option("--config", "config_yaml", default="config/config.yaml", show_default=True)
@click.option("--officers", "officer_path", help="Officer atlas folder [default: atlas.path].")
@click.option("--reviewers", "reviewer_path",
              help="Reviewer atlas folder [default: <study_section>/atlas when study_section is enabled].")
@click.option("--out", "out_path", help="Output file [default: {output_dir}/networks.html].")
@click.option("--open/--no-open", "open_it", default=False, help="Open it in a browser.")
def atlas_networks(config_yaml, officer_path, reviewer_path, out_path, open_it):
    import webbrowser

    from . import studysection
    from .viewer import network_tabs, render_combined

    cfg = yaml.safe_load(Path(config_yaml).read_text()) or {} if Path(config_yaml).exists() else {}
    if not officer_path and (cfg.get("atlas") or {}).get("enabled", True):
        officer_path = (cfg.get("atlas") or {}).get("path") or "atlas"
    if not reviewer_path and (cfg.get("study_section") or {}).get("enabled"):
        reviewer_path = studysection.atlas_settings(cfg)["path"]
    tabs = [t for t in network_tabs(officer_path, reviewer_path) if Path(t["page"]).exists()]
    if not tabs:
        raise click.ClickException("No network.html found (officer atlas: %s; reviewer atlas: %s). Build them "
                                   "first (nih-reporter run, or nih-reporter atlas build)." % (officer_path, reviewer_path))
    out = Path(out_path or Path(cfg.get("output_dir", "results")) / "networks.html")
    render_combined(out, tabs)
    click.echo(f"{out} ({', '.join(t['kind'].replace('_', ' ') for t in tabs)})")
    if open_it:
        try:
            webbrowser.open(out.resolve().as_uri())
        except Exception:
            pass


@atlas_group.command("history", help="Reviewer atlas: when each reviewer was added and last seen on a "
                                     "roster, and who is former or retired (study_section.atlas.retire).")
@_with_atlas_opts
@click.option("--tsv", "tsv_path", type=click.Path(dir_okay=False), help="Also write the table here.")
def atlas_history(config_yaml, atlas_path, tsv_path):
    from .atlas import Atlas

    if not atlas_path:
        cfg = yaml.safe_load(Path(config_yaml).read_text()) or {} if Path(config_yaml).exists() else {}
        from . import studysection
        atlas_path = studysection.atlas_settings(cfg)["path"]
    if not (Path(atlas_path) / "atlas.sqlite").exists():
        raise click.ClickException(f"No reviewer atlas at {atlas_path}")
    with Atlas(atlas_path) as store:
        df = store.history()
    if df.empty:
        click.echo(f"The atlas at {atlas_path} is empty.")
        return
    if tsv_path:
        df.to_csv(tsv_path, sep="\t", index=False)
    counts = df["status"].value_counts().to_dict()
    click.echo(df[["name", "status", "roles", "sections", "added", "last_on_roster", "retired_at"]]
               .fillna("").to_string(index=False))
    click.echo("\n" + ", ".join(f"{v} {k}" for k, v in counts.items()))


@atlas_group.command("view", help="Open network.html in a browser (or print its path).")
@_with_atlas_opts
def atlas_view(config_yaml, atlas_path):
    import webbrowser

    _, _, path = _atlas_settings(config_yaml, atlas_path)
    html_path = (Path(path) / "network.html").resolve()
    if not html_path.exists():
        raise click.ClickException(f"No {html_path} yet: run nih-reporter atlas build")
    click.echo(str(html_path))
    try:
        webbrowser.open(html_path.as_uri())
    except Exception:
        pass


@main.command("models", help="List the models installed in Ollama and show which one the config will use.")
@click.option("--config", "config_yaml", type=click.Path(exists=True, dir_okay=False),
              default="config/config.yaml", show_default=True)
@click.option("--host", help="Override summarize.ollama.host")
@click.option("--port", type=int, help="Override summarize.ollama.port")
def models_cmd(config_yaml, host, port):
    import requests

    cfg = (yaml.safe_load(Path(config_yaml).read_text()) or {}).get("summarize") or {} if Path(config_yaml).exists() else {}
    ollama = cfg.get("ollama") or {}
    host = (host or ollama.get("host") or "http://localhost").rstrip("/")
    if not host.startswith("http"):
        host = f"http://{host}"
    port = port or ollama.get("port") or 11434
    configured = ollama.get("model")
    url = f"{host}:{port}/api/tags"
    try:
        resp = requests.get(url, timeout=10)
        resp.raise_for_status()
    except requests.RequestException as err:
        raise click.ClickException(f"Cannot reach Ollama at {host}:{port} ({err}). Is `ollama serve` running?")
    found = resp.json().get("models", [])
    click.echo(f"Ollama at {host}:{port} - {len(found)} model(s):")
    names = set()
    for m in sorted(found, key=lambda m: m.get("name", "")):
        name = m.get("name", "")
        names.add(name)
        d = m.get("details") or {}
        size = f"{m.get('size', 0) / 1e9:.1f} GB" if m.get("size") else ""
        mark = "  <- used by config" if configured in (name, name.removesuffix(":latest")) else ""
        click.echo(f"  {name:<32} {d.get('parameter_size', ''):>8} {d.get('quantization_level', ''):>8} {size:>9}{mark}")
    click.echo(f"Config ({config_yaml}): summarize.ollama.model = {configured}")
    if configured and not ({configured, f"{configured}:latest"} & names):
        click.echo(f"  ! '{configured}' is not installed: run `ollama pull {configured}` or change the config.")


@main.command("studysection",
              help="Which study section will review your aims? Sends AIMS_FILE (.txt, .docx or .pdf) to "
                   "Matchmaker, looks up the study section that reviewed each similar funded grant, screens "
                   "the aims for overlap with those grants (local LLM), ranks the study sections, then reads "
                   "the rosters of the top sections and pulls each member's grants and recent papers, then "
                   "summarizes each reviewer (local LLM), makes reviewer flashcards and a reviewer network "
                   "with your aims as a node, and judges how your aims fit each reviewer and each section. "
                   "Writes to <output_dir>/study_section/ (or --out-dir). Alias: ss.")
@click.argument("aims_file", type=click.Path(exists=True, dir_okay=False))
@click.option("--config", "-c", "config_yaml", type=click.Path(dir_okay=False), default="config/config.yaml",
              show_default=True, help="study_section settings, output_dir and the Ollama model (summarize.ollama).")
@click.option("--out-dir", help="Default: <output_dir>/study_section from the config.")
@click.option("--no-overlap", is_flag=True, help="Skip the overlap screen (no Ollama needed).")
@click.option("--sections-only", is_flag=True,
              help="Stop after the section ranking (no rosters, members or PubMed).")
@click.option("--members-only", is_flag=True,
              help="Stop after members' grants and papers (no reviewer summaries, cards or network).")
@click.option("--no-fit", is_flag=True, help="Skip the fit step (reviewer and section fit).")
@click.option("--meetings", type=int, help="Recent meeting rosters to add temporary members from [default: 3].")
@click.option("--activity-code", "activity_codes", multiple=True,
              help="Only count similar grants of this activity code, e.g. R01 for an R01 application. Repeatable.")
@click.option("--n-sections", type=int, help="Standing sections to select [default: 3].")
@click.option("--include-sep", is_flag=True, help="Allow special emphasis panels to be selected.")
@click.option("--pin", multiple=True, help="Always select this section code, e.g. GHD. Repeatable.")
@click.option("--exclude", multiple=True, help="Never select this section code. Repeatable.")
@click.option("--stop-on", type=click.Choice(["none", "partial", "substantial"]),
              help="Stop when the overlap screen finds this level (none = warn only).")
@click.option("--model", help="Override summarize.ollama.model for the overlap screen.")
@click.option("--port", type=int, help="Override summarize.ollama.port.")
def studysection_cmd(aims_file, config_yaml, out_dir, no_overlap, sections_only, members_only, no_fit, meetings,
                     activity_codes, n_sections, include_sep, pin, exclude, stop_on, model, port):
    from . import studysection
    from .documents import DocumentError, read_document
    from .llm import LLMError
    from .matchmaker import MatchmakerError
    from .overlap import OverlapStop

    cfg = (yaml.safe_load(Path(config_yaml).read_text()) or {}) if Path(config_yaml).exists() else {}
    ss = dict(cfg.get("study_section") or {})

    def override(block, key, val):
        ss[block] = {**(ss.get(block) or {}), key: val}

    if activity_codes:
        override("similar", "activity_codes", list(activity_codes))
    if n_sections is not None:
        override("sections", "n_sections", n_sections)
    if include_sep:
        override("sections", "include_sep", True)
    if pin:
        override("sections", "pin", list(pin))
    if exclude:
        override("sections", "exclude", list(exclude))
    if stop_on:
        override("overlap", "stop_on", None if stop_on == "none" else stop_on)
    if meetings is not None:
        override("roster", "meetings", meetings)
    cfg["study_section"] = ss
    if model or port:
        cfg.setdefault("summarize", {})
        cfg["summarize"]["ollama"] = {**(cfg["summarize"].get("ollama") or {}),
                                      **({"model": model} if model else {}), **({"port": port} if port else {})}
    sset = studysection.settings(cfg)
    want_overlap = not no_overlap and sset["overlap"].get("enabled", True)
    want_members = not sections_only and sset["roster"].get("enabled", True)
    want_reviewers = want_members and not members_only and studysection.reviewers_enabled(cfg)
    has_model = bool(((cfg.get("summarize") or {}).get("ollama") or {}).get("model"))
    if want_overlap and not has_model:
        raise click.UsageError("The overlap screen needs an Ollama model: give --model, a --config with "
                               "summarize.ollama.model, or --no-overlap.")
    if want_reviewers and not has_model:
        raise click.UsageError("Reviewer summaries, cards and the network need an Ollama model: give --model, "
                               "a --config with summarize.ollama.model, or --members-only.")
    try:
        text = read_document(aims_file)
    except DocumentError as err:
        raise click.ClickException(str(err))
    out = Path(out_dir) if out_dir else studysection.out_dir(cfg)
    click.echo(f"Read {len(' '.join(text.split())):,} characters from {aims_file}; writing to {out}")
    try:
        res = studysection.run(text, cfg, out, overlap=want_overlap, members=want_members,
                               reviewers=want_reviewers,
                               fit=want_reviewers and not no_fit and studysection.fit_enabled(cfg))
    except OverlapStop as err:
        raise click.ClickException(str(err))
    except (MatchmakerError, LLMError) as err:
        raise click.ClickException(str(err))
    st = res["similar"]
    click.echo(f"{st['grants']} similar grants; {st['in_pool']} in the pool, {st['pool_with_section']} with a "
               "study section on record.")
    if res["overlap"]:
        c = res["overlap"]["counts"]
        click.echo(f"Overlap screen: {res['overlap']['status']} ({c['substantial']} substantial, {c['partial']} "
                   f"partial) - see {out / 'overlap' / 'overlap_report.md'}")
    click.echo("Top study sections:")
    for s in res["top"][:8]:
        mark = "  <- selected" if s["key"] in res["selected"] else ""
        click.echo(f"  {s['rank']:>2}. {s['key']:<14} {s['share']:>5.0%}  {s['n_grants']:>3} grants  "
                   f"{s['name'][:50]}{mark}")
    click.echo(f"Review {out / 'sections' / 'section_ranking.md'}")
    if res.get("rosters"):
        r = res["rosters"]
        for sk in r["skipped"]:
            click.echo(f"Skipped {sk['key']}: {sk['reason']}")
        st = res["members"]["status"]
        secs = ", ".join("{} ({})".format(x["key"], x["n_members"]) for x in r["sections"])
        click.echo(f"Rosters: {secs}; "
                   f"{r['n_members']} people: {st.get('matched', 0) + st.get('override', 0)} matched to RePORTER, "
                   f"{st.get('not_found', 0)} without NIH grants, {st.get('ambiguous', 0)} ambiguous")
        click.echo(f"Review {out / 'rosters' / 'rosters.md'} and {out / 'members' / 'members.md'}"
                   + (f" (fix ambiguous matches: {out / 'members' / 'unresolved.csv'})" if st.get("ambiguous") else ""))
    if res.get("reviewers"):
        rv = res["reviewers"]
        click.echo(f"Reviewer summaries: {rv['summaries']} in {out / 'summaries'}")
        if rv.get("cards"):
            click.echo(f"Reviewer cards: {rv['cards']['cards']} -> {out / 'cards' / 'deck.pdf'} "
                       f"({rv['cards'].get('slides') or 0} slides; also deck.pptx)")
        if rv.get("atlas") and rv["atlas"].get("viewer"):
            click.echo(f"Reviewer network: {rv['atlas']['n_officers']} reviewers, {rv['atlas']['n_modules']} "
                       f"groups -> {rv['atlas']['viewer']}")
        if res.get("fit"):
            ft = res["fit"]
            c = ft["classes"]
            click.echo(f"Fit ({ft['aims']} aims, split by {ft['aims_method']}): {c['core']} core, {c['adjacent']} "
                       f"adjacent, {c['peripheral']} peripheral, {c['outside']} outside reviewers")
            for x in ft["sections"]:
                click.echo(f"  {x['section']:<10} score {x['score']:.2f}  aims covered {x['coverage_share']:.0%}  "
                           f"adjacent {x['sweet_share']:.0%}  novelty {x['novelty']:.2f}  {x['verdict'] or ''}")
            click.echo(f"Recommended section: {ft['recommended']} - see {out / 'fit' / 'section_fit.md'}")
        click.echo("NIH policy: do not contact study-section members about an application.")


main.add_command(studysection_cmd, name="ss")


@main.command("sweetspot",
              help="Cross a PO-mode run with a study-section run: officer fit x section fit x novelty as a "
                   "matrix, a fit-vs-novelty scatter of the reviewers, and framing advice (local LLM) for the "
                   "top pairs. Writes sweet_spot.md, .html and .json to the study-section folder (or --out).")
@click.option("--config", "-c", "config_yaml", type=click.Path(dir_okay=False), default="config/config_matchmaker.yaml",
              show_default=True, help="Ollama model, officer atlas path and study_section.sweet_spot settings.")
@click.option("--po-run", help="PO-mode results folder (summaries/po_*.json, matchmaker/) [default: output_dir].")
@click.option("--ss-run", help="Study-section folder with fit/ [default: <output_dir>/study_section].")
@click.option("--out", "out_dir", help="Where to write [default: --ss-run].")
@click.option("--top-pairs", type=int, help="Pairs that get framing advice [default: 3].")
@click.option("--no-llm", is_flag=True, help="Matrix and scatter only, no framing advice.")
@click.option("--model", help="Override summarize.ollama.model.")
@click.option("--port", type=int, help="Override summarize.ollama.port.")
def sweetspot_cmd(config_yaml, po_run, ss_run, out_dir, top_pairs, no_llm, model, port):
    from . import studysection, sweetspot
    from .llm import LLMError, OllamaClient

    cfg = (yaml.safe_load(Path(config_yaml).read_text()) or {}) if Path(config_yaml).exists() else {}
    ollama = {**((cfg.get("summarize") or {}).get("ollama") or {}),
              **({"model": model} if model else {}), **({"port": port} if port else {})}
    if not no_llm and not ollama.get("model"):
        raise click.UsageError("Framing advice needs an Ollama model: give --model, a --config with "
                               "summarize.ollama.model, or --no-llm.")
    sw = dict(studysection.settings(cfg)["sweet_spot"])
    if top_pairs is not None:
        sw["top_pairs"] = top_pairs
    atlas_cfg = cfg.get("atlas") or {}
    atlas_path = (atlas_cfg.get("path") or "atlas") if atlas_cfg.get("enabled", True) else None
    po = Path(po_run) if po_run else Path(cfg.get("output_dir") or "results")
    ssd = Path(ss_run) if ss_run else studysection.out_dir(cfg)
    try:
        res = sweetspot.build(po, ssd, None if no_llm else OllamaClient.from_config(ollama), sw,
                              atlas_path=atlas_path, atlas_cfg=atlas_cfg, out_dir=out_dir)
    except (sweetspot.SweetSpotError, LLMError) as err:
        raise click.ClickException(str(err))
    out = Path(out_dir) if out_dir else ssd
    click.echo(f"{len(res['officers'])} officers x {len(res['sections'])} sections")
    for i, p in enumerate(res["pairs"][:5], 1):
        click.echo(f"  {i}. {p['po_name']:<28} x {p['section']:<10} {p['score']:.2f}  "
                   f"(PO fit {p['po_fit']:.2f}, section {p['section_score']:.2f})")
    click.echo(f"Review {out / 'sweet_spot.html'} (and sweet_spot.md)")


@main.command("doctor", help="Check that this machine can reach every web service the pipeline uses "
                             "(and, with --config, the Ollama server and models). Run it where the "
                             "pipeline runs, e.g. on a compute node.")
@click.option("--config", "-c", "config_yaml", type=click.Path(exists=True, dir_okay=False))
@click.option("--timeout", type=float, default=20, show_default=True)
def doctor_cmd(config_yaml, timeout):
    from .doctor import check_hosts, check_ollama

    rows = check_hosts(timeout)
    if config_yaml:
        rows += check_ollama(yaml.safe_load(Path(config_yaml).read_text()) or {})
    for r in rows:
        mark = click.style("OK  ", fg="green") if r["ok"] else click.style("FAIL", fg="red")
        click.echo(f"{mark} {r['host']:<26} {r['detail']:<28} {r['purpose']}")
    bad = [r for r in rows if not r["ok"]]
    if bad:
        click.echo(f"\n{len(bad)} check(s) failed. Hosts must be reachable from this node (ask your cluster "
                   "admins, or run that step on a node with internet access).", err=True)
        sys.exit(1)


@main.command("list-queries", help="Show the queries a config resolves to, without calling the API.")
@click.argument("config_yaml", type=click.Path(exists=True, dir_okay=False))
def list_queries(config_yaml):
    cfg = yaml.safe_load(Path(config_yaml).read_text())
    mm = cfg.get("matchmaker") or {}
    specs = build_queries(cfg.get("inputs"), cfg.get("filters"), allow_empty=bool(mm.get("enabled")))
    if mm.get("enabled"):
        click.echo(f"# + program officers selected by Matchmaker from {mm.get('aims_file')} "
                   f"(added at run time; preview with: nih-reporter matchmaker {mm.get('aims_file')})")
    for q in specs:
        click.echo(f"{q.query_id}\t{q.query_type}\t{q.value}\t{q.criteria}")
    for gid, qids in groups_of(specs).items():
        click.echo(f"{gid}\tgroup\t{', '.join(qids)}")


if __name__ == "__main__":
    main()
