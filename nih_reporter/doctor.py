"""Can this machine reach every web service the pipeline uses?

    nih-reporter doctor            # all hosts
    nih-reporter doctor -c config  # + the Ollama server and models of that config

Run it on the node that will run the pipeline (e.g. a SLURM compute node): login
and compute nodes often have different network rules.
"""

from __future__ import annotations

from typing import Any

import requests

from . import __version__

# (host, what it is for, method, url, json body)
HOSTS: list[tuple[str, str, str, str, dict | None]] = [
    ("api.reporter.nih.gov", "RePORTER API: grants, publications (all modes)", "POST",
     "https://api.reporter.nih.gov/v2/projects/search",
     {"criteria": {"project_nums": ["R01HG012790"]}, "limit": 1, "include_fields": ["ApplId"]}),
    ("reporter.nih.gov", "Matchmaker (PO mode, study-section mode)", "GET", "https://reporter.nih.gov/", None),
    ("grants.nih.gov", "CSR study-section pages (study-section mode)", "GET",
     "https://grants.nih.gov/StudySections/StandingStudySections", None),
    ("public.csr.nih.gov", "old CSR address, redirects to grants.nih.gov", "GET",
     "https://public.csr.nih.gov/StudySections", None),
    ("public.era.nih.gov", "study-section rosters (study-section mode, phase S2)", "GET",
     "https://public.era.nih.gov/pubroster/", None),
    ("eutils.ncbi.nlm.nih.gov", "PubMed E-utilities: reviewer papers (phase S2)", "GET",
     "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/einfo.fcgi?retmode=json", None),
]


def check_hosts(timeout: float = 20, session: requests.Session | None = None) -> list[dict[str, Any]]:
    session = session or requests.Session()
    session.headers.update({"User-Agent": f"nih-reporter-retriever/{__version__}"})
    out = []
    for host, why, method, url, body in HOSTS:
        try:
            resp = session.request(method, url, json=body, timeout=timeout, allow_redirects=True)
            # any HTTP answer from the site itself means the network path works
            ok = resp.status_code < 500 and resp.status_code not in (403, 407)
            final = resp.url.split("/")[2] if resp.url else host
            detail = f"HTTP {resp.status_code}" + (f" via {final}" if final != host else "")
        except requests.RequestException as err:
            reason = "refused by a proxy/firewall" if isinstance(err, requests.exceptions.ProxyError) else str(err)
            ok, detail = False, f"{type(err).__name__}: {reason[:80]}"
        out.append({"host": host, "purpose": why, "ok": ok, "detail": detail})
    return out


def check_ollama(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    from .llm import LLMError, OllamaClient

    ollama = (cfg.get("summarize") or {}).get("ollama") or {}
    if not ollama.get("model"):
        return []
    client = OllamaClient.from_config(ollama)
    rows = []
    try:
        names = client.installed_models()
    except LLMError as err:
        return [{"host": client.base_url, "purpose": "Ollama server", "ok": False, "detail": str(err)[:200]}]
    wanted = [ollama["model"]]
    embed = ((cfg.get("study_section") or {}).get("embed_model") or (cfg.get("atlas") or {}).get("embed_model")
             or "nomic-embed-text")
    wanted.append(embed)
    for m in wanted:
        ok = bool(names & {m, f"{m}:latest"})
        rows.append({"host": client.base_url, "purpose": f"Ollama model {m}", "ok": ok,
                     "detail": "installed" if ok else f"missing: ollama pull {m}"})
    return rows
