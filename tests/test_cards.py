"""Flashcards: facts, content validation, HTML, rendering, deck, CLI."""

import json
import shutil
import struct
from pathlib import Path

import pytest
from click.testing import CliRunner
from conftest import FakeOllama

from nih_reporter import cards
from nih_reporter.cli import main

DATA = Path(__file__).parent / "data"
SUMMARY = DATA / "summary_po.json"
IDS = {"UM1HG012010", "DP2HG014283", "UM1HG011593"}


def _png_size(path):
    with open(path, "rb") as fh:
        head = fh.read(24)
    assert head[:8] == b"\x89PNG\r\n\x1a\n"
    return struct.unpack(">II", head[16:24])


def _can_render():
    from nih_reporter import browser
    try:
        browser.check(install=False)
        return True
    except Exception:
        return False


needs_browser = pytest.mark.skipif(not _can_render(), reason="Playwright/Chromium not available")


def test_card_facts_come_from_data():
    summary = json.loads(SUMMARY.read_text())
    officer, facts = cards.card_facts(summary, {"pazin_michael": "pazinm@mail.nih.gov"})
    assert officer == {"name": "Michael Pazin", "institute": "NHGRI", "email": "pazinm@mail.nih.gov"}
    assert facts["n_grants"] == 3 and facts["activity_codes"] == {"UM1": 2, "DP2": 1}
    assert facts["ending_by_year"] == 2027 and facts["ending_within_2y"] == 3
    assert len(facts["top_organizations"]) == 3


def test_load_emails(tmp_path):
    (tmp_path / "program_officers_all.tsv").write_text(
        "rank\tname\tfirst_name\tlast_name\temail\n1\tMichael J Pazin\tMichael\tPazin\tpazinm@mail.nih.gov\n"
        "2\tLisa Chadwick\tLisa\tChadwick\t\n")
    assert cards.load_emails(tmp_path) == {"pazin_michael": "pazinm@mail.nih.gov"}
    assert cards.load_emails(tmp_path / "nope") == {}


def test_validate_content_trims_and_checks_ids():
    raw = {
        "focus": " ".join(["word"] * 60),
        "core_questions": [f"q{i}" for i in range(9)],
        "models_approaches": ["a"] * 12, "themes": ["t"] * 7,
        "example_grants": [{"id": "UM1HG012010", "title": "ok", "why": "w"},
                           {"id": "R01ZZ999999", "title": "fake", "why": "w"}],
        "quiz": [{"q": "q1", "a": "a1"}, {"q": "missing answer"}],
    }
    content, unknown = cards.validate_content(raw, IDS)
    assert len(content["focus"].split()) == 45 and content["focus"].endswith("…")   # safety cap only
    assert len(content["core_questions"]) == 5 and len(content["models_approaches"]) == 8
    assert len(content["themes"]) == 5
    assert [e["id"] for e in content["example_grants"]] == ["UM1HG012010"]   # fake ID dropped
    assert unknown == ["R01ZZ999999"]
    assert content["quiz"] == [{"q": "q1", "a": "a1"}]


def test_build_card_with_model(ollama):
    card = cards.build_card(SUMMARY, {"ollama": {"model": "fake-model", "port": ollama}})
    assert card["portfolio_id"] == "po_pazin_michael" and card["kind"] == "program_officer"
    assert card["content"]["focus"].startswith("Functional genomics")
    assert card["facts"]["n_grants"] == 3                     # facts untouched by the model
    assert card["cited_ids_not_in_portfolio"] == []
    assert card["content"]["example_grants"][0]["full_title"]  # real title from the data
    req = FakeOllama.calls[-1]
    assert req["think"] is False and req["format"] == "json"
    user = req["messages"][-1]["content"]
    assert "[UM1HG012010]" in user and "Gaps and opportunities" in user


def test_build_card_flags_invented_ids(ollama):
    FakeOllama.card_override = {"example_grants": [{"id": "U01HG012010", "title": "x", "why": "y"}]}
    card = cards.build_card(SUMMARY, {"ollama": {"model": "fake-model", "port": ollama}})
    assert card["cited_ids_not_in_portfolio"] == ["U01HG012010"]
    assert card["content"]["example_grants"] == []
    assert "not in this portfolio" in cards.card_fragment(card, "back")


def test_svg_charts():
    bar = cards.svg_bar({"R01": 5, "U01": 2})
    assert bar.startswith("<svg") and ">R01<" in bar and ">5<" in bar
    tl = cards.svg_timeline({"2026": 1, "2028": 4}, soon_year=2027)
    assert tl.count("#ea580c") == 1 and tl.count("#94a3b8") == 1   # only 2026 highlighted
    assert cards.svg_bar({}).startswith("<svg")


def _card(ollama):
    return cards.build_card(SUMMARY, {"ollama": {"model": "fake-model", "port": ollama}},
                            emails={"pazin_michael": "pazinm@mail.nih.gov"})


def test_html_fragments_and_escaping(ollama):
    card = _card(ollama)
    front, back = cards.card_fragment(card, "front"), cards.card_fragment(card, "back")
    assert "Michael Pazin" in front and "pazinm@mail.nih.gov" in front and "What does this officer fund?" in front
    assert "How do noncoding variants change enhancer activity?" in back and "MPRA" in back
    assert "Core questions" in back and "Quiz yourself" in back
    card["content"]["themes"] = ["<script>alert(1)</script>"]
    assert "<script>alert" not in cards.card_fragment(card, "back")
    page = cards.card_page(card, "front", (1280, 720))
    assert "scale(0.666" in page and "@page{size:1280px 720px" in page


@needs_browser
def test_render_cards_and_deck(tmp_path, ollama):
    from pptx import Presentation
    from pypdf import PdfReader

    card = _card(ollama)
    files = cards.render_cards([(card, tmp_path / card["portfolio_id"])])[0]
    assert _png_size(files["front"]) == (1920, 1080) and _png_size(files["back"]) == (1920, 1080)
    assert len(PdfReader(str(files["pdf"])).pages) == 2
    card2 = json.loads(json.dumps(card))
    card2["officer"]["name"] = "Aaron Aardvark"
    files2 = cards.render_cards([(card2, tmp_path / "po_aardvark_aaron")], size=(1280, 720))[0]
    assert _png_size(files2["front"]) == (1280, 720)
    n = cards.build_deck([(card, files), (card2, files2)], tmp_path / "deck.pptx", tmp_path / "deck.pdf")
    prs = Presentation(str(tmp_path / "deck.pptx"))
    assert n == 4 and len(prs.slides) == 4 and prs.slide_width == 12192000
    assert "Aaron Aardvark" in prs.slides[0].notes_slide.notes_text_frame.text   # sorted by last name
    assert len(PdfReader(str(tmp_path / "deck.pdf")).pages) == 4


@needs_browser
def test_cards_cli(tmp_path, ollama):
    summaries = tmp_path / "results" / "summaries"
    summaries.mkdir(parents=True)
    shutil.copy(SUMMARY, summaries / "po_pazin_michael.json")
    shutil.copy(SUMMARY, summaries / "opp_rfa_x.json")          # not a program officer: skipped
    cfg = tmp_path / "config.yaml"
    cfg.write_text(f"summarize:\n  ollama:\n    model: fake-model\n    port: {ollama}\ncards:\n  include: [program_officer]\n")
    res = CliRunner().invoke(main, ["cards", str(summaries), "--config", str(cfg)])
    assert res.exit_code == 0, res.output
    out = tmp_path / "results" / "cards"
    assert (out / "po_pazin_michael_front.png").exists() and not (out / "opp_rfa_x.json").exists()
    assert (out / "deck.pptx").exists() and "deck with 2 slides" in res.output


@needs_browser
def test_render_inside_event_loop(tmp_path, ollama):
    import asyncio

    card = _card(ollama)

    async def inside():
        return cards.render_cards([(card, tmp_path / "x")])

    files = asyncio.run(inside())[0]
    assert _png_size(files["front"]) == (1920, 1080)


LONG_Q = ("How do combinations of noncoding regulatory variants across distal enhancers jointly "
          "alter gene expression in differentiating human cells?")


@needs_browser
def test_text_fits_without_cutting_sentences(tmp_path, ollama):
    """Worst case allowed by the prompt: 5 x 18-word questions, 8 approaches, 5 long
    quiz items, a long focus - everything must fit (smaller font, nothing cut)."""
    FakeOllama.card_override = {
        "focus": "Functional genomics of noncoding variation, enhancer–gene regulation, 3D genome "
                 "structure and predictive models of variant effects across development and disease",
        "core_questions": [LONG_Q] * 5,
        "models_approaches": ["massively parallel reporter assays", "CRISPR interference screens",
                              "single-cell multiome profiling", "iPSC-derived cardiomyocytes",
                              "base editing in primary cells", "Hi-C / Micro-C conformation",
                              "deep learning sequence models", "mouse knock-in models"],
        "quiz": [{"q": "Which high-throughput assay measures the regulatory activity of thousands "
                       "of candidate enhancers at once?", "a": "MPRA in iPSC-derived cells"}] * 5,
    }
    card = _card(ollama)
    card["officer"]["name"] = "Alexandra Konstantinopoulou-Richardson de la Vega"
    res = cards.render_cards([(card, tmp_path / "worst")])[0]
    assert res["clamped"] == []


@needs_browser
def test_impossible_text_is_reported(tmp_path, ollama):
    FakeOllama.card_override = {"core_questions": [" ".join(["word"] * 120)] * 5}
    res = cards.render_cards([(_card(ollama), tmp_path / "x")])[0]
    assert "back:core_questions" in res["clamped"]


def test_card_page_embeds_font_and_fit_script(ollama):
    page = cards.card_page(_card(ollama), "back")
    assert "font-family:'NRInter'" in page and "data:font/woff2;base64," in page
    assert "function nrFit" in page and 'data-field="core_questions"' in page


def test_card_text_cache(tmp_path, ollama):
    cfg = {"ollama": {"model": "fake-model", "port": ollama}}
    c1 = cards.build_card(SUMMARY, cfg, cache_dir=tmp_path)
    n = len(FakeOllama.calls)
    c2 = cards.build_card(SUMMARY, cfg, cache_dir=tmp_path)
    assert len(FakeOllama.calls) == n and c2["content"] == c1["content"]     # no model call
    cards.build_card(SUMMARY, {"ollama": {"model": "fake-model", "port": ollama, "temperature": 0.9}},
                     cache_dir=tmp_path)
    assert len(FakeOllama.calls) == n + 1                                    # content setting changed
