"""Card illustrations: prompts, caching, Ollama unload, failures, layout, atlas, CLI."""

import json
import shutil
from pathlib import Path

import pytest
from click.testing import CliRunner
from conftest import FakeOllama, make_po_summary

from nih_reporter import cards, illustrate
from nih_reporter.cli import main
from nih_reporter.llm import OllamaClient

DATA = Path(__file__).parent / "data"
FAKE = {"backend": "fake", "size": 256}


class CountingBackend(illustrate.FakeBackend):
    def __init__(self, icfg, fail_for=()):
        super().__init__(icfg)
        self.drawn, self.fail_for = [], set(fail_for)

    def generate(self, prompt, negative, seed, out_path):
        if any(f in prompt for f in self.fail_for):
            raise RuntimeError("CUDA out of memory (simulated)")
        self.drawn.append(prompt)
        super().generate(prompt, negative, seed, out_path)


def _cards_dir(tmp_path, port, n=2):
    out = tmp_path / "cards"
    out.mkdir()
    client = OllamaClient("fake-model", port=port)
    paths = []
    for i, theme in enumerate(["genomics", "immunology", "neuroscience"][:n]):
        card = cards.build_card(DATA / "summary_po.json", {"ollama": {"model": "fake-model", "port": port}})
        card["portfolio_id"] = f"po_officer_{i}"
        card["content"]["themes"] = [theme, "x"]
        p = out / f"po_officer_{i}.json"
        p.write_text(json.dumps(card))
        paths.append(p)
    return out, paths, client


def _unloads():
    return [c for c in FakeOllama.calls if c.get("keep_alive") == 0 and "messages" not in c and "input" not in c]


def test_config_and_keys():
    assert not illustrate.enabled(None) and not illustrate.enabled({"backend": "none"})
    assert illustrate.enabled({"backend": "diffusers"})
    c = illustrate.image_config({"backend": "diffusers"})
    assert c["model"].endswith("stable-diffusion-xl-base-1.0") and c["vae"].endswith("sdxl-vae-fp16-fix")
    k = illustrate.image_key("p", c, 1)
    assert k == illustrate.image_key("p", c, 1)
    assert k != illustrate.image_key("p2", c, 1) != illustrate.image_key("p", {**c, "style": "oil painting"}, 1)
    assert illustrate.seed_for("po_a") == illustrate.seed_for("po_a") != illustrate.seed_for("po_b")


def test_image_prompt_from_llm_and_cache(tmp_path, ollama):
    out, paths, client = _cards_dir(tmp_path, ollama, n=1)
    card = json.loads(paths[0].read_text())
    icfg = illustrate.image_config(FAKE)
    p1 = illustrate.image_prompt(card, icfg, client, tmp_path / "prompts")
    assert "genomics" in p1
    n = len(FakeOllama.calls)
    assert illustrate.image_prompt(card, icfg, client, tmp_path / "prompts") == p1 and len(FakeOllama.calls) == n
    assert "genomics" in illustrate.image_prompt(card, icfg, None)          # fallback without an LLM


def test_illustrate_draws_caches_and_unloads(tmp_path, ollama):
    out, paths, client = _cards_dir(tmp_path, ollama)
    be = CountingBackend(illustrate.image_config(FAKE))
    man = illustrate.illustrate_cards(paths, out, FAKE, client, backend=be)
    assert set(man) == {"po_officer_0", "po_officer_1"} and len(be.drawn) == 2
    assert all((out / e["path"]).exists() for e in man.values())
    assert json.loads((out / "images" / "manifest.json").read_text()) == man
    assert len(_unloads()) == 1                                    # Ollama freed the GPU once
    assert be.drawn[0].startswith("clean editorial scientific illustration")   # style first (CLIP cuts at 77 tokens)
    FakeOllama.calls = []
    be2 = CountingBackend(illustrate.image_config(FAKE))
    assert illustrate.illustrate_cards(paths, out, FAKE, client, backend=be2) == man
    assert be2.drawn == [] and _unloads() == []                     # all cached: no unload, no drawing
    be3 = CountingBackend(illustrate.image_config(FAKE))
    illustrate.illustrate_cards(paths, out, FAKE, client, backend=be3, force=True)
    assert len(be3.drawn) == 2
    illustrate.illustrate_cards(paths, out, {**FAKE, "style": "watercolour"}, client, backend=be3)
    assert len(be3.drawn) == 4                                     # style change redraws


def test_one_failure_does_not_stop_the_rest(tmp_path, ollama):
    out, paths, client = _cards_dir(tmp_path, ollama)
    be = CountingBackend(illustrate.image_config(FAKE), fail_for=["immunology"])
    man = illustrate.illustrate_cards(paths, out, FAKE, client, backend=be)
    assert set(man) == {"po_officer_0"}


def test_missing_gpu_stack_is_not_fatal(tmp_path, ollama, monkeypatch):
    out, paths, client = _cards_dir(tmp_path, ollama, n=1)

    def no_torch(self):
        raise illustrate.ImageError("Image generation needs PyTorch + diffusers")

    monkeypatch.setattr(illustrate.DiffusersBackend, "_load", no_torch)
    assert illustrate.illustrate_safely(paths, out, {"backend": "diffusers"}, client) == {}
    assert json.loads((out / "images" / "manifest.json").read_text()) == {}


def test_merge_illustration(tmp_path, ollama):
    out, paths, client = _cards_dir(tmp_path, ollama, n=1)
    man = illustrate.illustrate_cards(paths, out, FAKE, client)
    card = json.loads(paths[0].read_text())
    merged = illustrate.merge_illustration(card, man, out)
    assert merged["illustration"]["data_uri"].startswith("data:image/jpeg;base64,")
    assert "illustration" not in card                              # original untouched
    assert "illustration" not in illustrate.merge_illustration(card, {}, out)
    (out / man["po_officer_0"]["path"]).unlink()
    assert "illustration" not in illustrate.merge_illustration(card, man, out)


def test_front_layout_with_image(tmp_path, ollama):
    out, paths, client = _cards_dir(tmp_path, ollama, n=1)
    man = illustrate.illustrate_cards(paths, out, FAKE, client)
    card = illustrate.merge_illustration(json.loads(paths[0].read_text()), man, out)
    front = cards.card_fragment(card, "front")
    assert '<img src="data:image/jpeg;base64,' in front and "AI illustration" in front
    assert "stable-diffusion-xl-base-1.0" in front and "Top organizations" in front
    plain = cards.card_fragment(json.loads(paths[0].read_text()), "front")
    assert "<img" not in plain and "Top organizations" in plain


def _browser_ok():
    from nih_reporter import browser
    try:
        browser.check(install=False)
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _browser_ok(), reason="Playwright/Chromium not available")
def test_render_with_image_fits(tmp_path, ollama):
    from test_cards import _png_size

    out, paths, client = _cards_dir(tmp_path, ollama, n=1)
    man = illustrate.illustrate_cards(paths, out, FAKE, client)
    card = illustrate.merge_illustration(json.loads(paths[0].read_text()), man, out)
    card["facts"]["activity_codes"] = {f"R0{i}": 10 - i for i in range(8)}
    card["facts"]["project_end_years"] = {str(2026 + i): i + 1 for i in range(6)}
    card["facts"]["top_organizations"] = ["UNIVERSITY OF CALIFORNIA, SAN FRANCISCO SCHOOL OF MEDICINE",
                                          "BROAD INSTITUTE, INC.", "JOHNS HOPKINS UNIVERSITY"]
    res = cards.render_cards([(card, tmp_path / "c")])[0]
    assert res["clamped"] == [] and _png_size(res["front"]) == (1920, 1080)


@pytest.mark.skipif(not _browser_ok(), reason="Playwright/Chromium not available")
def test_make_cards_and_illustrate_cli(tmp_path, ollama):
    summaries = tmp_path / "results" / "summaries"
    summaries.mkdir(parents=True)
    shutil.copy(DATA / "summary_po.json", summaries / "po_pazin_michael.json")
    cfg = tmp_path / "config.yaml"
    cfg.write_text(f"summarize:\n  ollama:\n    model: fake-model\n    port: {ollama}\n"
                   f"cards:\n  image:\n    backend: fake\n    size: 256\n")
    r = CliRunner().invoke(main, ["cards", str(summaries), "--config", str(cfg)])
    assert r.exit_code == 0, r.output
    out = tmp_path / "results" / "cards"
    man = json.loads((out / "images" / "manifest.json").read_text())
    assert "po_pazin_michael" in man
    r = CliRunner().invoke(main, ["illustrate", str(out), "--config", str(cfg), "--force"])
    assert r.exit_code == 0, r.output
    assert "1 of 1 cards have an illustration" in r.output and "deck (2 slides)" in r.output
    r = CliRunner().invoke(main, ["cards", str(summaries), "--config", str(cfg), "--no-images", "--no-deck"])
    assert r.exit_code == 0


def test_atlas_viewer_shows_illustration(tmp_path, ollama):
    from nih_reporter import atlas as nratlas

    client = OllamaClient("fake-model", port=ollama)
    sp = make_po_summary(tmp_path / "results", "ada_lovelace", "Ada Lovelace", "genomics", with_card=True)
    cards_dir = tmp_path / "results" / "cards"
    illustrate.illustrate_cards([cards_dir / "po_ada_lovelace.json"], cards_dir, FAKE, client)
    with nratlas.Atlas(tmp_path / "atlas") as a:
        a.add_summary(sp, {"embed_model": "nomic-embed-text"}, client)
    nratlas.build(tmp_path / "atlas", {"embed_model": "nomic-embed-text"}, client)
    assert "data:image/jpeg;base64," in (tmp_path / "atlas" / "network.html").read_text()


def test_setup_images_without_torch(monkeypatch):
    import builtins
    real = builtins.__import__

    def fake_import(name, *a, **k):
        if name == "torch":
            raise ImportError("no torch")
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(illustrate.ImageError, match="PyTorch is not installed"):
        illustrate.check({})
