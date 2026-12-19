"""Optional AI illustrations for the flashcards (decorative, never informational).

For each card the local LLM writes an image prompt from the card's focus, themes and
models & approaches (cached like the card text). Then a local image model draws one
picture per card (default: SDXL 1.0 base in fp16 with the fp16-safe VAE, via diffusers,
which runs well on V100s). Images are cached by everything that affects them, so an
unchanged card is never re-drawn. Before drawing, Ollama is asked to unload its models so
the image model has the GPU.

Outputs (in the cards folder):
  images/{sha}.png        full-size images (cache)
  images/manifest.json    {portfolio_id: {path, prompt, model, sha}}  <- read by rendering,
                          the deck and the atlas (cards themselves are not modified)

Failures never fail the pipeline: a card without an image renders as before.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
import time
import zlib
from pathlib import Path
from typing import Any, Protocol

from .llm import LLMError, OllamaClient
from .pipeline import read_json, write_json
from .summarize import REPO_ROOT, Prompt

log = logging.getLogger(__name__)

DEFAULTS: dict[str, Any] = {
    "backend": "none",                                   # none | diffusers | fake (tests)
    "model": "stabilityai/stable-diffusion-xl-base-1.0",
    "vae": "madebyollin/sdxl-vae-fp16-fix",              # stock SDXL VAE overflows in fp16
    "steps": 30,
    "size": 1024,
    "guidance": 6.5,
    "style": "clean editorial scientific illustration, soft lighting, muted palette, high detail",
    "negative": ("text, letters, words, numbers, labels, caption, watermark, signature, logo, chart, "
                 "people, faces, hands, gore, blurry, low quality, deformed"),
    "cache_dir": None,                                   # Hugging Face cache (HF_HOME if unset)
    "device": "cuda",
    "prompt": "workflow/prompts/image_prompt.txt",
}
MANIFEST = "manifest.json"


class ImageError(RuntimeError):
    pass


def image_config(cfg: dict[str, Any] | None) -> dict[str, Any]:
    return {**DEFAULTS, **{k: v for k, v in (cfg or {}).items() if v is not None}}


def enabled(cfg: dict[str, Any] | None) -> bool:
    return image_config(cfg)["backend"] not in ("none", "", None, False)


def seed_for(portfolio_id: str) -> int:
    """Stable seed per card, so the same prompt draws the same picture on every run."""
    return zlib.crc32(portfolio_id.encode()) % (2 ** 31)


def image_key(prompt: str, icfg: dict[str, Any], seed: int) -> str:
    parts = [icfg["backend"], icfg["model"], icfg["vae"], prompt, icfg["style"], icfg["negative"], seed,
             int(icfg["steps"]), int(icfg["size"]), float(icfg["guidance"])]
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:20]


# ------------------------------------------------------------------ prompts

def _fallback_prompt(card: dict[str, Any]) -> str:
    c = card.get("content") or {}
    themes = ", ".join((c.get("themes") or [])[:3])
    models = ", ".join((c.get("models_approaches") or [])[:3])
    return f"A single scientific scene evoking {themes or 'biomedical research'}, featuring {models or 'laboratory research'}"


def image_prompt(card: dict[str, Any], icfg: dict[str, Any], client: OllamaClient | None,
                 cache_dir: Path | None = None) -> str:
    """Image prompt for one card, written by the local LLM (cached); falls back to a
    prompt built from the card's themes and models if the LLM isn't available."""
    c = card.get("content") or {}
    if client is None:
        return _fallback_prompt(card)
    path = Path(icfg["prompt"])
    if not path.is_absolute() and not path.exists() and (REPO_ROOT / path).exists():
        path = REPO_ROOT / path
    prompt = Prompt(path)
    system, user = prompt.render(focus=c.get("focus") or "", themes="; ".join(c.get("themes") or []),
                                 models="; ".join(c.get("models_approaches") or []))
    key = hashlib.sha256(json.dumps([client.content_key(), system, user]).encode()).hexdigest()
    cfile = cache_dir / f"{card['portfolio_id']}.json" if cache_dir else None
    if cfile and cfile.exists():
        cached = read_json(cfile)
        if cached.get("cache_key") == key:
            return cached["prompt"]
    try:
        text = " ".join(str(client.chat_json(system, user).get("prompt") or "").split())
        if not text:
            raise ValueError("empty prompt")
    except (LLMError, ValueError) as err:
        log.warning("Image prompt for %s: model failed (%s); using a prompt from the card's themes",
                    card.get("portfolio_id"), err)
        return _fallback_prompt(card)
    text = " ".join(text.split()[:80])
    if cfile:
        write_json({"cache_key": key, "prompt": text}, cfile)
    return text


# ------------------------------------------------------------------ backends

class ImageBackend(Protocol):
    name: str

    def generate(self, prompt: str, negative: str, seed: int, out_path: Path) -> None: ...


class FakeBackend:
    """Deterministic gradient images (tests / dry runs; needs only Pillow)."""
    name = "fake"

    def __init__(self, icfg: dict[str, Any]):
        self.size = int(icfg["size"])

    def generate(self, prompt: str, negative: str, seed: int, out_path: Path) -> None:
        from PIL import Image, ImageDraw

        h = hashlib.sha256(f"{prompt}{seed}".encode()).digest()
        a, b = (h[0], h[1], h[2]), (h[3], h[4], h[5])
        img = Image.new("RGB", (self.size, self.size))
        d = ImageDraw.Draw(img)
        for y in range(self.size):
            t = y / max(1, self.size - 1)
            d.line([(0, y), (self.size, y)], fill=tuple(int(a[i] * (1 - t) + b[i] * t) for i in range(3)))
        r = self.size // 4
        d.ellipse([self.size // 2 - r, self.size // 2 - r, self.size // 2 + r, self.size // 2 + r],
                  fill=(h[6], h[7], h[8]))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        img.save(out_path)


class DiffusersBackend:
    """SDXL (or another diffusers text-to-image model) on the local GPU, fp16."""
    name = "diffusers"

    def __init__(self, icfg: dict[str, Any]):
        self.icfg = icfg
        self.pipe = None

    def _load(self):
        try:
            import torch
            from diffusers import AutoencoderKL, AutoPipelineForText2Image
        except ImportError as err:
            raise ImageError("Image generation needs PyTorch + diffusers: rebuild the conda env from "
                             "environment.yml (or set cards.image.backend: none).") from err
        dev = self.icfg["device"]
        if dev == "cuda" and not torch.cuda.is_available():
            raise ImageError("No CUDA GPU visible: run on a GPU node, or set cards.image.backend: none.")
        dtype = torch.float16 if dev == "cuda" else torch.float32
        kw: dict[str, Any] = {"torch_dtype": dtype, "cache_dir": self.icfg.get("cache_dir")}
        t0 = time.monotonic()
        if self.icfg.get("vae"):
            kw["vae"] = AutoencoderKL.from_pretrained(self.icfg["vae"], torch_dtype=dtype,
                                                      cache_dir=self.icfg.get("cache_dir"))
        try:
            pipe = AutoPipelineForText2Image.from_pretrained(self.icfg["model"], variant="fp16", use_safetensors=True, **kw)
        except (OSError, ValueError):  # model without an fp16 variant
            pipe = AutoPipelineForText2Image.from_pretrained(self.icfg["model"], use_safetensors=True, **kw)
        pipe = pipe.to(dev)
        if hasattr(pipe, "enable_vae_tiling"):
            pipe.enable_vae_tiling()
        pipe.set_progress_bar_config(disable=True)
        self.torch, self.pipe = torch, pipe
        log.info("Loaded %s on %s in %.0fs", self.icfg["model"], dev, time.monotonic() - t0)

    def generate(self, prompt: str, negative: str, seed: int, out_path: Path) -> None:
        if self.pipe is None:
            self._load()
        size = int(self.icfg["size"])
        gen = self.torch.Generator(device=self.icfg["device"]).manual_seed(seed)
        img = self.pipe(prompt=prompt, negative_prompt=negative, num_inference_steps=int(self.icfg["steps"]),
                        guidance_scale=float(self.icfg["guidance"]), width=size, height=size,
                        generator=gen).images[0]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        img.save(out_path)


def get_backend(icfg: dict[str, Any]) -> ImageBackend:
    b = icfg["backend"]
    if b == "diffusers":
        return DiffusersBackend(icfg)
    if b == "fake":
        return FakeBackend(icfg)
    raise ImageError(f"Unknown cards.image.backend '{b}' (use none or diffusers)")


# ------------------------------------------------------------------ GPU sharing with Ollama

def unload_ollama(client: OllamaClient | None) -> list[str]:
    """Ask Ollama to unload every loaded model (frees the GPU for the image model).
    Ollama reloads a model on its own the next time it's used."""
    if client is None:
        return []
    try:
        resp = client.session.get(f"{client.base_url}/api/ps", timeout=10)
        loaded = [m.get("name") or m.get("model") for m in resp.json().get("models", [])]
    except Exception as err:
        log.warning("Could not list loaded Ollama models (%s); not unloading", err)
        return []
    for name in loaded:
        try:
            client.session.post(f"{client.base_url}/api/generate",
                                json={"model": name, "keep_alive": 0}, timeout=60)
        except Exception as err:
            log.warning("Could not unload %s from Ollama (%s)", name, err)
    if loaded:
        log.info("Unloaded from Ollama to free the GPU: %s", ", ".join(loaded))
    return loaded


# ------------------------------------------------------------------ the batch step

def illustrate_cards(card_paths: list[str | Path], cards_dir: str | Path, cfg: dict[str, Any] | None,
                     client: OllamaClient | None, backend: ImageBackend | None = None,
                     force: bool = False) -> dict[str, Any]:
    """Draw (or reuse) one image per card and write images/manifest.json.
    Returns the manifest."""
    icfg = image_config(cfg)
    cards_dir = Path(cards_dir)
    img_dir = cards_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    cards = [read_json(p) for p in card_paths]

    # 1. prompts first, while the LLM is still loaded
    prompts = {c["portfolio_id"]: image_prompt(c, icfg, client, img_dir / "prompts") for c in cards}
    todo = []
    manifest: dict[str, Any] = {}
    for c in cards:
        pid = c["portfolio_id"]
        seed = seed_for(pid)
        sha = image_key(prompts[pid], icfg, seed)
        path = img_dir / f"{sha}.png"
        entry = {"path": f"images/{path.name}", "prompt": prompts[pid], "model": icfg["model"],
                 "backend": icfg["backend"], "sha": sha, "seed": seed}
        if path.exists() and not force:
            manifest[pid] = entry
        else:
            todo.append((pid, seed, path, entry))

    # 2. free the GPU and draw only what isn't cached
    if todo:
        unload_ollama(client)
        backend = backend or get_backend(icfg)
        for i, (pid, seed, path, entry) in enumerate(todo, 1):
            t0 = time.monotonic()
            try:
                # style first: CLIP reads only 77 tokens, so a long scene prompt is cut at its
                # end rather than losing the style (the cache key holds both parts unchanged)
                full = f"{icfg['style']}. {prompts[pid]}" if icfg["style"] else prompts[pid]
                backend.generate(full, icfg["negative"], seed, path)
                manifest[pid] = entry
                log.info("Image %d/%d for %s in %.1fs", i, len(todo), pid, time.monotonic() - t0)
            except ImageError:
                raise
            except Exception as err:  # decorative: one failure never stops the run
                log.warning("Image for %s failed (%s); the card will have no image", pid, err)
    log.info("Images: %d drawn, %d from cache", sum(1 for t in todo if t[0] in manifest),
             len(cards) - len(todo))
    write_json(manifest, img_dir / MANIFEST)
    return manifest


def illustrate_safely(card_paths, cards_dir, cfg, client, backend=None, force=False) -> dict[str, Any]:
    """illustrate_cards, but a missing GPU/library only logs a warning (empty manifest)."""
    try:
        return illustrate_cards(card_paths, cards_dir, cfg, client, backend, force)
    except ImageError as err:
        log.warning("No card images this run: %s", err)
        write_json({}, Path(cards_dir) / "images" / MANIFEST)
        return {}


# ------------------------------------------------------------------ rendering helpers

def thumb_data_uri(path: str | Path, max_px: int = 768, quality: int = 85) -> str:
    """A downscaled JPEG data URI (~100 KB), so cards and network.html stay self-contained."""
    from PIL import Image

    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((max_px, max_px))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=quality, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def load_manifest(cards_dir: str | Path) -> dict[str, Any]:
    p = Path(cards_dir) / "images" / MANIFEST
    return read_json(p) if p.exists() else {}


def merge_illustration(card: dict[str, Any], manifest: dict[str, Any] | None,
                       cards_dir: str | Path) -> dict[str, Any]:
    """Return the card with ``illustration`` {data_uri, prompt, model} if it has an image."""
    entry = (manifest or {}).get(card.get("portfolio_id"))
    if not entry:
        return card
    path = Path(cards_dir) / entry["path"]
    if not path.exists():
        return card
    try:
        uri = thumb_data_uri(path)
    except Exception as err:
        log.warning("Could not read image %s (%s)", path, err)
        return card
    return {**card, "illustration": {"data_uri": uri, "prompt": entry.get("prompt"), "model": entry.get("model")}}


# ------------------------------------------------------------------ setup check

def check(cfg: dict[str, Any] | None, draw: bool = True) -> dict[str, Any]:
    """Environment check for `nih-reporter setup --images`: PyTorch + CUDA + V100 support,
    then (optionally) download the model and draw one small test image."""
    icfg = image_config(cfg)
    try:
        import torch
    except ImportError as err:
        raise ImageError("PyTorch is not installed in this env: rebuild it from environment.yml") from err
    info: dict[str, Any] = {"torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
                            "torch_cuda": torch.version.cuda}
    if not info["cuda_available"]:
        raise ImageError(f"PyTorch {torch.__version__} sees no CUDA GPU (run this on a GPU node).")
    cap = torch.cuda.get_device_capability(0)
    info["device"] = torch.cuda.get_device_name(0)
    info["capability"] = f"sm_{cap[0]}{cap[1]}"
    info["arch_list"] = torch.cuda.get_arch_list()
    if info["capability"] not in info["arch_list"] and not any(
            a.startswith("compute_") and int(a.split("_")[1]) <= cap[0] * 10 + cap[1] for a in info["arch_list"]):
        raise ImageError(f"This PyTorch build has no kernels for {info['device']} ({info['capability']}); "
                         f"built for {info['arch_list']}. Pin a CUDA 12 build (see environment.yml).")
    x = torch.randn(256, 256, device="cuda", dtype=torch.float16)
    info["fp16_matmul_ok"] = bool(torch.isfinite(x @ x).all().item())
    if draw:
        import tempfile
        small = {**icfg, "backend": "diffusers", "size": 512, "steps": 12}
        be = DiffusersBackend(small)
        t0 = time.monotonic()
        out = Path(tempfile.mkdtemp()) / "test.png"
        be.generate("a stylised DNA double helix, " + icfg["style"], icfg["negative"], 1, out)
        info["test_image"] = str(out)
        info["test_seconds"] = round(time.monotonic() - t0, 1)
    return info
