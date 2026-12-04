"""PaddleOCR-VL inference on a single dedicated MLX thread.

MLX streams belong to the thread that created them, so the model is loaded and
every generation runs on one worker thread fed by a queue. REST and MCP requests
both go through `Engine.recognize`, which blocks the caller (not the event loop
when awaited via `asyncio.wrap_future`). The model loads lazily on first use and
is dropped again after `idle_unload` seconds without work.
"""

from __future__ import annotations

import faulthandler
import gc
import logging
import os
import queue
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

log = logging.getLogger("paddleocr_service")

PROMPTS = {
    "ocr": "OCR:",
    "table": "Table Recognition:",
    "formula": "Formula Recognition:",
    "chart": "Chart Recognition:",
    "spotting": "Spotting:",
    "seal": "Seal Recognition:",
}

# Upstream PaddleOCR-VL-1.8 recipe: a larger pixel budget only for spotting
# (and a 2x upscale of small images). Raising it for the other tasks made
# full-page OCR worse in testing (spotting-style output, scrambled tables).
SPOTTING_MAX_PIXELS = 2048 * 28 * 28


# Degenerate repetition ("47 47 47 ...", "|---|---|..." forever) on chart and table pages.
LOOP_MIN_CHARS = 300   # the repeated tail must cover at least this much text
LOOP_MIN_REPEATS = 6
LOOP_MAX_PERIOD = 160
LOOP_CHECK_EVERY = 32  # tokens
RETRY_REPETITION_PENALTY = 1.05
LAYOUT_CONF = 0.5


def find_loop(text: str) -> int | None:
    """If `text` ends in a repetition loop, return the offset where the loop starts."""
    tail_len = min(len(text), LOOP_MAX_PERIOD * LOOP_MIN_REPEATS + LOOP_MIN_CHARS)
    tail = text[-tail_len:]
    for p in range(1, LOOP_MAX_PERIOD + 1):
        unit = tail[-p:]
        k = 1
        while (k + 1) * p <= len(tail) and tail[-(k + 1) * p:-k * p] == unit:
            k += 1
        if k >= LOOP_MIN_REPEATS and k * p >= LOOP_MIN_CHARS:
            # walk back over the whole repeated run, keep one copy of the unit
            start = len(text) - k * p
            while start - p >= 0 and text[start - p:start] == unit:
                start -= p
            return start + p
    return None


@dataclass
class Recognition:
    raw: str
    prompt_tokens: int
    generated_tokens: int
    truncated: bool
    seconds: float
    looped: bool = False   # the model got stuck repeating; text after the loop is missing
    retried: bool = False  # a loop was hit and the page was re-read with a repetition penalty


class Engine:
    def __init__(self, model_path: str, idle_unload: float = 900.0, job_timeout: float = 300.0,
                 layout_path: str | None = None):
        self.model_path = model_path
        self.layout_path = layout_path
        self._layout_model = None
        self.idle_unload = idle_unload
        self.job_timeout = job_timeout
        self._busy_since: float | None = None
        self._jobs: queue.Queue = queue.Queue()
        self._model = None
        self._processor = None
        self._default_max_pixels = None
        self._last_used = 0.0
        self._thread = threading.Thread(target=self._run, name="mlx-worker", daemon=True)
        self._thread.start()
        threading.Thread(target=self._watchdog, name="mlx-watchdog", daemon=True).start()

    # ---- public API (any thread) -------------------------------------------------

    @property
    def loaded(self) -> bool:
        return self._model is not None

    @property
    def has_layout(self) -> bool:
        return bool(self.layout_path) and os.path.isfile(
            os.path.join(self.layout_path, "model.safetensors"))

    def submit(self, image: Image.Image, task: str, max_tokens: int, retry: bool = True) -> Future:
        """retry: on a repetition loop, read again once with a repetition penalty."""
        if task not in PROMPTS:
            raise ValueError(f"unknown task {task!r}; expected one of {sorted(PROMPTS)}")
        fut: Future = Future()
        self._jobs.put((fut, self._recognize, (image, task, max_tokens, retry)))
        return fut

    def submit_layout(self, image: Image.Image) -> Future:
        """Layout blocks [{label, box [x0,y0,x1,y1] px, score}] in reading order."""
        fut: Future = Future()
        self._jobs.put((fut, self._layout, (image,)))
        return fut

    def recognize(self, image: Image.Image, task: str = "ocr", max_tokens: int = 4096) -> Recognition:
        return self.submit(image, task, max_tokens).result()

    # ---- worker thread -----------------------------------------------------------

    def _run(self):
        while True:
            try:
                job = self._jobs.get(timeout=30)
            except queue.Empty:
                if ((self.loaded or self._layout_model is not None)
                        and time.monotonic() - self._last_used > self.idle_unload):
                    self._unload()
                continue
            fut, fn, args = job
            if not fut.set_running_or_notify_cancel():
                continue
            self._busy_since = time.monotonic()
            try:
                fut.set_result(fn(*args))
            except BaseException as e:  # report to the caller, keep the worker alive
                log.exception("recognition failed")
                fut.set_exception(e)
            finally:
                self._busy_since = None
                self._last_used = time.monotonic()

    def _watchdog(self):
        # A page takes seconds; a job stuck this long means the MLX thread is wedged.
        # Exit so launchd (KeepAlive) restarts a clean process.
        while True:
            time.sleep(10)
            since = self._busy_since
            if since is not None and time.monotonic() - since > self.job_timeout:
                log.critical("job running for over %.0fs; dumping stacks and exiting", self.job_timeout)
                faulthandler.dump_traceback(all_threads=True)
                os._exit(70)

    def _load(self):
        from mlx_vlm import load

        log.info("loading model from %s", self.model_path)
        t = time.time()
        self._model, self._processor = load(self.model_path)
        self._default_max_pixels = self._processor.image_processor.max_pixels
        log.info("model loaded from %s in %.1fs", self.model_path, time.time() - t)

    def _unload(self):
        import mlx.core as mx

        self._model = self._processor = self._layout_model = None
        gc.collect()
        mx.clear_cache()
        log.info("model unloaded after %.0fs idle", self.idle_unload)

    def _layout(self, image: Image.Image) -> list[dict]:
        if self._layout_model is None:
            from mlx_vlm.utils import load_model

            t = time.time()
            self._layout_model = load_model(Path(self.layout_path))
            self._layout_model.eval()
            log.info("layout model loaded from %s in %.1fs", self.layout_path, time.time() - t)
        w, h = image.size
        t = time.time()
        blocks = []
        for b in self._layout_model.detect(image.convert("RGB"), conf=LAYOUT_CONF):
            y0, x0, y1, x1 = b["bbox"]  # 0-1000
            box = [max(0, int(x0 / 1000 * w)), max(0, int(y0 / 1000 * h)),
                   min(w, int(x1 / 1000 * w) + 1), min(h, int(y1 / 1000 * h) + 1)]
            if box[2] > box[0] and box[3] > box[1]:
                blocks.append({"label": b["label"], "box": box, "score": b["score"],
                               "order": b["reading_order"]})
        blocks.sort(key=lambda b: b["order"])
        log.info("layout %dx%d: %d blocks in %.2fs", w, h, len(blocks), time.time() - t)
        return blocks

    def _recognize(self, image: Image.Image, task: str, max_tokens: int,
                   retry: bool = True) -> Recognition:
        from mlx_vlm.prompt_utils import apply_chat_template

        if not self.loaded:
            self._load()
        image = image.convert("RGB")
        ip = self._processor.image_processor
        if task == "spotting":
            w, h = image.size
            if w < 1500 and h < 1500:
                image = image.resize((w * 2, h * 2), Image.Resampling.LANCZOS)
            ip.max_pixels = SPOTTING_MAX_PIXELS
        else:
            ip.max_pixels = self._default_max_pixels
        t = time.time()
        try:
            prompt = apply_chat_template(
                self._processor, self._model.config, PROMPTS[task], num_images=1
            )
            text, gen, ptok, loop_at = self._generate(prompt, image, max_tokens, None)
            retried = False
            if loop_at is not None and retry:
                log.info("%s: repetition loop after %d tokens; retrying with penalty", task, gen)
                retried = True
                text2, gen2, ptok, loop2 = self._generate(
                    prompt, image, max_tokens, RETRY_REPETITION_PENALTY)
                if loop2 is None or loop2 > loop_at:  # keep whichever got further cleanly
                    text, gen, loop_at = text2, gen + gen2, loop2
                else:
                    gen += gen2
        finally:
            ip.max_pixels = self._default_max_pixels
        looped = loop_at is not None
        if looped:
            text = text[:loop_at]
        truncated = not looped and gen >= max_tokens
        log.info("%s %dx%d: %d tokens in %.1fs%s", task, *image.size, gen, time.time() - t,
                 " (looped)" if looped else " (retried ok)" if retried else
                 " (truncated)" if truncated else "")
        return Recognition(
            raw=text.strip(),
            prompt_tokens=ptok,
            generated_tokens=gen,
            truncated=truncated,
            seconds=round(time.time() - t, 2),
            looped=looped,
            retried=retried,
        )

    def _generate(self, prompt, image, max_tokens, repetition_penalty):
        """Stream tokens, stopping early on a repetition loop.

        Returns (text, generated_tokens, prompt_tokens, loop_start or None).
        """
        from mlx_vlm import stream_generate

        kw = {}
        if repetition_penalty:
            kw = {"repetition_penalty": repetition_penalty, "repetition_context_size": 64}
        parts, n, last, loop_at = [], 0, None, None
        for r in stream_generate(
            self._model, self._processor, prompt, image=[image],
            max_tokens=max_tokens, temperature=0.0, **kw,
        ):
            parts.append(r.text)
            last = r
            n += 1
            if n % LOOP_CHECK_EVERY == 0:
                loop_at = find_loop("".join(parts))
                if loop_at is not None:
                    break
        text = "".join(parts)
        if loop_at is None:
            loop_at = find_loop(text)
        gen = getattr(last, "generation_tokens", 0) or n
        ptok = getattr(last, "prompt_tokens", 0) or 0
        return text, gen, ptok, loop_at
