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


@dataclass
class Recognition:
    raw: str
    prompt_tokens: int
    generated_tokens: int
    truncated: bool
    seconds: float


class Engine:
    def __init__(self, model_path: str, idle_unload: float = 900.0, job_timeout: float = 300.0):
        self.model_path = model_path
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

    def submit(self, image: Image.Image, task: str, max_tokens: int) -> Future:
        if task not in PROMPTS:
            raise ValueError(f"unknown task {task!r}; expected one of {sorted(PROMPTS)}")
        fut: Future = Future()
        self._jobs.put((fut, image, task, max_tokens))
        return fut

    def recognize(self, image: Image.Image, task: str = "ocr", max_tokens: int = 4096) -> Recognition:
        return self.submit(image, task, max_tokens).result()

    # ---- worker thread -----------------------------------------------------------

    def _run(self):
        while True:
            try:
                job = self._jobs.get(timeout=30)
            except queue.Empty:
                if self.loaded and time.monotonic() - self._last_used > self.idle_unload:
                    self._unload()
                continue
            fut, image, task, max_tokens = job
            if not fut.set_running_or_notify_cancel():
                continue
            self._busy_since = time.monotonic()
            try:
                fut.set_result(self._recognize(image, task, max_tokens))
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

        self._model = self._processor = None
        gc.collect()
        mx.clear_cache()
        log.info("model unloaded after %.0fs idle", self.idle_unload)

    def _recognize(self, image: Image.Image, task: str, max_tokens: int) -> Recognition:
        from mlx_vlm import stream_generate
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
        try:
            prompt = apply_chat_template(
                self._processor, self._model.config, PROMPTS[task], num_images=1
            )
            t = time.time()
            text, last = [], None
            for r in stream_generate(
                self._model, self._processor, prompt, image=[image],
                max_tokens=max_tokens, temperature=0.0,
            ):
                text.append(r.text)
                last = r
        finally:
            ip.max_pixels = self._default_max_pixels
        gen = getattr(last, "generation_tokens", 0) or 0
        log.info("%s %dx%d: %d tokens in %.1fs%s", task, *image.size, gen, time.time() - t,
                 " (truncated)" if gen >= max_tokens else "")
        return Recognition(
            raw="".join(text).strip(),
            prompt_tokens=getattr(last, "prompt_tokens", 0) or 0,
            generated_tokens=gen,
            truncated=gen >= max_tokens,
            seconds=round(time.time() - t, 2),
        )
