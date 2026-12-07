"""PaddleOCR-VL inference on a single dedicated MLX thread.

MLX streams belong to the thread that created them, so the model is loaded and
every generation runs on one worker thread fed by a queue. REST and MCP requests
both go through `Engine.submit` / `Engine.submit_batch`, which do not block the
event loop when awaited via `asyncio.wrap_future`. Sibling page and region jobs
are batched through `BatchGenerator` so multiple crops or pages decode together.
The model loads lazily on first use (or on startup with `preload=True`) and is
dropped after `idle_unload` seconds without work (`idle_unload <= 0` keeps it
resident).
"""

from __future__ import annotations

import faulthandler
import gc
import logging
import os
import queue
import re
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path

import numpy as np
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
DEFAULT_BATCH_SIZE = 4
LAYOUT_IMG_SIZE = 1024

# Degenerate repetition ("47 47 47 ...", "|---|---|..." or drifting <|LOC_...|> lines).
LOOP_MIN_CHARS = 300   # the repeated tail must cover at least this much text
LOOP_MIN_REPEATS = 6
LOOP_SHORT_REPEATS = 40  # 1-4 char units with a letter/digit ("0", "47 ") are caught early
LOOP_MAX_PERIOD = 320
LOOP_CHECK_EVERY = 32  # tokens
# Spotting lines that repeat with coordinates creeping by at most this much (0-1000 grid)
# per repeat are a loop; the same text at a new line position (a column of "Yes") is not.
LOOP_LOC_MAX_DRIFT = 4
RETRY_REPETITION_PENALTY = 1.05
LAYOUT_CONF = 0.5

_LOC_RE = re.compile(r"<\|LOC_(\d+)\|>")
_LOC_NORM = "<|LOC_000|>"
_TAIL_WINDOW = LOOP_MAX_PERIOD * LOOP_MIN_REPEATS + LOOP_MIN_CHARS + 512


def _normalize_loc(s: str, base: int = 0) -> tuple[str, list[int] | None]:
    """Canonicalize `<|LOC_...|>` coordinates so drifting spotting loops match.

    Returns the normalized text and, if anything changed, a map from each normalized
    offset (plus one past the end) to the offset in `s` (shifted by `base`).
    """
    if "<|LOC_" not in s:
        return s, None
    chars: list[str] = []
    offsets: list[int] = []
    pos = 0
    for m in _LOC_RE.finditer(s):
        for idx in range(pos, m.start()):
            chars.append(s[idx])
            offsets.append(base + idx)
        for ch in _LOC_NORM:
            chars.append(ch)
            offsets.append(base + m.start())
        pos = m.end()
    for idx in range(pos, len(s)):
        chars.append(s[idx])
        offsets.append(base + idx)
    offsets.append(base + len(s))
    return "".join(chars), offsets


def _locs(text: str, span: tuple[int, int]) -> list[int]:
    return [int(v) for v in _LOC_RE.findall(text[span[0]:span[1]])]


def _loc_close(a: list[int], b: list[int]) -> bool:
    """True if two repeats carry the same LOC coordinates, give or take LOOP_LOC_MAX_DRIFT."""
    return len(a) == len(b) and all(abs(x - y) <= LOOP_LOC_MAX_DRIFT for x, y in zip(a, b))


def find_loop(text: str) -> int | None:
    """If `text` ends in a repetition loop, return the offset where the loop starts."""
    if len(text) < LOOP_SHORT_REPEATS:
        return None
    raw_tail_start = max(0, len(text) - _TAIL_WINDOW)
    tail, tail_map = _normalize_loc(text[raw_tail_start:], raw_tail_start)
    max_p = min(LOOP_MAX_PERIOD, len(tail) // 2)
    n = len(tail)
    for p in range(1, max_p + 1):
        unit = tail[-p:]
        # Spotting lines repeat with drifting coordinates: a repeat only extends the run
        # if its LOC values stay within LOOP_LOC_MAX_DRIFT of the next one, so real
        # identical cells further up a column (a bigger jump) end the run there.
        has_loc = tail_map is not None and _LOC_NORM in unit
        prev = _locs(text, (tail_map[n - p], tail_map[n])) if has_loc else None
        k = 1
        while (k + 1) * p <= n and tail[-(k + 1) * p:-k * p] == unit:
            if has_loc:
                cur = _locs(text, (tail_map[n - (k + 1) * p], tail_map[n - k * p]))
                if not _loc_close(cur, prev):
                    break
                prev = cur
            k += 1
        hit = (
            (k >= LOOP_MIN_REPEATS and k * p >= LOOP_MIN_CHARS)
            # dot leaders, underscores, rules (no letter or digit) and table cells ("0 | ")
            # are content; those still count as a loop past LOOP_MIN_CHARS
            or (p <= 4 and k >= LOOP_SHORT_REPEATS and "|" not in unit
                and any(c.isalnum() for c in unit))
        )
        if not hit:
            continue
        # Walk back over the full repeated run (same drift rule), keeping one copy of `unit`.
        full, full_map = (
            (tail, tail_map) if raw_tail_start == 0 else _normalize_loc(text, 0)
        )
        start = len(full) - k * p
        while start - p >= 0 and full[start - p:start] == unit:
            if has_loc:
                cur = _locs(text, (full_map[start - p], full_map[start]))
                if not _loc_close(cur, prev):
                    break
                prev = cur
            start -= p
        keep_end = start + p
        return full_map[keep_end] if full_map is not None else keep_end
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


@dataclass
class _RecSpec:
    image: Image.Image
    task: str
    max_tokens: int
    retry: bool = True
    max_pixels: int | None = None


class Engine:
    def __init__(
        self,
        model_path: str,
        idle_unload: float = 900.0,
        job_timeout: float = 300.0,
        layout_path: str | None = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
        preload: bool = False,
    ):
        self.model_path = model_path
        self.layout_path = layout_path
        self._layout_model = None
        self.idle_unload = idle_unload
        self.job_timeout = job_timeout
        self.batch_size = max(1, int(batch_size))
        self._busy_since: float | None = None
        self._jobs: queue.Queue = queue.Queue()
        self._pending: tuple | None = None
        self._model = None
        self._processor = None
        self._default_max_pixels = None
        self._last_used = 0.0
        if preload:
            fut: Future = Future()
            self._jobs.put(("preload", fut, None))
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

    def submit(
        self,
        image: Image.Image,
        task: str,
        max_tokens: int,
        retry: bool = True,
        max_pixels: int | None = None,
    ) -> Future:
        """retry: on a repetition loop, read again once with a repetition penalty."""
        if task not in PROMPTS:
            raise ValueError(f"unknown task {task!r}; expected one of {sorted(PROMPTS)}")
        fut: Future = Future()
        self._jobs.put(("recognize", [(fut, _RecSpec(image, task, max_tokens, retry, max_pixels))], None))
        return fut

    def submit_batch(
        self,
        items: list[tuple[Image.Image, str, int, bool, int | None]],
    ) -> list[Future]:
        """Submit multiple `(image, task, max_tokens, retry, max_pixels)` items atomically."""
        if not items:
            return []
        entries = []
        futs = []
        for image, task, max_tokens, retry, max_pixels in items:
            if task not in PROMPTS:
                raise ValueError(f"unknown task {task!r}; expected one of {sorted(PROMPTS)}")
            fut: Future = Future()
            futs.append(fut)
            entries.append((fut, _RecSpec(image, task, max_tokens, retry, max_pixels)))
        self._jobs.put(("recognize", entries, None))
        return futs

    def submit_layout(self, image: Image.Image) -> Future:
        """Layout blocks [{label, box [x0,y0,x1,y1] px, score, order}] in reading order."""
        fut: Future = Future()
        self._jobs.put(("layout", [(fut, image)], None))
        return fut

    def submit_layout_batch(self, images: list[Image.Image]) -> Future:
        """Batched layout detection returning `[blocks_for_img, ...]`."""
        fut: Future = Future()
        self._jobs.put(("layout_batch", fut, list(images)))
        return fut

    def recognize(
        self,
        image: Image.Image,
        task: str = "ocr",
        max_tokens: int = 4096,
        max_pixels: int | None = None,
    ) -> Recognition:
        return self.submit(image, task, max_tokens, max_pixels=max_pixels).result()

    # ---- worker thread -----------------------------------------------------------

    def _next_job(self, timeout: float):
        if self._pending is not None:
            job = self._pending
            self._pending = None
            return job
        return self._jobs.get(timeout=timeout)

    def _coalesce(self, kind: str, items: list) -> list:
        """Drain contiguous queued jobs of the same kind so concurrent callers batch."""
        out = list(items)
        while len(out) < self.batch_size:
            try:
                nxt = self._jobs.get_nowait()
            except queue.Empty:
                break
            if nxt[0] == kind:
                out.extend(nxt[1])
            else:
                self._pending = nxt
                break
        return out

    def _run(self):
        while True:
            try:
                job = self._next_job(timeout=30)
            except queue.Empty:
                if (
                    self.idle_unload > 0
                    and (self.loaded or self._layout_model is not None)
                    and time.monotonic() - self._last_used > self.idle_unload
                ):
                    self._unload()
                continue
            kind, payload, extra = job
            try:
                if kind == "preload":
                    if payload.set_running_or_notify_cancel():
                        self._busy_since = time.monotonic()
                        self._preload()
                        payload.set_result(True)
                elif kind == "layout_batch":
                    if payload.set_running_or_notify_cancel():
                        self._busy_since = time.monotonic()
                        payload.set_result(self._layout_many(extra))
                elif kind in ("layout", "recognize"):
                    fn = self._layout_chunk if kind == "layout" else self._recognize_batch
                    batch = self._coalesce(kind, payload)
                    active = [(f, x) for f, x in batch if f.set_running_or_notify_cancel()]
                    for i in range(0, len(active), self.batch_size):
                        self._run_chunk(kind, fn, active[i:i + self.batch_size])
            except BaseException as e:
                log.exception("worker job %s failed", kind)
                if isinstance(payload, Future) and not payload.done():
                    payload.set_exception(e)
            finally:
                self._busy_since = None
                self._last_used = time.monotonic()

    def _run_chunk(self, kind: str, fn, chunk: list) -> None:
        """Run one batch. If it fails, run its items one by one, so a bad item (which may
        belong to another request) fails only its own future."""
        self._busy_since = time.monotonic()
        try:
            outs = fn([x for _, x in chunk])
            for (f, _), res in zip(chunk, outs):
                f.set_result(res)
            return
        except BaseException as e:
            if len(chunk) == 1:
                log.exception("%s failed", kind)
                chunk[0][0].set_exception(e)
                return
            log.warning("%s batch of %d failed (%s); retrying items one by one",
                        kind, len(chunk), e)
        for f, x in chunk:
            self._run_chunk(kind, fn, [(f, x)])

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

    def _preload(self):
        if not self.loaded and os.path.isdir(self.model_path):
            self._load()
        if self._layout_model is None and self.has_layout:
            self._load_layout()

    def _load(self):
        from mlx_vlm import load

        log.info("loading model from %s", self.model_path)
        t = time.time()
        self._model, self._processor = load(self.model_path)
        self._default_max_pixels = self._processor.image_processor.max_pixels
        log.info("model loaded from %s in %.1fs", self.model_path, time.time() - t)

    def _load_layout(self):
        from mlx_vlm.utils import load_model

        t = time.time()
        # float32 and the upstream preprocessing (see _layout_chunk): fp16 with bilinear
        # resizing moved block edges by up to ~700 px and dropped blocks on dense pages.
        self._layout_model = load_model(Path(self.layout_path))
        self._layout_model.eval()
        log.info("layout model loaded from %s in %.1fs", self.layout_path, time.time() - t)

    def _unload(self):
        import mlx.core as mx

        self._model = self._processor = self._layout_model = None
        gc.collect()
        mx.clear_cache()
        log.info("model unloaded after %.0fs idle", self.idle_unload)

    def _layout_many(self, images: list[Image.Image]) -> list[list[dict]]:
        if not images:
            return []
        out: list[list[dict]] = []
        for i in range(0, len(images), self.batch_size):
            self._busy_since = time.monotonic()
            out.extend(self._layout_chunk(images[i:i + self.batch_size]))
        return out

    def _layout_chunk(self, images: list[Image.Image]) -> list[list[dict]]:
        import mlx.core as mx
        from mlx_vlm.models.pp_doclayout_v3.decoder import decode_order

        if self._layout_model is None:
            self._load_layout()
        t = time.time()
        sizes = [im.size for im in images]
        # Same preprocessing as PP-DocLayoutV3 Model.detect (PIL default resampling, float32).
        arrs = [
            np.asarray(
                (im if im.mode == "RGB" else im.convert("RGB")).resize(
                    (LAYOUT_IMG_SIZE, LAYOUT_IMG_SIZE)
                )
            ).astype(np.float32) / 255.0
            for im in images
        ]
        x = mx.array(np.stack(arrs))
        raw = self._layout_model(pixel_values=x)
        mx.eval(raw["logits"], raw["pred_boxes"], raw["order_logits"])
        logits_np = np.array(raw["logits"].astype(mx.float32))
        boxes_np = np.array(raw["pred_boxes"].astype(mx.float32))
        order_f32 = raw["order_logits"].astype(mx.float32)
        id2label = self._layout_model.config.id2label or {}

        results: list[list[dict]] = []
        for bi, (w, h) in enumerate(sizes):
            scores = 1.0 / (1.0 + np.exp(-logits_np[bi]))
            labels = scores.argmax(axis=-1)
            best = scores.max(axis=-1)
            keep = np.nonzero(best > LAYOUT_CONF)[0]
            if len(keep) == 0:
                results.append([])
                continue
            keep_mx = mx.array(keep)
            sub = order_f32[bi][keep_mx][:, keep_mx]
            sequence = np.array(decode_order(sub)).tolist()
            rank = [0] * len(sequence)
            for r, pos in enumerate(sequence):
                rank[pos] = r + 1
            blocks = []
            for j, qi in enumerate(keep):
                cx, cy, bw, bh = (float(v) for v in boxes_np[bi, qi])
                x0 = max(0, int((cx - bw / 2) * w))
                y0 = max(0, int((cy - bh / 2) * h))
                x1 = min(w, int((cx + bw / 2) * w) + 1)
                y1 = min(h, int((cy + bh / 2) * h) + 1)
                if x1 > x0 and y1 > y0:
                    blocks.append({
                        "label": id2label.get(int(labels[qi]), str(int(labels[qi]))),
                        "box": [x0, y0, x1, y1],
                        "score": round(float(best[qi]), 3),
                        "order": rank[j],
                    })
            blocks.sort(key=lambda b: b["order"])
            results.append(blocks)
        dt = time.time() - t
        if len(images) == 1:
            log.info("layout %dx%d: %d blocks in %.2fs", *sizes[0], len(results[0]), dt)
        else:
            log.info("layout batch=%d: %d blocks in %.2fs", len(images), sum(len(b) for b in results), dt)
        return results

    def _prepare_batch_embeddings(self, specs: list[_RecSpec]):
        """Preprocess images, run vision encoder (grouped by patch grid), and build embeddings."""
        import mlx.core as mx
        from mlx_vlm.prompt_utils import apply_chat_template
        from mlx_vlm.utils import prepare_inputs

        ip = self._processor.image_processor
        inps = []
        eff_sizes = []
        try:
            for sp in specs:
                img = sp.image if sp.image.mode == "RGB" else sp.image.convert("RGB")
                if sp.task == "spotting":
                    w, h = img.size
                    if w < 1500 and h < 1500:
                        img = img.resize((w * 2, h * 2), Image.Resampling.LANCZOS)
                    ip.max_pixels = SPOTTING_MAX_PIXELS
                else:
                    ip.max_pixels = sp.max_pixels or self._default_max_pixels
                eff_sizes.append(img.size)
                prompt = apply_chat_template(
                    self._processor, self._model.config, PROMPTS[sp.task], num_images=1
                )
                inps.append(prepare_inputs(self._processor, images=[img], prompts=prompt))
        finally:
            ip.max_pixels = self._default_max_pixels

        # Group items with identical `(t, gh, gw)` so VisionModel uses `_forward_same_grid_batch`
        # without cross-image attention masks or padding.
        v_dtype = self._model.visual.embeddings.patch_embedding.weight.dtype
        by_grid: dict[tuple[int, int, int], list[int]] = {}
        for idx, inp in enumerate(inps):
            g = tuple(int(v) for v in inp["image_grid_thw"][0].tolist())
            by_grid.setdefault(g, []).append(idx)

        vis_per_item: list = [None] * len(specs)
        for g, idxs in by_grid.items():
            pvs = mx.concatenate(
                [
                    mx.array(inps[i]["pixel_values"], dtype=v_dtype)[None]
                    if inps[i]["pixel_values"].ndim == 4
                    else mx.array(inps[i]["pixel_values"], dtype=v_dtype)
                    for i in idxs
                ],
                axis=0,
            )
            grids = mx.concatenate([inps[i]["image_grid_thw"] for i in idxs], axis=0)
            feats = self._model.visual(pvs, grids, output_hidden_states=False)
            n_tok = (g[0] * g[1] * g[2]) // (
                self._model.config.vision_config.spatial_merge_size ** 2
            )
            for pos_in_group, orig_idx in enumerate(idxs):
                vis_per_item[orig_idx] = feats[pos_in_group * n_tok:(pos_in_group + 1) * n_tok]

        prepared = []
        to_eval = []
        img_tok = self._model.config.image_token_id
        for idx, inp in enumerate(inps):
            ids = inp["input_ids"]
            ie = self._model.language_model.model.embed_tokens(ids)
            merged = self._model.merge_input_ids_with_image_features(
                img_tok, vis_per_item[idx], ie, ids
            )
            pos, rd = self._model.language_model.get_rope_index(
                ids, inp["image_grid_thw"], None, inp.get("attention_mask")
            )
            to_eval.extend((merged, pos, rd))
            prepared.append({
                "ids": ids[0].tolist(),
                "pkw": {"inputs_embeds": merged, "position_ids": pos, "rope_deltas": rd},
                "prompt_tokens": int(ids.size),
                "size": eff_sizes[idx],
            })
        mx.eval(*to_eval)
        return prepared

    def _decode_batch(
        self,
        prepared: list[dict],
        max_tokens_list: list[int],
        repetition_penalty: float | None = None,
    ) -> list[tuple[str, int, bool, int | None]]:
        """Run `BatchGenerator` over prepared embeddings, evicting looping sequences early.

        Returns `[(text, generated_tokens, hit_length_limit, loop_offset), ...]`.
        """
        from mlx_vlm.generate import ar
        from mlx_vlm.generate.common import generation_stream, wired_limit
        from mlx_vlm.tokenizer_utils import make_streaming_detokenizer

        bsz = len(prepared)
        lps = None
        if repetition_penalty:
            lps = [
                ar.make_logits_processors(
                    repetition_penalty=repetition_penalty,
                    repetition_context_size=64,
                )
                for _ in range(bsz)
            ]

        with wired_limit(self._model, [generation_stream]):
            gen = ar.BatchGenerator(
                self._model.language_model,
                self._processor,
                prefill_batch_size=bsz,
                completion_batch_size=bsz,
                compute_logprobs=False,
                greedy_sampling=True,
            )
            try:
                uids = gen.insert(
                    [p["ids"] for p in prepared],
                    max_tokens_list,
                    prompt_kwargs=[dict(p["pkw"]) for p in prepared],
                    logits_processors=lps,
                )
                detoks = {u: make_streaming_detokenizer(self._processor) for u in uids}
                # Loop checks decode the recent token ids directly: the SPM detokenizer only
                # moves text into .text at a word start, so a run like "0000…" never showed.
                tokenizer = getattr(self._processor, "tokenizer", self._processor)
                toks = {u: [] for u in uids}
                counts = {u: 0 for u in uids}
                hit_len = {u: False for u in uids}
                evicted = set()

                while gen.has_work:
                    _, resps = gen.next()
                    for r in resps:
                        u = r.uid
                        if u in evicted:
                            continue
                        counts[u] += 1
                        if r.finish_reason == "stop":
                            continue
                        if r.finish_reason == "length":
                            hit_len[u] = True
                        d = detoks[u]
                        d.add_token(r.token)
                        toks[u].append(r.token)
                        if r.finish_reason is None and counts[u] % LOOP_CHECK_EVERY == 0:
                            tail = tokenizer.decode(toks[u][-_TAIL_WINDOW:])
                            if find_loop(tail[-_TAIL_WINDOW:]) is not None:
                                evicted.add(u)
                                gen.remove(u)
            finally:
                gen.close()

        results = []
        for u in uids:
            d = detoks[u]
            d.finalize()
            text = d.text
            loop_at = find_loop(text)
            if loop_at is None and u in evicted:   # stopped mid-stream: always report it
                loop_at = len(text)
            results.append((text, counts[u], hit_len[u], loop_at))
        return results

    def _recognize_batch(self, specs: list[_RecSpec]) -> list[Recognition]:
        if not self.loaded:
            self._load()
        t0 = time.time()
        prepared = self._prepare_batch_embeddings(specs)
        decoded = self._decode_batch(prepared, [sp.max_tokens for sp in specs], None)

        # Retry any looped items that allow retry — reusing their already-computed vision embeddings!
        retry_idxs = [
            i for i, (sp, (_, _, _, loop_at)) in enumerate(zip(specs, decoded))
            if loop_at is not None and sp.retry
        ]
        retried_flags = [False] * len(specs)
        if retry_idxs:
            for i in retry_idxs:
                log.info(
                    "%s: repetition loop after %d tokens; retrying with penalty",
                    specs[i].task, decoded[i][1],
                )
            self._busy_since = time.monotonic()
            retry_outs = self._decode_batch(
                [prepared[i] for i in retry_idxs],
                [specs[i].max_tokens for i in retry_idxs],
                RETRY_REPETITION_PENALTY,
            )
            for idx, (text2, gen2, hit_len2, loop2) in zip(retry_idxs, retry_outs):
                text1, gen1, hit_len1, loop1 = decoded[idx]
                retried_flags[idx] = True
                if loop2 is None or (loop1 is not None and loop2 > loop1):
                    decoded[idx] = (text2, gen1 + gen2, hit_len2, loop2)
                else:
                    decoded[idx] = (text1, gen1 + gen2, hit_len1, loop1)

        elapsed = time.time() - t0
        weights = [max(1, p["prompt_tokens"] + d[1] * 3) for p, d in zip(prepared, decoded)]
        total_w = sum(weights)
        recs: list[Recognition] = []
        for i, (sp, prep, (text, gen, hit_len, loop_at)) in enumerate(
            zip(specs, prepared, decoded)
        ):
            looped = loop_at is not None
            if looped:
                text = text[:loop_at]
            truncated = not looped and hit_len
            item_sec = elapsed if len(specs) == 1 else elapsed * weights[i] / total_w
            log.info(
                "%s %dx%d: %d tokens in %.1fs%s",
                sp.task, *prep["size"], gen, item_sec,
                " (looped)" if looped else " (retried ok)" if retried_flags[i] else
                " (truncated)" if truncated else "",
            )
            recs.append(
                Recognition(
                    raw=text.strip(),
                    prompt_tokens=prep["prompt_tokens"],
                    generated_tokens=gen,
                    truncated=truncated,
                    seconds=round(item_sec, 2),
                    looped=looped,
                    retried=retried_flags[i],
                )
            )
        return recs
