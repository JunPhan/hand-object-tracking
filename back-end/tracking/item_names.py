"""
item_names.py — what an item put down is called: CLIP (Radford et al. 2021,
openai/clip-vit-large-patch14) compares the picture of the item lying where it
was put with the names of the things the lab has (back-end/lab_items.txt).

Why at the put-down: while held, the item is half hidden by the fingers, blurred
by the motion, and its box holds the hand too; lying still, it is seen whole.
YOLOE's prompt-free names (4585 words, "wig", "fish", "ashtray" for scissors)
are no longer used as names. Tried on a live frame of Camera 3 (2026-11-26):
the base model (B/32) named a biscuit packet "can of soda" and a desk lamp
"screwdriver"; the large one (L/14) named the flask, the toy and the mouse
right and gave no name rather than a wrong one for most of the rest.

The answer is kept only when the picture looks clearly like one of the lab's
things (min_p, and not one of the [background] lines such as a hand or the
desk); else the item has no name, only its colour.

Runs on the CPU by default (the GPU is full with Hands23): ~1-2 s a
picture, once per journey, on a worker thread of its own. The weights (~1.7 GB)
download on first use, like the other models'.
"""

import os
import threading
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from tracking import knobs

MODEL = "openai/clip-vit-large-patch14"
VOCAB = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lab_items.txt")
TEMPLATES = ("a photo of a {}.", "a photo of a {} on a desk.", "a close-up photo of a {}.")
MIN_P = 0.50                    # the best name's share (softmax over every name), else no name
MARGIN = 1.5                    # ... and this many times the next name of another thing


def read_vocab(path=VOCAB):
    """lab_items.txt -> ([(english, vietnamese)], [(english, vietnamese)] background)."""
    items, background = [], []
    part = items
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.lower() == "[background]":
                part = background
                continue
            en, _, vi = (x.strip() for x in line.partition("|"))
            if en:
                part.append((en, vi or en))
    return items, background


class Namer:
    def __init__(self, device="cpu", model=MODEL, vocab=VOCAB):
        self.device, self.model_name, self.vocab_path = device, model, vocab
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="item-names")
        self.ready = None               # (model, processor, text embeddings, names) once loaded
        self.failed = None
        self.lock = threading.Lock()

    def _load(self):
        with self.lock:
            if self.ready is not None or self.failed is not None:
                return self.ready
            try:
                import torch
                from transformers import CLIPModel, CLIPProcessor
                items, background = read_vocab(self.vocab_path)
                names = items + background
                proc = CLIPProcessor.from_pretrained(self.model_name)
                model = CLIPModel.from_pretrained(self.model_name).to(self.device).eval()
                with torch.no_grad():
                    emb = []
                    for en, _ in names:
                        t = proc(text=[tp.format(en) for tp in TEMPLATES], return_tensors="pt", padding=True)
                        e = model.get_text_features(**{k: v.to(self.device) for k, v in t.items()})
                        e = e / e.norm(dim=-1, keepdim=True)
                        e = e.mean(dim=0)
                        emb.append(e / e.norm())
                    text = torch.stack(emb)
                self.ready = (model, proc, text, names, len(items))
                print(f"[names] CLIP ready ({len(items)} lab things, {len(background)} background) on {self.device}")
            except Exception as e:  # noqa: BLE001  no names then, the rest goes on
                self.failed = str(e)
                print(f"[names] item names off: {e}")
            return self.ready

    def name(self, crop_bgr):
        """A picture of the item (BGR) -> (vietnamese, english, share) or None."""
        ready = self._load()
        if ready is None or crop_bgr is None or crop_bgr.size == 0:
            return None
        import torch
        model, proc, text, names, n_items = ready
        # two views: the crop as it is (CLIP's processor then cuts its middle square:
        # a long thin item loses its ends) and the crop padded grey to a square (the
        # whole item, smaller). Tried on a live frame of Camera 3 (2026-11-27, 9 things):
        # the crop alone named 5 right, padded alone 5, either one sure and the other
        # not sure of something else 7 (pen, flask, toys, bottle, wallet, steel mug), none wrong
        views = [cv2.cvtColor(v, cv2.COLOR_BGR2RGB) for v in (crop_bgr, _square(crop_bgr))]
        with torch.no_grad():
            px = proc(images=views, return_tensors="pt")["pixel_values"].to(self.device)
            img = model.get_image_features(pixel_values=px)
            img = img / img.norm(dim=-1, keepdim=True)
            p_all = torch.softmax(model.logit_scale.exp() * img @ text.T, dim=-1).cpu().numpy()
        sure = []
        for p in p_all:
            order = np.argsort(-p)
            best, other = int(order[0]), int(order[1])
            if best >= n_items:
                continue                    # it looks most like a hand, the desk, the wall...
            if p[best] >= MIN_P and p[best] >= MARGIN * p[other]:
                sure.append((float(p[best]), best))
        if not sure or len({b for _, b in sure}) > 1:
            return None                     # neither view sure, or the two sure of different things
        share, best = max(sure)
        en, vi = names[best]
        return vi, en, share

    def submit(self, crop_bgr):
        """name() on the worker thread -> Future (inline with --sync-models)."""
        if knobs.SYNC:
            return knobs.done(self.name, crop_bgr)
        return self.pool.submit(self.name, crop_bgr)


def _square(img, grey=127):
    """img padded with grey to a square, centred."""
    h, w = img.shape[:2]
    s = max(h, w)
    t, l = (s - h) // 2, (s - w) // 2
    return cv2.copyMakeBorder(img, t, s - h - t, l, s - w - l, cv2.BORDER_CONSTANT, value=(grey, grey, grey))


def crop_item(img, box, grow=0.3, min_side=32):
    """The item's box (in img's pixels) grown by `grow` each side -> its picture, or None."""
    if img is None or box is None:
        return None
    h, w = img.shape[:2]
    bw, bh = box[2] - box[0], box[3] - box[1]
    gx, gy = max(grow * bw, (min_side - bw) / 2, 0), max(grow * bh, (min_side - bh) / 2, 0)
    x0, y0 = max(0, int(box[0] - gx)), max(0, int(box[1] - gy))
    x1, y1 = min(w, int(box[2] + gx) + 1), min(h, int(box[3] + gy) + 1)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    return img[y0:y1, x0:x1].copy()


_shared = None
_shared_lock = threading.Lock()


def shared(device="cpu"):
    global _shared
    with _shared_lock:
        if _shared is None:
            _shared = Namer(device)
        return _shared
