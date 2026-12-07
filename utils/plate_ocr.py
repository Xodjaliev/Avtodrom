"""
High-accuracy license-plate recognition for AvtoDrom.

Why this module exists
----------------------
The original pipeline read a plate ONCE, at the exact frame a car crossed the
line, using Tesseract on the whole car crop. That is the least reliable moment
(motion blur, single noisy read) and Tesseract is weak on plates. On CCTV / track
cameras a car is visible dozens of times per lap, so the robust approach is:

    read the plate on MANY frames  ->  vote  ->  consensus plate per car.

Engine priority (auto):
  1. EasyOCR   - deep-learning text detector + recognizer. Best for plates and
                 needs no system binary (only torch, already installed). It also
                 LOCATES the text itself, so we can feed the whole vehicle crop.
  2. Tesseract - used only if the `tesseract` binary is present. We localize the
                 plate region with a contour heuristic before OCR.
  3. Disabled  - returns ("UNKNOWN", 0.0). Lap counting still works; plates are
                 simply reported as unknown instead of crashing.

Nothing here raises on a bad/empty crop or a missing engine - recognition is
best-effort by design.
"""
from __future__ import annotations

import logging
import os
import re
import shutil
import threading
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Characters we ever keep in a plate.
_ALNUM_RE = re.compile(r"[^A-Z0-9]")

# Plausible plate length window (UZ/RU/CIS plates are ~6-9 chars once spaces
# are removed, e.g. "01A123BC", "X123XX777").
MIN_PLATE_LEN = 4
MAX_PLATE_LEN = 10


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------

def normalize_plate(text: str) -> str:
    """Uppercase and strip everything that cannot be part of a plate."""
    if not text:
        return ""
    return _ALNUM_RE.sub("", text.upper())


# Exact plate layouts get a scoring bonus: a string that MATCHES a real format
# is far more likely the true plate than an arbitrary alnum token of same length.
_PLATE_PATTERNS = (
    re.compile(r"^\d{2}[A-Z]\d{3}[A-Z]{2}$"),    # UZ private: 01 A 123 BC
    re.compile(r"^\d{5}[A-Z]{3}$"),              # UZ legal:   01 123 ABC
    re.compile(r"^[A-Z]\d{3}[A-Z]{2}\d{2,3}$"),  # RU:         A 123 BC 77(7)
)

# Words painted on the fleet's own livery (car branding). OCR happily reads
# "AVTODROM" off the door and it then wins the vote as a "plate". Anything in
# this list scores 0 and can never become a plate. Extend via PLATE_STOPLIST
# env (comma-separated).
PLATE_STOPLIST = frozenset(
    w.strip().upper()
    for w in os.getenv(
        "PLATE_STOPLIST", "AVTODROM,SMART,AVTODROMSMART,AVTOSHKOLA"
    ).split(",")
    if w.strip()
)


def matches_plate_pattern(text: str) -> bool:
    """True if the string matches a known UZ/RU plate layout exactly."""
    return any(p.match(text) for p in _PLATE_PATTERNS)


def plate_plausibility(text: str) -> float:
    """
    Heuristic score of how plate-like a string is (0..1.2).

    Rewards a sane length and a mix of letters and digits (real plates have
    both); penalises all-letters / all-digits and out-of-range lengths. An
    exact match of a known UZ/RU plate layout scores 1.2, so format-correct
    candidates dominate the per-track vote. Used to weight votes so garbage
    OCR tokens ("THE", "12") barely count.
    """
    n = len(text)
    if n < MIN_PLATE_LEN or n > MAX_PLATE_LEN:
        return 0.0

    if text in PLATE_STOPLIST:
        return 0.0  # fleet livery text, never a plate

    if matches_plate_pattern(text):
        return 1.2

    digits = sum(c.isdigit() for c in text)
    letters = sum(c.isalpha() for c in text)
    if digits == 0:
        # UZ / RU plates always carry digits. Letters-only tokens are livery
        # fragments ("AVTODRO", "SHKOLA") or signage - never a plate.
        return 0.0
    if letters == 0:
        # Some plates are digit-heavy; don't reject outright, just discount.
        base = 0.45
    else:
        base = 1.0

    # Best confidence around 6-8 chars.
    if 6 <= n <= 8:
        length_bonus = 1.0
    elif n == 5 or n == 9:
        length_bonus = 0.85
    else:
        length_bonus = 0.7

    return base * length_bonus


def pick_number_token(
    items: List[Tuple[str, float, float]],
    min_rel_height: float = 0.10,
    min_conf: float = 0.35,
) -> Tuple[Optional[str], float]:
    """
    Choose the car's BODY NUMBER from OCR tokens.

    items: (text, confidence, relative_height) per token, where relative_height
    is the token box height divided by the scanned image height. A body number
    is a 1-2 digit token painted LARGE on the car (school fleet: 1, 2, 3...).
    The relative-height gate is what separates it from license-plate digits,
    which are tiny at vehicle-crop scale. Returns (number, conf) or (None, 0).
    """
    best: Optional[Tuple[float, str, float]] = None
    for text, conf, rel_h in items:
        t = text.strip()
        if not t.isdigit() or not (1 <= len(t) <= 2):
            continue
        if rel_h < min_rel_height or conf < min_conf:
            continue
        score = conf * rel_h
        if best is None or score > best[0]:
            best = (score, t, conf)
    if best is None:
        return None, 0.0
    return best[1], float(best[2])


# How much the crop is enlarged before looking for digit blobs: a rear digit is
# only ~10-15 px tall on a car near the START line of a 2560x1440 camera.
_BLOB_SCALE = 4.0

# Block-based labelling (Grana/BBDT): the same components, labels and stats as
# the default call (checked on 600 real car crops), ~20 % faster - labelling
# the 4x enlarged crop is most of the digit search time.
_CCL_ALGO = getattr(cv2, "CCL_GRANA", None)


def _components(binary: np.ndarray):
    if _CCL_ALGO is not None:
        try:
            return cv2.connectedComponentsWithStatsWithAlgorithm(binary, 8, cv2.CV_32S, _CCL_ALGO)
        except (cv2.error, AttributeError):
            pass
    return cv2.connectedComponentsWithStats(binary, 8)


def find_digit_blobs(
    vehicle_crop: np.ndarray,
    min_rel_height: float = 0.10,
    max_rel_height: float = 0.20,
) -> List[np.ndarray]:
    """Grayscale windows around black digit-shaped marks on a light car body.

    The school cars carry a single black digit next to the left tail light
    ("1", "3"). EasyOCR's text detector does not see a lone narrow "1" as
    text, so we find the candidates ourselves and only ask the recognizer to
    read them. Rules, measured on ~2000 crops of two days (all real digits
    kept, no false ones): mark height 10-20 % of the car box, narrow
    (width/height 0.35-0.85), stroke fill 40-70 %, nearly black ink on a light
    surround (window trims, door pillars, hinges, logos and the red "!" sign
    are grey, colored, too small or too big), not at the very edge of the box.
    The bottom 15 % (license plate band) is ignored.
    """
    if vehicle_crop is None or getattr(vehicle_crop, "size", 0) == 0:
        return []
    h = vehicle_crop.shape[0]
    region = vehicle_crop[: max(1, int(h * 0.85))]
    g = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY) if region.ndim == 3 else region
    s = _BLOB_SCALE
    g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    _, dark = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    n, lab, stats, _ = _components(dark)
    gh, gw = g.shape[:2]
    out = []
    for i in range(1, n):
        x, y, bw, bh, area = (int(v) for v in stats[i])
        if x <= 1 or y <= 1 or x + bw >= gw - 1 or y + bh >= gh - 1:
            continue  # cut by the box edge: not a whole mark
        rel = bh / (h * s)
        if not (min_rel_height <= rel <= max_rel_height):
            continue
        if not (0.08 <= (x + bw / 2) / gw <= 0.92):
            continue
        if not (0.35 <= bw / bh <= 0.85):
            continue
        if not (0.40 <= area / float(bw * bh) <= 0.70):
            continue
        p = int(bh * 0.35)
        x0, y0 = max(0, x - p), max(0, y - p)
        x1, y1 = min(gw, x + bw + p), min(gh, y + bh + p)
        win = g[y0:y1, x0:x1]
        mark = lab[y0:y1, x0:x1] == i
        ink = float(win[mark].mean())
        surround = win[~mark]
        if surround.size == 0:
            continue
        ring = float(surround.mean())
        if ink > 80 or ring < 150 or ring - ink < 100:
            continue
        out.append(win)
    return out


def _levenshtein(a: str, b: str) -> int:
    """Classic edit distance (small strings, so the simple DP is fine)."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[-1]


# ---------------------------------------------------------------------------
# Recognizer
# ---------------------------------------------------------------------------

class PlateRecognizer:
    """
    Single-frame plate reader. Thread-safe lazy init of the heavy backend.

    Use one shared instance per process (engines load models once).
    """

    def __init__(
        self,
        engine: str = "auto",
        languages: Tuple[str, ...] = ("en",),
        use_gpu: bool = False,
        min_confidence: float = 0.0,
    ):
        self.requested_engine = (engine or "auto").lower()
        self.languages = list(languages)
        self.use_gpu = use_gpu
        self.min_confidence = min_confidence

        self.engine: Optional[str] = None      # resolved on first use
        self._easyocr_reader = None
        self._tesseract_ok = False
        self._init_lock = threading.Lock()
        self._initialized = False
        # Body numbers are read in a background thread while the clock is
        # read in the main one: one EasyOCR model, one caller at a time.
        self._ocr_lock = threading.Lock()

    # -- backend selection ---------------------------------------------------

    def _ensure_backend(self) -> None:
        if self._initialized:
            return
        with self._init_lock:
            if self._initialized:
                return

            want = self.requested_engine
            if want in ("auto", "easyocr"):
                if self._try_init_easyocr():
                    self.engine = "easyocr"
            if self.engine is None and want in ("auto", "tesseract"):
                if self._try_init_tesseract():
                    self.engine = "tesseract"
            if self.engine is None:
                self.engine = "none"
                if want != "none":
                    logger.warning(
                        "No OCR backend available (EasyOCR not installed, "
                        "tesseract binary missing) - plates will be UNKNOWN."
                    )
            else:
                logger.info("Plate OCR backend: %s", self.engine)
            self._initialized = True

    def _try_init_easyocr(self) -> bool:
        try:
            import easyocr  # noqa: WPS433 (optional dependency)
        except Exception:  # not installed
            return False
        try:
            self._easyocr_reader = easyocr.Reader(
                self.languages, gpu=self.use_gpu, verbose=False
            )
            return True
        except Exception as e:  # model download failed / no internet, etc.
            logger.warning("EasyOCR present but failed to initialise: %s", e)
            return False

    def _try_init_tesseract(self) -> bool:
        if shutil.which("tesseract") is None:
            return False
        try:
            import pytesseract  # noqa: F401
        except Exception:
            return False
        self._tesseract_ok = True
        return True

    @property
    def available(self) -> bool:
        self._ensure_backend()
        return self.engine not in (None, "none")

    def _readtext(self, img, **kwargs):
        with self._ocr_lock:
            return self._easyocr_reader.readtext(img, **kwargs)

    def _recognize(self, img, **kwargs):
        with self._ocr_lock:
            return self._easyocr_reader.recognize(img, **kwargs)

    def read_digit_mark(
        self,
        vehicle_crop: np.ndarray,
        targets: Optional[set] = None,
        min_rel_height: float = 0.10,
        max_rel_height: float = 0.20,
        min_conf: float = 0.7,
    ) -> Tuple[Optional[str], float]:
        """Read a lone body digit (e.g. on the trunk) - see find_digit_blobs.

        Only the found marks are recognised, so a car without one costs just
        the image search (a few ms). Returns the best digit in `targets` (any
        digit when targets is empty) with confidence >= min_conf.
        """
        if vehicle_crop is None or getattr(vehicle_crop, "size", 0) == 0:
            return None, 0.0
        self._ensure_backend()
        if self.engine != "easyocr":
            return None, 0.0
        best: Tuple[Optional[str], float] = (None, 0.0)
        try:
            for win in find_digit_blobs(vehicle_crop, min_rel_height, max_rel_height):
                res = self._recognize(
                    win, horizontal_list=[[0, win.shape[1], 0, win.shape[0]]],
                    free_list=[], allowlist="0123456789", detail=1,
                )
                for _box, txt, conf in res:
                    t = (txt or "").strip()
                    if len(t) != 1 or not t.isdigit():
                        continue
                    if targets and t not in targets:
                        continue
                    if float(conf) >= min_conf and float(conf) > best[1]:
                        best = (t, float(conf))
        except Exception as e:
            logger.debug("read_digit_mark error: %s", e)
            return None, 0.0
        return best

    # -- public API ----------------------------------------------------------

    def read(self, vehicle_crop: np.ndarray) -> Tuple[str, float]:
        """
        Read a plate from a vehicle crop (BGR).

        Returns (PLATE, confidence) with confidence in 0..1, or
        ("UNKNOWN", 0.0) if nothing plate-like is found / no backend.
        """
        if vehicle_crop is None or getattr(vehicle_crop, "size", 0) == 0:
            return "UNKNOWN", 0.0

        self._ensure_backend()
        try:
            if self.engine == "easyocr":
                text, conf = self._read_easyocr(vehicle_crop)
            elif self.engine == "tesseract":
                text, conf = self._read_tesseract(vehicle_crop)
            else:
                return "UNKNOWN", 0.0
        except Exception as e:
            logger.debug("OCR read error: %s", e)
            return "UNKNOWN", 0.0

        if not text or len(text) < MIN_PLATE_LEN or conf < self.min_confidence:
            return "UNKNOWN", conf
        return text, conf

    def read_car_number(
        self,
        vehicle_crop: np.ndarray,
        min_rel_height: float = 0.10,
        min_conf: float = 0.35,
    ) -> Tuple[Optional[str], float]:
        """
        Read the big digit painted on a school car's body (1, 2, 3...).

        Scans everything except the bottom band of the crop (that's where the
        license plate lives - its digits must not be mistaken for a body
        number) with a digits-only alphabet, then picks a large 1-2 digit
        token. EasyOCR only; returns (None, 0.0) otherwise or when not found.
        """
        if vehicle_crop is None or getattr(vehicle_crop, "size", 0) == 0:
            return None, 0.0
        self._ensure_backend()
        if self.engine != "easyocr":
            return None, 0.0
        try:
            h = vehicle_crop.shape[0]
            region = vehicle_crop[: max(1, int(h * 0.85)), :]
            img = self._upscale_for_ocr(region, target_min=160)
            results = self._readtext(
                img, detail=1, paragraph=False, allowlist="0123456789"
            )
            img_h = float(img.shape[0])
            items = []
            for box, txt, conf in results:
                ys = [p[1] for p in box]
                rel_h = (max(ys) - min(ys)) / img_h if img_h else 0.0
                items.append((txt, float(conf), rel_h))
            return pick_number_token(items, min_rel_height, min_conf)
        except Exception as e:
            logger.debug("read_car_number error: %s", e)
            return None, 0.0

    def read_raw_text(self, img: np.ndarray) -> str:
        """
        Return all text found in an image as one string (no plate filtering).

        Used to read the burned-in CCTV timestamp. Best-effort; returns "" on
        any failure or when no OCR backend is available.
        """
        if img is None or getattr(img, "size", 0) == 0:
            return ""
        self._ensure_backend()
        try:
            if self.engine == "easyocr":
                parts = self._readtext(img, detail=0, paragraph=False)
                return " ".join(parts)
            if self.engine == "tesseract":
                import pytesseract
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
                return pytesseract.image_to_string(gray)
        except Exception as e:
            logger.debug("read_raw_text error: %s", e)
        return ""

    # -- EasyOCR -------------------------------------------------------------

    def _read_easyocr(self, crop: np.ndarray) -> Tuple[str, float]:
        """
        Plate read strategy: try the BOTTOM band of the vehicle crop first -
        that's where the plate physically is on a CCTV view - and fall back to
        the full crop only when the bottom read is weak. Halves the OCR noise
        from windshields/stickers and reads the plate at ~2x the pixel density.
        """
        h = crop.shape[0]
        if h >= 70:
            bottom = crop[int(h * 0.45):, :]
            text, conf = self._easyocr_scan(bottom)
            if text != "UNKNOWN" and conf >= 0.5:
                return text, conf
            full_text, full_conf = self._easyocr_scan(crop)
            # Keep whichever scored better.
            if full_conf > conf:
                return full_text, full_conf
            return text, conf
        return self._easyocr_scan(crop)

    def _easyocr_scan(self, crop: np.ndarray) -> Tuple[str, float]:
        # EasyOCR detects and recognises text regions itself, so we can hand it
        # the whole (upscaled) region and let it find the plate.
        img = self._upscale_for_ocr(crop, target_min=160)
        results = self._readtext(
            img,
            detail=1,
            paragraph=False,
            allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
        )
        if not results:
            return "UNKNOWN", 0.0

        # Sort detected boxes left-to-right, top-to-bottom so multi-segment
        # plates read in order.
        def _key(item):
            box = item[0]
            xs = [p[0] for p in box]
            ys = [p[1] for p in box]
            return (round(min(ys) / 20), min(xs))

        results = sorted(results, key=_key)

        best_text, best_conf, best_score = "", 0.0, 0.0

        # 1) Each token on its own. Compare SCORES (conf * plausibility): the
        # old code compared a new token's score with the best token's raw
        # confidence, so a worse later token could replace a better one.
        for _box, raw, conf in results:
            cand = normalize_plate(raw)
            score = conf * plate_plausibility(cand)
            if score > best_score and len(cand) >= MIN_PLATE_LEN:
                best_text, best_conf, best_score = cand, conf, score

        # 2) Adjacent tokens joined (plates are often split into 2-3 boxes).
        for i in range(len(results) - 1):
            joined_raw = "".join(results[j][1] for j in range(i, min(i + 3, len(results))))
            cand = normalize_plate(joined_raw)
            if not (MIN_PLATE_LEN <= len(cand) <= MAX_PLATE_LEN):
                continue
            confs = [results[j][2] for j in range(i, min(i + 3, len(results)))]
            conf = float(np.mean(confs))
            score = conf * plate_plausibility(cand)
            if score > best_score:
                best_text, best_conf, best_score = cand, conf, score

        if not best_text:
            return "UNKNOWN", 0.0
        return best_text, float(best_conf)

    # -- Tesseract -----------------------------------------------------------

    def _read_tesseract(self, crop: np.ndarray) -> Tuple[str, float]:
        import pytesseract

        regions = self._candidate_plate_regions(crop)
        regions.append(crop)  # always try the full crop as a fallback

        best_text, best_conf = "", 0.0
        for region in regions:
            processed = self._preprocess_for_tesseract(region)
            for config in ("--psm 7 --oem 3", "--psm 8 --oem 3", "--psm 6 --oem 3"):
                data = pytesseract.image_to_data(
                    processed, config=config, output_type=pytesseract.Output.DICT
                )
                texts, confs = [], []
                for i, txt in enumerate(data["text"]):
                    if txt.strip() and float(data["conf"][i]) > 0:
                        texts.append(txt.strip())
                        confs.append(float(data["conf"][i]))
                if not texts:
                    continue
                cand = normalize_plate("".join(texts))
                if len(cand) < MIN_PLATE_LEN:
                    continue
                conf = (sum(confs) / len(confs)) / 100.0
                score = conf * plate_plausibility(cand)
                best_score = best_conf * plate_plausibility(best_text) if best_text else 0.0
                if score > best_score:
                    best_text, best_conf = cand, conf

        if not best_text:
            return "UNKNOWN", 0.0
        return best_text, float(best_conf)

    @staticmethod
    def _candidate_plate_regions(crop: np.ndarray) -> List[np.ndarray]:
        """
        Find plate-like rectangles inside the vehicle crop via edges + contour
        aspect ratio. Cheap, imperfect, but far better than OCR-ing the whole car.
        """
        out: List[np.ndarray] = []
        try:
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            gray = cv2.bilateralFilter(gray, 11, 17, 17)
            edged = cv2.Canny(gray, 30, 200)
            contours, _ = cv2.findContours(
                edged, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
            )
            contours = sorted(contours, key=cv2.contourArea, reverse=True)[:12]
            h, w = gray.shape
            for c in contours:
                x, y, cw, ch = cv2.boundingRect(c)
                if ch == 0:
                    continue
                ar = cw / float(ch)
                area_frac = (cw * ch) / float(w * h)
                # Plates are wide rectangles occupying a small part of the car.
                if 2.0 <= ar <= 6.0 and 0.01 <= area_frac <= 0.4:
                    pad = 3
                    y0, y1 = max(0, y - pad), min(h, y + ch + pad)
                    x0, x1 = max(0, x - pad), min(w, x + cw + pad)
                    out.append(crop[y0:y1, x0:x1])
                if len(out) >= 3:
                    break
        except Exception:
            pass
        return out

    @staticmethod
    def _preprocess_for_tesseract(img: np.ndarray) -> np.ndarray:
        if img is None or img.size == 0:
            return img
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img.copy()
        h, w = gray.shape
        if min(h, w) < 100:
            scale = 100 / max(1, min(h, w))
            gray = cv2.resize(gray, (int(w * scale), int(h * scale)))
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
        gray = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)
        return cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
        )

    @staticmethod
    def _upscale_for_ocr(img: np.ndarray, target_min: int = 160) -> np.ndarray:
        if img is None or img.size == 0:
            return img
        h, w = img.shape[:2]
        m = min(h, w)
        if m >= target_min:
            return img
        scale = target_min / float(m)
        return cv2.resize(
            img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC
        )


# ---------------------------------------------------------------------------
# Per-track voting
# ---------------------------------------------------------------------------

class PlateVoter:
    """
    Accumulates plate observations per track and produces a consensus.

    This is where most of the accuracy comes from: dozens of weak single-frame
    reads collapse into one stable plate. Votes are weighted by
    confidence * plausibility, and near-duplicate candidates (<=1 edit apart)
    are merged so a single mis-read character does not split the vote.
    """

    def __init__(self, merge_distance: int = 1):
        self.merge_distance = merge_distance
        # track_id -> {candidate: {"weight": float, "count": int, "max_conf": float}}
        self._votes: Dict[int, Dict[str, Dict[str, float]]] = {}

    def add(self, track_id: int, text: str, confidence: float, quality: float = 1.0) -> None:
        """
        Register one OCR reading.

        `quality` scales the vote by how good the *view* was (e.g. bbox height:
        a plate read off a close-up car is worth more than a distant blur).
        """
        cand = normalize_plate(text)
        if len(cand) < MIN_PLATE_LEN or cand == "UNKNOWN":
            return
        weight = max(0.0, confidence) * plate_plausibility(cand) * max(0.1, quality)
        if weight <= 0.0:
            return
        bucket = self._votes.setdefault(track_id, {})
        entry = bucket.setdefault(cand, {"weight": 0.0, "count": 0.0, "max_conf": 0.0})
        entry["weight"] += weight
        entry["count"] += 1
        entry["max_conf"] = max(entry["max_conf"], confidence)

    def transfer(self, old_id: int, new_id: int) -> None:
        """Merge one track's votes into another (track re-identified after loss)."""
        src = self._votes.pop(old_id, None)
        if not src:
            return
        dst = self._votes.setdefault(new_id, {})
        for cand, info in src.items():
            entry = dst.setdefault(cand, {"weight": 0.0, "count": 0.0, "max_conf": 0.0})
            entry["weight"] += info["weight"]
            entry["count"] += info["count"]
            entry["max_conf"] = max(entry["max_conf"], info["max_conf"])

    def consensus(self, track_id: int) -> Tuple[str, float, int]:
        """
        Return (plate, confidence, n_votes) for a track.

        plate == "UNKNOWN" if the track was never read confidently.
        """
        bucket = self._votes.get(track_id)
        if not bucket:
            return "UNKNOWN", 0.0, 0

        merged = self._merge_near_duplicates(bucket)
        best = max(merged.items(), key=lambda kv: kv[1]["weight"])
        plate, info = best
        return plate, float(info["max_conf"]), int(info["count"])

    def has_votes(self, track_id: int) -> bool:
        return bool(self._votes.get(track_id))

    def _merge_near_duplicates(
        self, bucket: Dict[str, Dict[str, float]]
    ) -> Dict[str, Dict[str, float]]:
        if self.merge_distance <= 0 or len(bucket) == 1:
            return bucket
        # Process strongest first; weaker near-duplicates fold into it.
        ordered = sorted(bucket.items(), key=lambda kv: kv[1]["weight"], reverse=True)
        merged: Dict[str, Dict[str, float]] = {}
        for cand, info in ordered:
            target = None
            for kept in merged:
                if len(kept) == len(cand) and _levenshtein(kept, cand) <= self.merge_distance:
                    target = kept
                    break
            if target is None:
                merged[cand] = dict(info)
            else:
                merged[target]["weight"] += info["weight"]
                merged[target]["count"] += info["count"]
                merged[target]["max_conf"] = max(
                    merged[target]["max_conf"], info["max_conf"]
                )
        return merged


class CarNumberVoter:
    """
    Per-track voting for the school-fleet BODY NUMBER (big painted digit).

    Same idea as PlateVoter but for 1-2 digit identifiers: many weak reads of
    the digit collapse into one confident answer. Kept separate from plates so
    the decision "is this a school car?" is a simple votes/confidence check.
    """

    def __init__(self):
        # track_id -> {number: {"weight": float, "count": int, "max_conf": float}}
        self._votes: Dict[int, Dict[str, Dict[str, float]]] = {}

    def add(self, track_id: int, number: str, confidence: float, quality: float = 1.0) -> None:
        num = (number or "").strip()
        if not num.isdigit() or not (1 <= len(num) <= 2):
            return
        weight = max(0.0, confidence) * max(0.1, quality)
        if weight <= 0.0:
            return
        bucket = self._votes.setdefault(track_id, {})
        entry = bucket.setdefault(num, {"weight": 0.0, "count": 0.0, "max_conf": 0.0})
        entry["weight"] += weight
        entry["count"] += 1
        entry["max_conf"] = max(entry["max_conf"], confidence)

    def consensus(self, track_id: int) -> Tuple[Optional[str], float, int]:
        bucket = self._votes.get(track_id)
        if not bucket:
            return None, 0.0, 0
        num, info = max(bucket.items(), key=lambda kv: kv[1]["weight"])
        return num, float(info["max_conf"]), int(info["count"])

    def votes_total(self, track_id: int) -> int:
        bucket = self._votes.get(track_id) or {}
        return int(sum(e["count"] for e in bucket.values()))

    def transfer(self, old_id: int, new_id: int) -> None:
        """Merge one track's number votes into another (post-occlusion handoff)."""
        src = self._votes.pop(old_id, None)
        if not src:
            return
        dst = self._votes.setdefault(new_id, {})
        for num, info in src.items():
            entry = dst.setdefault(num, {"weight": 0.0, "count": 0.0, "max_conf": 0.0})
            entry["weight"] += info["weight"]
            entry["count"] += info["count"]
            entry["max_conf"] = max(entry["max_conf"], info["max_conf"])


# Shared process-wide recognizer, configured lazily from config on first use.
_default_recognizer: Optional[PlateRecognizer] = None
_default_lock = threading.Lock()


def get_recognizer() -> PlateRecognizer:
    """Return the shared PlateRecognizer, built from config on first call."""
    global _default_recognizer
    if _default_recognizer is None:
        with _default_lock:
            if _default_recognizer is None:
                try:
                    from config import (
                        OCR_ENGINE,
                        OCR_LANGUAGES,
                        OCR_USE_GPU,
                        DEVICE,
                    )
                except Exception:
                    OCR_ENGINE, OCR_LANGUAGES, OCR_USE_GPU, DEVICE = (
                        "auto", ("en",), False, "auto",
                    )
                # Use the GPU for EasyOCR when explicitly asked OR when the
                # resolved compute device is CUDA (EasyOCR only accelerates CUDA).
                use_gpu = OCR_USE_GPU
                if not use_gpu:
                    try:
                        from utils.device import is_cuda
                        use_gpu = is_cuda(DEVICE)
                    except Exception:
                        use_gpu = False
                _default_recognizer = PlateRecognizer(
                    engine=OCR_ENGINE,
                    languages=tuple(OCR_LANGUAGES),
                    use_gpu=use_gpu,
                    min_confidence=0.0,  # voting handles thresholding
                )
    return _default_recognizer
