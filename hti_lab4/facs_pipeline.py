"""Approach 1: Action-Unit detection -> FACS rule mapping.

Primary AU detector is **py-feat** (`pip install py-feat`), a pure-Python
re-implementation of the OpenFace-style AU pipeline. The assignment allows
"any other such library of your choice"; py-feat is chosen over OpenFace itself
because OpenFace requires a ~30-minute C++/OpenCV build from source that is not
practical inside a hosted notebook, while exposing the same AU vocabulary.
An OpenFace CSV reader is provided for the case where OpenFace output is
available (`backend="openface"`), and both feed the identical rule engine.

Nothing in this module is emotion-aware: it only turns pixels into AU
activations. All emotion logic lives in `facs_rules`.
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field
from typing import Dict, List, Sequence

import numpy as np

from .facs_rules import FACSRuleConfig, classify_batch, required_aus

# py-feat emits one probability per AU in this vocabulary.
PYFEAT_AUS = [1, 2, 4, 5, 6, 7, 9, 10, 11, 12, 14, 15, 17, 20, 23, 24, 25, 26, 28, 43]

# Face detectors need more than 48x48 pixels to land a reliable bounding box,
# so CK+ frames are upsampled before detection. This does not add information;
# it keeps the detector from failing outright.
DETECT_UPSCALE = 4  # 48 -> 192 px


@dataclass
class AUExtractionResult:
    """AU activations for a whole dataset plus detector diagnostics."""

    au_table: List[Dict[int, float]]
    detected: np.ndarray            # bool [n]: did the detector find a face?
    backend: str
    detector_info: Dict[str, str] = field(default_factory=dict)

    @property
    def detection_rate(self) -> float:
        return float(self.detected.mean()) if len(self.detected) else 0.0

    def au_activation_rates(self, cfg: FACSRuleConfig | None = None) -> Dict[int, float]:
        """Fraction of images in which each required AU fired.

        A diagnostic for the report: an AU that never fires cannot contribute
        to any prototype, which explains a lot of FACS recall failures.
        """
        cfg = cfg or FACSRuleConfig()
        rates: Dict[int, float] = {}
        n = max(len(self.au_table), 1)
        for au in required_aus():
            thr = cfg.threshold_for(au)
            rates[au] = sum(1 for row in self.au_table if row.get(au, 0.0) >= thr) / n
        return rates


# --------------------------------------------------------------------------
# Image preparation
# --------------------------------------------------------------------------
def _write_images_as_png(images: np.ndarray, out_dir: str, upscale: int = DETECT_UPSCALE) -> List[str]:
    """Persist grayscale frames as RGB PNGs; py-feat reads from disk."""
    from PIL import Image

    os.makedirs(out_dir, exist_ok=True)
    paths: List[str] = []
    for i, img in enumerate(images):
        pil = Image.fromarray(np.asarray(img, dtype=np.uint8), mode="L")
        if upscale and upscale != 1:
            pil = pil.resize(
                (pil.width * upscale, pil.height * upscale), Image.BICUBIC
            )
        path = os.path.join(out_dir, f"img_{i:05d}.png")
        pil.convert("RGB").save(path)
        paths.append(path)
    return paths


# --------------------------------------------------------------------------
# py-feat backend
# --------------------------------------------------------------------------
def _build_pyfeat_detector():
    """Instantiate a py-feat Detector across the 0.5 -> 0.8 API changes."""
    from feat import Detector  # noqa: F401  (import error surfaces to caller)

    attempts = [
        dict(
            face_model="retinaface",
            landmark_model="mobilefacenet",
            au_model="xgb",
            emotion_model="resmasknet",
            facepose_model="img2pose",
        ),
        dict(face_model="retinaface", landmark_model="mobilefacenet", au_model="xgb"),
        dict(),
    ]
    last_error: Exception | None = None
    for kwargs in attempts:
        try:
            return Detector(**kwargs), kwargs
        except Exception as exc:  # pragma: no cover - depends on installed version
            last_error = exc
    raise RuntimeError(f"Could not construct a py-feat Detector: {last_error}")


def _run_pyfeat(detector, paths: Sequence[str], batch_size: int):
    """Call whichever detection entry point this py-feat version exposes."""
    errors = []
    for name in ("detect", "detect_image"):
        fn = getattr(detector, name, None)
        if fn is None:
            continue
        for kwargs in (
            dict(batch_size=batch_size, data_type="image"),
            dict(batch_size=batch_size),
            dict(),
        ):
            try:
                return fn(list(paths), **kwargs)
            except TypeError as exc:
                errors.append(f"{name}{kwargs}: {exc}")
            except Exception as exc:  # pragma: no cover
                errors.append(f"{name}{kwargs}: {exc}")
                break
    raise RuntimeError("py-feat detection failed:\n" + "\n".join(errors))


def _fex_to_au_table(fex, n_images: int) -> tuple[List[Dict[int, float]], np.ndarray]:
    """Convert a py-feat Fex frame into per-image AU dicts.

    py-feat returns one row per detected face. Images with no face produce no
    row; images with several produce many, in which case the most confident
    face is kept.
    """
    import pandas as pd

    df = pd.DataFrame(fex).reset_index(drop=True) if not isinstance(fex, pd.DataFrame) else fex.reset_index(drop=True)

    au_cols = {}
    for au in PYFEAT_AUS:
        for candidate in (f"AU{au:02d}", f"AU{au}", f"AU{au:02d}_r", f" AU{au:02d}_r"):
            if candidate in df.columns:
                au_cols[au] = candidate
                break

    # Recover which input image each row came from.
    key = next(
        (c for c in ("input", "frame", "file_name", "filename") if c in df.columns),
        None,
    )
    order_col = None
    if key is not None:
        order_col = df[key].astype(str).map(_index_from_name)

    conf_col = next((c for c in ("FaceScore", "face_score") if c in df.columns), None)

    table: List[Dict[int, float]] = [dict() for _ in range(n_images)]
    detected = np.zeros(n_images, dtype=bool)
    best_conf = np.full(n_images, -np.inf)

    for pos in range(len(df)):
        idx = int(order_col.iloc[pos]) if order_col is not None else pos
        if idx < 0 or idx >= n_images:
            continue
        conf = float(df[conf_col].iloc[pos]) if conf_col else 0.0
        if detected[idx] and conf <= best_conf[idx]:
            continue
        row = {}
        for au, col in au_cols.items():
            val = df[col].iloc[pos]
            row[au] = 0.0 if val is None or (isinstance(val, float) and np.isnan(val)) else float(val)
        if not row or all(v == 0.0 for v in row.values()):
            continue
        table[idx] = row
        detected[idx] = True
        best_conf[idx] = conf

    return table, detected


def _index_from_name(name: str) -> int:
    """Recover the running index encoded in `img_00042.png`."""
    base = os.path.basename(str(name))
    digits = "".join(ch for ch in base if ch.isdigit())
    return int(digits) if digits else -1


def extract_aus_pyfeat(
    images: np.ndarray, batch_size: int = 32, work_dir: str | None = None
) -> AUExtractionResult:
    """Run py-feat over an array of grayscale frames."""
    work_dir = work_dir or tempfile.mkdtemp(prefix="facs_frames_")
    paths = _write_images_as_png(images, work_dir)

    detector, kwargs = _build_pyfeat_detector()
    fex = _run_pyfeat(detector, paths, batch_size)
    table, detected = _fex_to_au_table(fex, len(paths))

    try:
        import feat

        version = getattr(feat, "__version__", "unknown")
    except Exception:  # pragma: no cover
        version = "unknown"

    return AUExtractionResult(
        au_table=table,
        detected=detected,
        backend="py-feat",
        detector_info={
            "library": f"py-feat {version}",
            "models": ", ".join(f"{k}={v}" for k, v in kwargs.items()) or "library defaults",
            "upscale": f"{DETECT_UPSCALE}x (48px -> {48 * DETECT_UPSCALE}px)",
        },
    )


# --------------------------------------------------------------------------
# OpenFace backend
# --------------------------------------------------------------------------
def extract_aus_openface(csv_path: str, n_images: int) -> AUExtractionResult:
    """Read AU intensities from an OpenFace `FeatureExtraction` CSV.

    OpenFace reports AU intensity `AUxx_r` on the FACS 0-5 scale and presence
    `AUxx_c` as 0/1. We use the intensity channel rescaled to [0, 1] so the
    same thresholds apply to both backends.
    """
    import pandas as pd

    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]

    table: List[Dict[int, float]] = [dict() for _ in range(n_images)]
    detected = np.zeros(n_images, dtype=bool)

    success_col = "success" if "success" in df.columns else None
    for pos in range(len(df)):
        idx = pos
        if "frame" in df.columns:
            idx = int(df["frame"].iloc[pos]) - 1
        if idx < 0 or idx >= n_images:
            continue
        if success_col and int(df[success_col].iloc[pos]) == 0:
            continue
        row = {}
        for au in required_aus():
            col = f"AU{au:02d}_r"
            if col in df.columns:
                row[au] = float(np.clip(df[col].iloc[pos] / 5.0, 0.0, 1.0))
            elif f"AU{au:02d}_c" in df.columns:
                row[au] = float(df[f"AU{au:02d}_c"].iloc[pos])
        if row:
            table[idx] = row
            detected[idx] = True

    return AUExtractionResult(
        au_table=table,
        detected=detected,
        backend="OpenFace",
        detector_info={
            "library": "OpenFace 2.2 FeatureExtraction",
            "models": "CE-CLM landmarks + SVR/SVM AU models",
            "scaling": "AUxx_r intensities rescaled from 0-5 to 0-1",
        },
    )


# --------------------------------------------------------------------------
# End-to-end
# --------------------------------------------------------------------------
def run_facs_approach(
    images: np.ndarray,
    backend: str = "pyfeat",
    rule_cfg: FACSRuleConfig | None = None,
    openface_csv: str | None = None,
    batch_size: int = 32,
    work_dir: str | None = None,
) -> tuple[List[str], np.ndarray, AUExtractionResult]:
    """Pixels -> AU activations -> predicted emotions.

    Returns:
        (predicted emotion names, prototype score matrix, AU extraction result).
    """
    rule_cfg = rule_cfg or FACSRuleConfig()

    if backend == "pyfeat":
        extraction = extract_aus_pyfeat(images, batch_size=batch_size, work_dir=work_dir)
    elif backend == "openface":
        if not openface_csv:
            raise ValueError("backend='openface' requires openface_csv=<path>")
        extraction = extract_aus_openface(openface_csv, len(images))
    else:
        raise ValueError(f"Unknown FACS backend: {backend}")

    preds, scores = classify_batch(extraction.au_table, rule_cfg)
    return preds, scores, extraction
