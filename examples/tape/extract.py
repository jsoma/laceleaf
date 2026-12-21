"""Face and voice extraction for the tape example. Plain functions over a media path; no laceleaf imports.

Faces: OpenCV YuNet detection + SFace 128-d embeddings on frames sampled every `every` seconds.
Voices: sherpa-onnx pyannote segmentation + WeSpeaker voiceprints, neighbouring same-speaker segments merged.
"""

from __future__ import annotations

import functools
import subprocess
from pathlib import Path
from typing import Any

import cv2 as cv
import numpy as np

SR = 16_000


@functools.cache
def _face_models(models: str, score_threshold: float) -> tuple[Any, Any]:
    root = Path(models)
    cv.setNumThreads(2)
    det = cv.FaceDetectorYN.create(str(root / "face_detection_yunet_2023mar.onnx"), "", (640, 360), score_threshold)
    sf = cv.FaceRecognizerSF.create(str(root / "sface.onnx"), "")
    return det, sf


def _unit(v: np.ndarray) -> list[float] | None:
    v = v.astype(np.float64).ravel()
    n = float(np.linalg.norm(v))
    return (v / n).astype(np.float32).tolist() if n > 0 and np.isfinite(v).all() else None


def faces(path: Path, *, models: str, every: float = 2.0, score_threshold: float = 0.72, min_box_px: int = 40) -> list[dict]:
    """One row per detected face; faces smaller than `min_box_px` keep their row with `vec=None`."""
    det, sf = _face_models(models, score_threshold)
    cap = cv.VideoCapture(str(path))
    fps = cap.get(cv.CAP_PROP_FPS) or 30.0
    frames = int(cap.get(cv.CAP_PROP_FRAME_COUNT) or 0)
    rows: list[dict] = []
    for frame_no in range(0, frames, max(1, round(fps * every))):
        cap.set(cv.CAP_PROP_POS_FRAMES, frame_no)
        ok, img = cap.read()
        if not ok:
            break
        h, w = img.shape[:2]
        det.setInputSize((w, h))
        found = det.detect(img)[1]
        if found is None:
            continue
        t = round(frame_no / fps, 3)
        for i, raw in enumerate(sorted(found, key=lambda r: (round(float(r[0]), 1), round(float(r[1]), 1)))):
            fx, fy, fw, fh = (float(x) for x in raw[:4])
            box = [max(0.0, min(1.0, v)) for v in (fx / w, fy / h, (fx + fw) / w, (fy + fh) / h)]
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            box_px = round(min(fw, fh))
            vec = _unit(sf.feature(sf.alignCrop(img, raw))) if box_px >= min_box_px else None
            rows.append({"t": t, "face": i, "score": round(float(raw[-1]), 4), "box": [round(v, 5) for v in box],
                         "box_px": box_px, "vec": vec})
    cap.release()
    return rows


def _audio(path: Path) -> np.ndarray:
    raw = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
        check=True, capture_output=True,
    ).stdout
    return np.frombuffer(raw, dtype=np.float32)


@functools.cache
def _voice_models(models: str, diarize_threshold: float) -> tuple[Any, Any]:
    import sherpa_onnx as so

    root = Path(models)
    seg = str(root / "sherpa-onnx-pyannote-segmentation-3-0" / "model.onnx")
    emb = so.SpeakerEmbeddingExtractorConfig(model=str(root / "wespeaker_en_voxceleb_resnet34_LM.onnx"), num_threads=2)
    cfg = so.OfflineSpeakerDiarizationConfig(
        segmentation=so.OfflineSpeakerSegmentationModelConfig(
            pyannote=so.OfflineSpeakerSegmentationPyannoteModelConfig(model=seg), num_threads=2),
        embedding=emb,
        clustering=so.FastClusteringConfig(num_clusters=-1, threshold=diarize_threshold),
        min_duration_on=0.3,
        min_duration_off=0.5,
    )
    return so.OfflineSpeakerDiarization(cfg), so.SpeakerEmbeddingExtractor(emb)


def voices(path: Path, *, models: str, min_seconds: float = 2.0, diarize_threshold: float = 0.9,
           merge_gap: float = 1.5) -> list[dict]:
    """One row per speaking turn; turns shorter than `min_seconds` keep their row with `vec=None`."""
    audio = _audio(path)
    if len(audio) == 0:
        return []
    diarizer, extractor = _voice_models(models, diarize_threshold)
    end = len(audio) / SR
    turns: list[list[Any]] = []
    for r in diarizer.process(audio).sort_by_start_time():
        s, e, spk = r.start, min(r.end, end), r.speaker
        if turns and turns[-1][2] == spk and s - turns[-1][1] <= merge_gap:
            turns[-1][1] = max(turns[-1][1], e)
        else:
            turns.append([s, e, spk])
    rows = []
    for i, (s, e, spk) in enumerate(t for t in turns if t[1] > t[0]):
        vec = None
        if e - s >= min_seconds:
            stream = extractor.create_stream()
            stream.accept_waveform(SR, audio[int(s * SR):int(e * SR)])
            stream.input_finished()
            vec = _unit(np.asarray(extractor.compute(stream)))
        rows.append({"turn": i, "t0": round(s, 3), "t1": round(e, 3), "file_speaker": int(spk), "vec": vec})
    return rows
