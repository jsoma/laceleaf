"""Build a test bucket for the plain examples: two synthetic recordings made in code.

    python examples/plain/build_fixture.py OUT_DIR

OUT_DIR is replaced. The bucket holds `files` (rec1.mp4, rec2.mp4), `sections`, `transcripts` and `voice_guesses`.
"""
from __future__ import annotations

import math
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import av
import numpy as np
from PIL import Image, ImageDraw

import laceleaf

VIDEO_FPS = 30
VIDEO_WIDTH = 320
VIDEO_HEIGHT = 180
AUDIO_SAMPLE_RATE = 16000
AUDIO_FRAME_SAMPLES = 1024


@dataclass(frozen=True)
class SectionSpec:
    section_id: str
    transcript_id: str
    file: str
    start_frame: int
    end_frame: int
    voice: str
    text: str

    @property
    def t0(self) -> float:
        return self.start_frame / VIDEO_FPS

    @property
    def t1(self) -> float:
        return self.end_frame / VIDEO_FPS



VOICE_VISUALS: dict[str, tuple[tuple[int, int, int], float]] = {
    "rec1:v1": ((46, 98, 158), 261.63),
    "rec1:v2": ((166, 86, 40), 329.63),
    "rec1:v3": ((56, 132, 92), 392.00),
    "rec1:v4": ((124, 78, 148), 493.88),
    "rec2:v1": ((38, 118, 138), 293.66),
    "rec2:v2": ((172, 112, 36), 349.23),
    "rec2:v3": ((142, 62, 78), 440.00),
    "rec2:v4": ((84, 108, 62), 523.25),
}

RECORDING_FRAMES: dict[str, int] = {
    "rec1.mp4": 600,  # exact 20.0 s at 30 fps
    "rec2.mp4": 900,  # exact 30.0 s at 30 fps
}

SECTIONS: tuple[SectionSpec, ...] = (
    # rec1.mp4: 12 sections, 4 voices (rec1:v1..rec1:v4)
    # Every frame index is non-multiple of 15 so no timestamp ends in .0 or .5.
    # Exact zero-gap pair: rec1:s03.t1 == rec1:s04.t0 == 151/30.
    # Exact 1-second section: rec1:s05 == (190/30, 220/30), where t1 - t0 == 1.0 exact.
    SectionSpec(
        "rec1:s01",
        "rec1:t01",
        "rec1.mp4",
        10,
        52,
        "rec1:v1",
        "Good evening everyone, Mark Townsend calling the Carver Select Board meeting to order.",
    ),
    SectionSpec(
        "rec1:s02",
        "rec1:t02",
        "rec1.mp4",
        58,
        101,
        "rec1:v2",
        "Thank you Chair Townsend, this is Alex Rivera presenting the water main bid package.",
    ),
    SectionSpec(
        "rec1:s03",
        "rec1:t03",
        "rec1.mp4",
        107,
        151,
        "rec1:v3",
        "Sarah Chen from the Finance Committee here to confirm the reserve balance covers phase one.",
    ),
    SectionSpec(
        "rec1:s04",
        "rec1:t04",
        "rec1.mp4",
        151,
        184,
        "rec1:v1",
        "Thank you Ms. Chen, let us open the floor for public comment before voting.",
    ),
    SectionSpec(
        "rec1:s05",
        "rec1:t05",
        "rec1.mp4",
        190,
        220,
        "rec1:v4",
        "Second the motion.",
    ),
    SectionSpec(
        "rec1:s06",
        "rec1:t06",
        "rec1.mp4",
        232,
        281,
        "rec1:v2",
        "Our crew scheduled hydrant flushing along Main Street for the second week of November.",
    ),
    SectionSpec(
        "rec1:s07",
        "rec1:t07",
        "rec1.mp4",
        289,
        341,
        "rec1:v1",
        "Mark Townsend noting for the record that written notice goes to all abutters Friday.",
    ),
    SectionSpec(
        "rec1:s08",
        "rec1:t08",
        "rec1.mp4",
        349,
        398,
        "rec1:v3",
        "We also reviewed the culvert grant match and recommend approving the local share tonight.",
    ),
    SectionSpec(
        "rec1:s09",
        "rec1:t09",
        "rec1.mp4",
        406,
        452,
        "rec1:v4",
        "Could the board post the detour map on the town website before construction begins?",
    ),
    SectionSpec(
        "rec1:s10",
        "rec1:t10",
        "rec1.mp4",
        461,
        503,
        "rec1:v2",
        "Yes, engineering will publish the final traffic plan and contractor hotline tomorrow morning.",
    ),
    SectionSpec(
        "rec1:s11",
        "rec1:t11",
        "rec1.mp4",
        512,
        553,
        "rec1:v1",
        "All in favor of awarding the contract to Bay State Utilities say aye.",
    ),
    SectionSpec(
        "rec1:s12",
        "rec1:t12",
        "rec1.mp4",
        562,
        593,
        "rec1:v3",
        "Aye, and Finance Committee records unanimous support for the warrant article.",
    ),
    # rec2.mp4: 16 sections, 4 voices (rec2:v1..rec2:v4)
    SectionSpec(
        "rec2:s01",
        "rec2:t01",
        "rec2.mp4",
        11,
        56,
        "rec2:v1",
        "Dan Ryan chairing tonight's joint capital planning session on November tenth.",
    ),
    SectionSpec(
        "rec2:s02",
        "rec2:t02",
        "rec2.mp4",
        64,
        112,
        "rec2:v2",
        "Elena Morales here with the school department roof inspection and cost schedule.",
    ),
    SectionSpec(
        "rec2:s03",
        "rec2:t03",
        "rec2.mp4",
        121,
        169,
        "rec2:v3",
        "We checked the state reimbursement timeline and expect formal approval in early spring.",
    ),
    SectionSpec(
        "rec2:s04",
        "rec2:t04",
        "rec2.mp4",
        178,
        223,
        "rec2:v1",
        "Thank you Mr. Cannon, can you confirm whether the debt exclusion requires a ballot vote?",
    ),
    SectionSpec(
        "rec2:s05",
        "rec2:t05",
        "rec2.mp4",
        232,
        278,
        "rec2:v4",
        "Patty O'Connor speaking for the Recreation Committee regarding the field lighting estimate.",
    ),
    SectionSpec(
        "rec2:s06",
        "rec2:t06",
        "rec2.mp4",
        287,
        338,
        "rec2:v2",
        "The elementary roof warranty expires in June so phasing the south wing first saves overtime.",
    ),
    SectionSpec(
        "rec2:s07",
        "rec2:t07",
        "rec2.mp4",
        347,
        394,
        "rec2:v1",
        "Dan Ryan asking every department head to submit updated quotes before the budget workshop.",
    ),
    SectionSpec(
        "rec2:s08",
        "rec2:t08",
        "rec2.mp4",
        403,
        448,
        "rec2:v3",
        "The town administrator office will circulate the five-year capital spreadsheet on Wednesday.",
    ),
    SectionSpec(
        "rec2:s09",
        "rec2:t09",
        "rec2.mp4",
        457,
        506,
        "rec2:v4",
        "We also collected vendor bids for the community center playground resurfacing project.",
    ),
    SectionSpec(
        "rec2:s10",
        "rec2:t10",
        "rec2.mp4",
        514,
        562,
        "rec2:v2",
        "Elena Morales confirming that the structural engineer signed off on the solar load report.",
    ),
    SectionSpec(
        "rec2:s11",
        "rec2:t11",
        "rec2.mp4",
        571,
        619,
        "rec2:v1",
        "Next item is the library HVAC chiller replacement requested in the October memo.",
    ),
    SectionSpec(
        "rec2:s12",
        "rec2:t12",
        "rec2.mp4",
        628,
        673,
        "rec2:v3",
        "Our energy grant covers thirty percent of the chiller equipment if ordered by March.",
    ),
    SectionSpec(
        "rec2:s13",
        "rec2:t13",
        "rec2.mp4",
        682,
        728,
        "rec2:v4",
        "Recreation volunteers offered to help clear brush along the north trailhead this weekend.",
    ),
    SectionSpec(
        "rec2:s14",
        "rec2:t14",
        "rec2.mp4",
        737,
        784,
        "rec2:v2",
        "Before we adjourn I will hand the revised capital table to the town clerk for filing.",
    ),
    SectionSpec(
        "rec2:s15",
        "rec2:t15",
        "rec2.mp4",
        793,
        839,
        "rec2:v1",
        "Motion to adjourn the capital planning session and reconvene on November seventeenth.",
    ),
    SectionSpec(
        "rec2:s16",
        "rec2:t16",
        "rec2.mp4",
        848,
        892,
        "rec2:v4",
        "Second the motion to adjourn, thank you everyone for your work tonight.",
    ),
)

VOICE_GUESSES: tuple[dict[str, Any], ...] = (
    # rec1.mp4: high clean, medium + high two_people_score, medium clean (rec1:v4 intentionally omitted: no guess row)
    {
        "file": "rec1.mp4",
        "voice": "rec1:v1",
        "name": "Mark Townsend",
        "confidence": "high",
        "two_people_score": 0.08,
        "quote": "Good evening everyone, Mark Townsend calling the Carver Select Board meeting to order.",
        "evidence_quotes": 4,
        "evidence_quotes_by_voice": 3,
        "evidence_quotes_by_others": 1,
        "evidence_name_said_by_voice": 2,
        "evidence_name_said_by_others": 1,
        "evidence_passes_agree": 2,
        "evidence_other_voices_with_same_name": 0,
    },
    {
        "file": "rec1.mp4",
        "voice": "rec1:v2",
        "name": "Alex Rivera",
        "confidence": "medium",
        "two_people_score": 0.58,
        "quote": "Thank you Chair Townsend, this is Alex Rivera presenting the water main bid package.",
        "evidence_quotes": 2,
        "evidence_quotes_by_voice": 2,
        "evidence_quotes_by_others": 0,
        "evidence_name_said_by_voice": 1,
        "evidence_name_said_by_others": 0,
        "evidence_passes_agree": 1,
        "evidence_other_voices_with_same_name": 0,
    },
    {
        "file": "rec1.mp4",
        "voice": "rec1:v3",
        "name": "Sarah Chen",
        "confidence": "medium",
        "two_people_score": 0.12,
        "quote": "Sarah Chen from the Finance Committee here to confirm the reserve balance covers phase one.",
        "evidence_quotes": 2,
        "evidence_quotes_by_voice": 1,
        "evidence_quotes_by_others": 1,
        "evidence_name_said_by_voice": 1,
        "evidence_name_said_by_others": 1,
        "evidence_passes_agree": 1,
        "evidence_other_voices_with_same_name": 0,
    },
    # rec2.mp4: high clean, medium clean, low confidence, medium + high two_people_score
    {
        "file": "rec2.mp4",
        "voice": "rec2:v1",
        "name": "Dan Ryan",
        "confidence": "high",
        "two_people_score": 0.06,
        "quote": "Dan Ryan chairing tonight's joint capital planning session on November tenth.",
        "evidence_quotes": 3,
        "evidence_quotes_by_voice": 3,
        "evidence_quotes_by_others": 0,
        "evidence_name_said_by_voice": 2,
        "evidence_name_said_by_others": 0,
        "evidence_passes_agree": 2,
        "evidence_other_voices_with_same_name": 0,
    },
    {
        "file": "rec2.mp4",
        "voice": "rec2:v2",
        "name": "Elena Morales",
        "confidence": "medium",
        "two_people_score": 0.14,
        "quote": "Elena Morales here with the school department roof inspection and cost schedule.",
        "evidence_quotes": 2,
        "evidence_quotes_by_voice": 2,
        "evidence_quotes_by_others": 0,
        "evidence_name_said_by_voice": 2,
        "evidence_name_said_by_others": 0,
        "evidence_passes_agree": 1,
        "evidence_other_voices_with_same_name": 0,
    },
    {
        "file": "rec2.mp4",
        "voice": "rec2:v3",
        "name": "Glenn Cannon",
        "confidence": "low",
        "two_people_score": 0.21,
        "quote": "Thank you Mr. Cannon, can you confirm whether the debt exclusion requires a ballot vote?",
        "evidence_quotes": 1,
        "evidence_quotes_by_voice": 0,
        "evidence_quotes_by_others": 1,
        "evidence_name_said_by_voice": 0,
        "evidence_name_said_by_others": 1,
        "evidence_passes_agree": 1,
        "evidence_other_voices_with_same_name": 0,
    },
    {
        "file": "rec2.mp4",
        "voice": "rec2:v4",
        "name": "Patty O'Connor",
        "confidence": "medium",
        "two_people_score": 0.52,
        "quote": "Patty O'Connor speaking for the Recreation Committee regarding the field lighting estimate.",
        "evidence_quotes": 2,
        "evidence_quotes_by_voice": 2,
        "evidence_quotes_by_others": 0,
        "evidence_name_said_by_voice": 1,
        "evidence_name_said_by_others": 0,
        "evidence_passes_agree": 1,
        "evidence_other_voices_with_same_name": 0,
    },
)
def _synthetic_audio(total_samples: int, sections: list[SectionSpec]) -> np.ndarray:
    # Build audio track (float32 mono in [-1, 1]): distinct tone + amplitude envelope per section
    audio = np.zeros(total_samples, dtype=np.float32)
    t_all = np.arange(total_samples, dtype=np.float64) / AUDIO_SAMPLE_RATE
    # Very quiet ambient room tone so non-speech spans remain non-NaN and small in peaks
    audio += (0.015 * np.sin(2.0 * math.pi * 110.0 * t_all)).astype(np.float32)

    for idx, sec in enumerate(sections):
        s0 = max(0, round(sec.t0 * AUDIO_SAMPLE_RATE))
        s1 = min(total_samples, round(sec.t1 * AUDIO_SAMPLE_RATE))
        if s1 <= s0:
            continue
        _, freq = VOICE_VISUALS[sec.voice]
        seg_t = np.arange(s1 - s0, dtype=np.float64) / AUDIO_SAMPLE_RATE
        # Syllabic amplitude envelope so waveform peaks show clear speech cadence
        mod_hz = 3.2 + (idx % 4) * 0.7
        env = 0.45 + 0.35 * np.sin(2.0 * math.pi * mod_hz * seg_t)
        tone = 0.65 * env * (
            0.75 * np.sin(2.0 * math.pi * freq * seg_t)
            + 0.25 * np.sin(2.0 * math.pi * (freq * 1.5) * seg_t)
        )
        audio[s0:s1] = tone.astype(np.float32)
    return audio


def _video_frames(filename: str, total_frames: int, sections: list[SectionSpec]) -> list[np.ndarray]:
    # Pre-render distinct RGB frames for gap + each section (fast & deterministic)
    def make_card(bg: tuple[int, int, int], header: str, sub: str) -> np.ndarray:
        img = Image.new("RGB", (VIDEO_WIDTH, VIDEO_HEIGHT), bg)
        draw = ImageDraw.Draw(img)
        draw.rectangle([10, 10, VIDEO_WIDTH - 11, VIDEO_HEIGHT - 11], outline=(235, 235, 235), width=2)
        draw.text((24, 52), header, fill=(255, 255, 255))
        draw.text((24, 92), sub, fill=(235, 235, 235))
        return np.asarray(img, dtype=np.uint8)

    gap_frame = make_card((34, 38, 46), filename, "pause / room tone")
    section_cards: dict[str, np.ndarray] = {}
    for sec in sections:
        color, _ = VOICE_VISUALS[sec.voice]
        section_cards[sec.section_id] = make_card(
            color,
            f"{sec.section_id}  ({sec.voice})",
            f"{sec.t0:.3f}s - {sec.t1:.3f}s",
        )

    # Map each video frame index to its section card
    frame_lookup: list[np.ndarray] = [gap_frame] * total_frames
    for sec in sections:
        card = section_cards[sec.section_id]
        for f_idx in range(max(0, sec.start_frame), min(total_frames, sec.end_frame)):
            frame_lookup[f_idx] = card
    return frame_lookup


def write_synthetic_mp4(
    path: Path,
    *,
    filename: str,
    total_frames: int,
    sections: list[SectionSpec],
) -> None:
    """Create a deterministic H.264 + AAC 16 kHz mono MP4 with faststart enabled."""
    total_samples = round(total_frames / VIDEO_FPS * AUDIO_SAMPLE_RATE)
    audio = _synthetic_audio(total_samples, sections)
    frame_lookup = _video_frames(filename, total_frames, sections)

    with av.open(str(path), mode="w", options={"movflags": "+faststart"}) as container:
        vstream = container.add_stream("libx264", rate=VIDEO_FPS)
        vstream.width = VIDEO_WIDTH
        vstream.height = VIDEO_HEIGHT
        vstream.pix_fmt = "yuv420p"
        vstream.options = {"preset": "ultrafast", "crf": "28", "tune": "stillimage"}

        astream = container.add_stream("aac", rate=AUDIO_SAMPLE_RATE, layout="mono")
        astream.bit_rate = 64000

        for f_idx in range(total_frames):
            vframe = av.VideoFrame.from_ndarray(frame_lookup[f_idx], format="rgb24")
            vframe.pts = f_idx
            for packet in vstream.encode(vframe):
                container.mux(packet)

        pts = 0
        for start in range(0, total_samples, AUDIO_FRAME_SAMPLES):
            chunk = audio[start : start + AUDIO_FRAME_SAMPLES]
            if len(chunk) < AUDIO_FRAME_SAMPLES:
                padded = np.zeros(AUDIO_FRAME_SAMPLES, dtype=np.float32)
                padded[: len(chunk)] = chunk
                chunk = padded
            aframe = av.AudioFrame.from_ndarray(chunk[np.newaxis, :], format="fltp", layout="mono")
            aframe.sample_rate = AUDIO_SAMPLE_RATE
            aframe.pts = pts
            pts += AUDIO_FRAME_SAMPLES
            for packet in astream.encode(aframe):
                container.mux(packet)

        for packet in vstream.encode():
            container.mux(packet)
        for packet in astream.encode():
            container.mux(packet)


def build_fixture_bucket(out_dir: Path) -> laceleaf.Bucket:
    """Build the fixture bucket at out_dir (replacing anything there) and return it open."""
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    b = laceleaf.open(out_dir, create=True)
    with tempfile.TemporaryDirectory(prefix="laceleaf-plain-fixture-") as tmp:
        file_map: dict[str, Path] = {}
        for fname, n_frames in RECORDING_FRAMES.items():
            file_map[fname] = Path(tmp) / fname
            write_synthetic_mp4(file_map[fname], filename=fname, total_frames=n_frames,
                                sections=[s for s in SECTIONS if s.file == fname])
        b.add_files("files", file_map, copy=True)
    b.add_table("sections", [{"section_id": s.section_id, "file": s.file, "t0": s.t0, "t1": s.t1, "voice": s.voice}
                             for s in SECTIONS], key="section_id", mode="replace")
    b.add_table("transcripts", [{"transcript_id": s.transcript_id, "file": s.file, "t0": s.t0, "t1": s.t1,
                                 "text": s.text} for s in SECTIONS], key="transcript_id", mode="replace")
    b.add_table("voice_guesses", list(VOICE_GUESSES), key=("file", "voice"), mode="replace")
    return b


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out_dir", type=Path)
    args = ap.parse_args()
    with build_fixture_bucket(args.out_dir) as b:
        print(f"{args.out_dir}: {', '.join(sorted(b.names()))}")


if __name__ == "__main__":
    main()
