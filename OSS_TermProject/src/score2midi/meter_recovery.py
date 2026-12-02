"""Verify a missing compound-meter change against both printed staves."""

from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path
from statistics import median

import numpy as np
from music21 import chord, meter, note, stream
from music21.exceptions21 import Music21Exception
from PIL import Image, ImageOps, ImageSequence

from score2midi.beam_image import _gray_array, _ink_mask, match_page_staves
from score2midi.beam_layout import _measure_regions, _staff_bounds
from score2midi.measure_rescan import StaffCrop, rescan_empty_measure
from score2midi.navigation_vision import _system_rows, _tessdata_path


def _read_six_eight(ink, staff, left, read_digit):
    spacing = median(b - a for a, b in zip(staff, staff[1:]))
    x0, x1 = round(left + 0.25 * spacing), round(left + 2.5 * spacing)
    strip = round(spacing * 0.07)
    margin = strip + 3
    top, bottom = staff[0] - margin, staff[-1] + margin + 1
    if spacing < 8 or top < 0 or bottom > ink.shape[0] or x0 < 0 or x1 > ink.shape[1]:
        return None
    crop = ink[top:bottom, x0:x1].copy()
    lines = [y - top for y in staff]
    for y in lines:
        crop[y - strip:y + strip + 1] = crop[y - strip - 2] & crop[y + strip + 2]

    spans = []
    for expected, glyph in zip(
        ("6", "8"),
        (crop[lines[0] - 2:lines[2]], crop[lines[2] + 1:lines[-1] + 2]),
    ):
        ys, xs = np.nonzero(glyph)
        if not xs.size:
            return None
        xa, xb, ya, yb = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        if not (
            0.55 * spacing <= xb - xa <= 1.8 * spacing
            and 1.2 * spacing <= yb - ya <= 2.1 * spacing
        ):
            return None
        symbol = Image.fromarray(255 - glyph[ya:yb, xa:xb])
        if read_digit(symbol) != expected:
            return None
        spans.append((x0 + xa, x0 + xb))
    if abs(sum(spans[0]) - sum(spans[1])) > 0.7 * spacing:
        return None
    return min(span[0] for span in spans), max(span[1] for span in spans), spacing


def _apply_six_eight(measure, left, scale, symbol) -> bool:
    x_min, x_max, spacing = symbol
    for event in list(measure.recurse().notes):
        if (
            not isinstance(event, (note.Note, chord.Chord))
            or event.quarterLength != 4
            or event.getOffsetInHierarchy(measure) != 0
        ):
            continue
        members = event.notes if isinstance(event, chord.Chord) else (event,)
        positions = [
            member.style.absoluteX if member.style.absoluteX is not None else event.style.absoluteX
            for member in members
        ]
        if positions and all(
            x is not None and x_min <= left + float(x) * scale + spacing / 2 <= x_max
            for x in positions
        ):
            event.activeSite.remove(event)
    measure.timeSignature = meter.TimeSignature("6/8")
    if not list(measure.recurse().notesAndRests):
        measure.insert(0, note.Rest(quarterLength=3, fullMeasure=True))
    return not list(measure.recurse().notes)


def recover_compound_meter(
    score: stream.Score, image: Path, musicxml: Path,
    recognize_crop: Callable[[Image.Image], stream.Score] | None = None,
) -> list[str]:
    parts = list(score.parts)
    if len(parts) != 2:
        return []
    _, regions = _measure_regions(musicxml)
    systems = defaultdict(list)
    for region in regions.values():
        systems[region.page, region.system].append(region)
    pending = defaultdict(list)
    for key, system in systems.items():
        for region in system[1:]:
            measures = [part.measure(region.global_number) for part in parts]
            if all(
                measure is not None and measure.timeSignature is None
                and measure.highestTime >= 3 and measure.barDuration.quarterLength == 1.5
                for measure in measures
            ):
                pending[key[0]].append((region, system, measures))
    if not pending:
        return []

    tessdata = _tessdata_path()
    if tessdata is None or not (tessdata / "eng.traineddata").is_file():
        return []
    try:
        from tesserocr import PSM, PyTessBaseAPI
    except ImportError:
        return []

    rows = _system_rows(musicxml)
    warnings = []
    with PyTessBaseAPI(path=str(tessdata), lang="eng", psm=PSM.SINGLE_CHAR) as api, Image.open(image) as document:
        api.SetVariable("tessedit_char_whitelist", "0123456789")

        def read_digit(symbol: Image.Image) -> str:
            answers = Counter()
            for width, height in ((1, 1), (1, 1.3), (0.85, 1.2)):
                scaled = symbol.resize(
                    (round(symbol.width * width), round(symbol.height * height)),
                    Image.Resampling.LANCZOS,
                )
                api.SetImage(ImageOps.expand(scaled, border=12, fill=255))
                digit = api.GetUTF8Text().strip()
                if len(digit) == 1 and api.MeanTextConf() >= 72:
                    answers[digit] += 1
            return next((digit for digit, votes in answers.items() if votes >= 2), "")

        for page_number, page in enumerate(ImageSequence.Iterator(document), 1):
            if page_number not in pending:
                continue
            page_systems = [system for number, system in systems if number == page_number]
            if [rows.get((page_number, system), system) for system in page_systems] != list(range(len(page_systems))):
                continue
            staves = match_page_staves(page, len(page_systems) * len(parts))
            if not staves:
                continue
            ink = _ink_mask(_gray_array(page))
            for region, system, measures in pending[page_number]:
                detections = []
                system_width = sum(item.width for item in system)
                if system_width <= 0:
                    continue
                for staff in staves[region.system * 2:region.system * 2 + 2]:
                    staff_left, staff_right = _staff_bounds(page, staff)
                    scale = (staff_right - staff_left) / system_width
                    left = staff_left + (region.x - system[0].x) * scale
                    shape = _read_six_eight(ink, staff, left, read_digit)
                    if shape is not None and scale > 0:
                        detections.append((staff, staff_left, left, scale, shape))
                if len(detections) != len(measures):
                    continue
                warnings.append(f"{region.global_number}마디: 양손 오선의 원본 표기를 대조해 6/8 박자표를 복구했습니다.")
                staves_to_scan = []
                missing = set()
                for index, (measure, detected) in enumerate(zip(measures, detections)):
                    staff, staff_left, left, scale, shape = detected
                    _, meter_right, spacing = shape
                    staves_to_scan.append(StaffCrop(
                        staff, staff_left, left, left + region.width * scale, scale, meter_right, spacing,
                    ))
                    if _apply_six_eight(measure, left, scale, shape):
                        missing.add(index)
                recovered = {}
                if missing and recognize_crop is not None:
                    try:
                        recovered = rescan_empty_measure(page, ink, measures, staves_to_scan, missing, recognize_crop)
                    except (OSError, RuntimeError, ValueError, Music21Exception):
                        warnings.append(
                            f"{region.global_number}마디: 잘라낸 악보를 다시 인식할 수 없었습니다."
                        )
                for index in sorted(missing):
                    if index in recovered:
                        message = f"마디를 잘라 다시 인식해 음표 {recovered[index]}개를 복구했습니다."
                    else:
                        message = "인식된 음표가 없어 원본을 확인해 주세요."
                    warnings.append(f"{region.global_number}마디 파트 {index + 1}: {message}")
    return warnings
