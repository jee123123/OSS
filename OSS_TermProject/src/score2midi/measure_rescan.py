"""Re-recognize a blank piano measure and verify the returned notes against the image."""

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from fractions import Fraction
from statistics import median

import numpy as np
from music21 import note, stream
from PIL import Image, ImageDraw

from score2midi.beam_image import _notehead_candidates, _remove_staff_lines, _stem_components
from score2midi.beam_prefix import _filled_head
from score2midi.pitch_recognition import recovered_pitch_reader


@dataclass(frozen=True)
class StaffCrop:
    lines: tuple[int, int, int, int, int]
    system_left: int
    left: float
    right: float
    scale: float
    meter_right: int
    spacing: float


def _rescan_image(page: Image.Image, staves: list[StaffCrop]) -> Image.Image | None:
    spacing = median(staff.spacing for staff in staves)
    top = max(0, round(staves[0].lines[0] - 3 * spacing))
    bottom = min(page.height, round(staves[-1].lines[-1] + 3.5 * spacing))
    left = round(median(staff.left for staff in staves))
    right = min(page.width, round(median(staff.right for staff in staves) + 0.18 * spacing))
    system_left = round(median(staff.system_left for staff in staves))
    context_start = max(0, round(system_left - 2.5 * spacing))
    context_end = round(system_left + 3.9 * spacing)
    if (
        context_end >= left or (right - left) < 5 * spacing or bottom <= top
        or any(abs(staff.left - left) > 0.5 * spacing for staff in staves)
        or any(abs(staff.system_left - system_left) > 0.5 * spacing for staff in staves)
    ):
        return None

    margin = round(4 * spacing)
    seam = margin + context_end - context_start
    with Image.new("L", (seam + right - left + margin, bottom - top + margin), 255) as image:
        top_margin = margin // 2
        image.paste(page.crop((context_start, top, context_end, bottom)), (margin, top_margin))
        image.paste(page.crop((left, top, right, bottom)), (seam, top_margin))
        draw = ImageDraw.Draw(image)
        for staff in staves:
            end = round(seam + staff.meter_right - left + 0.18 * spacing)
            ys = [line - top + top_margin for line in staff.lines]
            draw.rectangle(
                (seam, round(ys[0] - 0.5 * spacing), end, round(ys[-1] + 0.5 * spacing)),
                fill=255,
            )
            for y in ys:
                draw.line((seam, y, end, y), fill=0, width=max(1, round(spacing * 0.15)))
        ratio = 32 / spacing
        return image.resize(
            (round(image.width * ratio), round(image.height * ratio)),
            Image.Resampling.LANCZOS,
        )


def _verified_notes(ink, target: stream.Measure, source: stream.Measure, staff: StaffCrop):
    events = list(source.recurse().notesAndRests)
    if len(events) < 2 or any(
        not isinstance(event, note.Note) or event.tie is not None or event.duration.isGrace
        for event in events
    ):
        return []
    expected = Fraction(target.barDuration.quarterLength)
    offset = Fraction(0)
    for event in events:
        if Fraction(event.getOffsetInHierarchy(source)) != offset or event.quarterLength <= 0:
            return []
        offset += Fraction(event.quarterLength)
    if offset != expected:
        return []

    spacing = staff.spacing
    x0 = max(0, round(staff.meter_right + 0.15 * spacing))
    x1 = min(ink.shape[1], round(staff.right))
    y0 = max(0, round(staff.lines[0] - 3 * spacing))
    y1 = min(ink.shape[0], round(staff.lines[-1] + 3 * spacing))
    crop = ink[y0:y1, x0:x1]
    if min(crop.shape) < 3 * spacing:
        return []
    lines = tuple(y - y0 for y in staff.lines)
    clean = _remove_staff_lines(crop, lines, spacing)
    candidates = [
        (head.x, head.y) for stem in _stem_components(crop, spacing)
        if (head := _filled_head(clean, lines, spacing, stem)) is not None
    ]
    for x, y, confidence in _notehead_candidates(clean, lines, spacing):
        staff_step = (y - lines[-1]) * 2 / spacing
        if (
            confidence >= 0.79 and abs(staff_step - round(staff_step)) <= 0.28
            and all(abs(x - old_x) > 0.55 * spacing for old_x, _ in candidates)
        ):
            candidates.append((x, y))
    candidates.sort()
    read_pitch = recovered_pitch_reader(target, staff.lines, staff.left, staff.scale)
    if len(candidates) != len(events) or read_pitch is None or any(
        right[0] - left[0] < 0.72 * spacing for left, right in zip(candidates, candidates[1:])
    ):
        return []
    result = []
    for event, (x, y) in zip(events, candidates):
        x, y = x + x0, y + y0
        written = read_pitch(x, y)
        if written is None or written.midi != event.pitch.midi:
            return []
        copied = deepcopy(event)
        copied.style.absoluteX = (x - staff.left - spacing / 2) / staff.scale
        result.append((event.getOffsetInHierarchy(source), copied))
    return result


def rescan_empty_measure(
    page: Image.Image,
    ink: np.ndarray,
    measures: list[stream.Measure],
    staves: list[StaffCrop],
    missing: set[int],
    recognize: Callable[[Image.Image], stream.Score],
) -> dict[int, int]:
    image = _rescan_image(page, staves)
    if image is None:
        return {}
    with image:
        score = recognize(image)
    parts = list(score.parts)
    if len(parts) != len(staves):
        return {}
    sources = [list(part.getElementsByClass(stream.Measure)) for part in parts]
    if any(len(measures) != 1 for measures in sources):
        return {}

    recovered = {}
    for index in sorted(missing):
        target = measures[index]
        replacement = _verified_notes(ink, target, sources[index][0], staves[index])
        if not replacement or list(target.recurse().notes):
            continue
        for rest in list(target.recurse().getElementsByClass(note.Rest)):
            rest.activeSite.remove(rest)
        for offset, event in replacement:
            target.insert(offset, event)
        recovered[index] = len(replacement)
    return recovered
