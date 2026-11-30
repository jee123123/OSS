"""Recover a misread single line beginning with an eighth rest and a double beam."""

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from statistics import median

import cv2
import numpy as np
from music21 import beam, note, stream
from PIL import Image, ImageSequence

from score2midi.beam_image import (
    _bands, _components, _gray_array, _ink_mask, _remove_staff_lines,
    _stem_components, match_page_staves,
)
from score2midi.beam_layout import _measure_regions, _staff_bounds
from score2midi.beam_recovery import _has_complete_timeline
from score2midi.navigation_vision import _system_rows
from score2midi.pitch_recognition import recovered_pitch_reader


@dataclass(frozen=True)
class _StemNote:
    x: int
    y: int
    stem_x: float
    tip: int
    direction: int


def _filled_head(ink, staff, spacing, stem) -> _StemNote | None:
    x, y, width, height, _ = stem
    if not 2.4 * spacing <= height <= 4.8 * spacing or width > 0.30 * spacing:
        return None

    stem_x = x + (width - 1) / 2
    scores = []
    for direction, endpoint, tip in ((1, y, y + height - 1), (-1, y + height - 1, y)):
        head_x = round(stem_x + direction * spacing * 0.5)
        half_space = spacing / 2
        head_y = round(staff[-1] + half_space * round(
            (endpoint + direction * spacing * 0.2 - staff[-1]) / half_space
        ))
        half_width, half_height = round(spacing * 0.52), round(spacing * 0.31)
        x0, x1 = head_x - half_width, head_x + half_width + 1
        y0, y1 = head_y - half_height, head_y + half_height + 1
        if x0 < 0 or x1 > ink.shape[1] or y0 < 0 or y1 > ink.shape[0]:
            continue
        yy, xx = np.ogrid[y0:y1, x0:x1]
        mask = ((xx - head_x) / half_width) ** 2 + ((yy - head_y) / half_height) ** 2 <= 1
        mask &= abs(xx - stem_x) > spacing * 0.20
        for line in staff:
            mask &= abs(yy - line) > round(spacing * 0.12)
        if mask.any():
            scores.append((
                float(np.mean(ink[y0:y1, x0:x1][mask] > 0)),
                _StemNote(head_x, head_y, stem_x, tip, direction),
            ))
    scores.sort(key=lambda item: item[0], reverse=True)
    if not scores or scores[0][0] < 0.78 or (len(scores) == 2 and scores[0][0] - scores[1][0] < 0.17):
        return None
    return scores[0][1]


def _connected_beams(ink, left: _StemNote, right: _StemNote, spacing: float) -> int:
    distance = right.stem_x - left.stem_x
    if left.direction != right.direction or not 0.7 * spacing <= distance <= 4 * spacing:
        return 0
    if abs(right.tip - left.tip) > 0.35 * distance:
        return 0

    margin = spacing * 0.16
    xs = np.arange(round(left.stem_x + margin), round(right.stem_x - margin))
    tips = left.tip + (right.tip - left.tip) * (xs - left.stem_x) / distance
    offsets = np.arange(round(spacing * 1.65))
    ys = np.rint(tips[None, :] - left.direction * offsets[:, None]).astype(int)
    if ys.min() < 0 or ys.max() >= ink.shape[0]:
        return 0
    support = np.mean(ink[ys, xs] > 0, axis=1)
    ribbons = [
        start for start, end in _bands(support, 0.74)
        if spacing * 0.10 <= end - start + 1 <= spacing * 0.52
    ]
    if not ribbons or ribbons[0] > spacing * 0.28:
        return 0
    return len(ribbons)


def _has_leading_rest(ink, staff, spacing, first_x):
    left = max(0, round(first_x - 4 * spacing))
    right = round(first_x - 0.8 * spacing)
    top = round(staff[1] - 0.4 * spacing)
    bottom = round(staff[3] + 0.5 * spacing)
    if right <= left:
        return False
    crop = cv2.morphologyEx(
        ink[top:bottom, left:right], cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, max(3, round(spacing * 0.33)))),
    )
    candidates = 0
    for x, y, width, height, _ in _components(crop):
        if not (0.65 * spacing <= width <= 1.30 * spacing and 1.20 * spacing <= height <= 2.05 * spacing):
            continue
        symbol = crop[y:y + height, x:x + width]
        upper, middle, lower = np.array_split(symbol, 3)
        after = np.argwhere(lower > 0)
        center = np.argwhere(middle > 0)
        if (
            len(after) and len(center)
            and np.count_nonzero(upper) > 1.45 * len(after)
            and center[:, 1].mean() - after[:, 1].mean() > width * 0.08
        ):
            candidates += 1
    return candidates == 1


def _has_ink_at_tip(ink, candidate: _StemNote, spacing: float) -> bool:
    x = round(candidate.stem_x)
    margin, radius = round(spacing * 0.16), round(spacing * 0.85)
    direction = candidate.direction
    tip = candidate.tip
    ya, yb = sorted((tip - direction * round(spacing * 1.6), tip + direction * round(spacing * 0.2)))
    if x - radius < 0 or x + radius >= ink.shape[1] or ya < 0 or yb >= ink.shape[0]:
        return True
    sides = (ink[ya:yb, x - radius:x - margin], ink[ya:yb, x + margin:x + radius])
    return any(np.mean(side > 0) > 0.055 for side in sides)


def _repair_measure(measure, original, bar_length, page_ink, staff, left, right, scale):
    spacing = float(median(np.diff(staff)))
    origin = round(left)
    top = max(0, round(staff[0] - 3 * spacing))
    bottom = min(page_ink.shape[0], round(staff[-1] + 3 * spacing))
    staff_in_crop = tuple(y - top for y in staff)
    ink = page_ink[top:bottom, origin:round(right)]
    if min(ink.shape) <= 4 * spacing or spacing < 6:
        return False

    clean = _remove_staff_lines(ink, staff_in_crop, spacing)
    stems = _stem_components(ink, spacing)
    first_anchor = min(float(event.style.absoluteX) for event in original) * scale
    candidates = sorted(
        (
            candidate for stem in stems
            if (candidate := _filled_head(clean, staff_in_crop, spacing, stem)) is not None
            and candidate.x >= first_anchor - 1.2 * spacing
        ),
        key=lambda item: item.x,
    )
    if len(candidates) < max(3, len(original)) or any(
        following.x - current.x < 0.72 * spacing
        for current, following in zip(candidates, candidates[1:])
    ):
        return False
    if not _has_leading_rest(clean, staff_in_crop, spacing, candidates[0].x):
        return False

    links = [0, *(_connected_beams(clean, a, b, spacing) for a, b in zip(candidates, candidates[1:])), 0]
    if links[1] != 2 or max(links) > 2:
        return False

    read_pitch = recovered_pitch_reader(measure, staff, left, scale)
    if read_pitch is None:
        return False
    detected_pitches = [read_pitch(item.x + origin, item.y + top) for item in candidates]
    if any(pitch is None for pitch in detected_pitches):
        return False
    matches = {}
    for event in original:
        x = left + float(event.style.absoluteX) * scale + spacing / 2
        nearby = [
            index for index, (candidate, detected) in enumerate(zip(candidates, detected_pitches))
            if abs(candidate.x + origin - x) <= 0.82 * spacing
            and event.pitch.diatonicNoteNum == detected.diatonicNoteNum
        ]
        if len(nearby) != 1 or nearby[0] in matches:
            return False
        matches[nearby[0]] = event

    durations = []
    for index, candidate in enumerate(candidates):
        level = max(links[index:index + 2])
        if level:
            duration = Fraction(1, 2 ** level)
        elif not _has_ink_at_tip(clean, candidate, spacing):
            duration = Fraction(1)
        elif index in matches and matches[index].quarterLength == 0.5:
            duration = Fraction(1, 2)
        else:
            return False
        durations.append(duration)
    leading = Fraction(1, 2)
    if sum(durations, leading) != bar_length:
        return False

    for voice in list(measure.voices):
        measure.remove(voice)
    for event in list(measure.notesAndRests):
        measure.remove(event)
    measure.insert(0, note.Rest(quarterLength=leading))
    offset = leading
    for index, (candidate, duration, detected) in enumerate(zip(candidates, durations, detected_pitches)):
        event = matches.get(index)
        if event is None:
            event = note.Note(detected)
            event.style.absoluteX = (candidate.x + origin - left - spacing / 2) / scale
        event.quarterLength = duration
        event.beams = beam.Beams()
        previous, following = links[index:index + 2]
        for level in range(1, max(previous, following) + 1):
            kind = "start" if previous < level else "stop" if following < level else "continue"
            event.beams.append(kind)
        measure.insert(offset, event)
        offset += duration
    return True


def recover_leading_rest_beams(
    score: stream.Score, page_document: Path, musicxml: Path,
) -> tuple[list[str], set[tuple[int, int, int]]]:
    _, regions = _measure_regions(musicxml)
    rows = _system_rows(musicxml)
    by_system = defaultdict(list)
    for region in regions.values():
        by_system[region.page, region.system].append(region)

    # Only inspect bars with inconsistent timing and no recognized rest.
    pending = defaultdict(list)
    for region in regions.values():
        for part_number, part in enumerate(score.parts, 1):
            measure = part.measure(region.global_number)
            if measure is None or measure.paddingLeft or measure.paddingRight:
                continue
            original = list(measure.recurse().notesAndRests)
            if len(original) < 3 or any(
                not isinstance(event, note.Note)
                or event.tie is not None or event.duration.isGrace or event.duration.tuplets
                or event.style.absoluteX is None
                or (event.pitch.accidental is not None and event.pitch.accidental.displayStatus is True)
                for event in original
            ):
                continue
            bar_length = Fraction(measure.barDuration.quarterLength)
            voices = list(measure.voices)
            if len(voices) > 1 or not _has_complete_timeline(voices[0] if voices else measure, bar_length):
                pending[region.page].append((region, part_number, measure, original, bar_length))
    if not pending:
        return [], set()

    warnings, recovered = [], set()
    with Image.open(page_document) as document:
        for page_number, page in enumerate(ImageSequence.Iterator(document), 1):
            if page_number not in pending:
                continue
            systems = [system for number, system in by_system if number == page_number]
            page_rows = [rows.get((page_number, system), system) for system in systems]
            part_count = len(score.parts)
            if page_rows != list(range(len(systems))):
                continue
            staves = match_page_staves(page, len(systems) * part_count)
            if not staves:
                continue
            ink = _ink_mask(_gray_array(page))
            bounds = {}
            for region, part_number, measure, original, bar_length in pending[page_number]:
                staff_index = region.system * part_count + part_number - 1
                staff = staves[staff_index]
                if staff_index not in bounds:
                    bounds[staff_index] = _staff_bounds(page, staff)
                staff_left, staff_right = bounds[staff_index]
                system = by_system[page_number, region.system]
                system_width = sum(item.width for item in system)
                if system_width <= 0 or region.width <= 0 or staff_right <= staff_left:
                    continue
                scale = (staff_right - staff_left) / system_width
                left = staff_left + (region.x - min(item.x for item in system)) * scale
                right = left + region.width * scale
                if _repair_measure(measure, original, bar_length, ink, staff, left, right, scale):
                    recovered.add((page_number, region.local_number, part_number))
                    warnings.append(
                        f"{region.global_number}마디 파트 {part_number}: "
                        "원본의 첫 8분쉼표와 빔에 맞춰 음표 길이와 시작 위치를 복구했습니다."
                    )
    return warnings, recovered
