"""Correct a printed dotted-eighth/sixteenth pair with a missed beam hook."""

from collections import defaultdict
from fractions import Fraction
from statistics import median

import numpy as np
from music21 import note
from PIL import Image, ImageSequence

from score2midi.beam_image import _bands, _gray_array, _ink_mask, _remove_staff_lines, _stem_components, match_page_staves
from score2midi.beam_layout import _measure_regions, _staff_bounds
from score2midi.beam_prefix import _connected_beams, _filled_head
from score2midi.navigation_vision import _system_rows
from score2midi.pitch_recognition import recovered_pitch_reader


def _printed_pairs(measure):
    if measure.paddingLeft or measure.paddingRight:
        return
    containers = [measure, *measure.voices]
    starts = {event.getOffsetInHierarchy(measure) for event in measure.recurse().notesAndRests
              if not event.duration.isGrace}
    starts.add(measure.barDuration.quarterLength)
    for container in containers:
        events = [event for event in container.notesAndRests if not event.duration.isGrace]
        for first, second in zip(events, events[1:]):
            if any(not isinstance(event, note.Note) or event.tie or event.duration.tuplets
                   or event.style.absoluteX is None or event.beams.getNumbers() != [1]
                   for event in (first, second)):
                continue
            start = first.getOffsetInHierarchy(measure)
            lengths = {first.quarterLength, second.quarterLength}
            if (lengths == {0.5, 0.75} and start % 1 == 0 and start + 1 in starts
                    and second.offset == first.offset + first.quarterLength
                    and first.beams.getTypeByNumber(1) == "start" and second.beams.getTypeByNumber(1) == "stop"):
                yield container, first, second


def _near_end_levels(ink, left, right, spacing, first):
    end = left if first else right
    side = 1 if first else -1
    xs = np.arange(round(end.stem_x + side * 0.18 * spacing), round(end.stem_x + side * 0.78 * spacing), side)
    if not xs.size or xs.min() < 0 or xs.max() >= ink.shape[1]:
        return 0
    base = left.tip + (right.tip - left.tip) * (xs - left.stem_x) / (right.stem_x - left.stem_x)
    shifts = np.arange(round(spacing * 1.25))
    ys = np.rint(base[None, :] - end.direction * shifts[:, None]).astype(int)
    if ys.min() < 0 or ys.max() >= ink.shape[0]:
        return 0
    return sum(0.10 * spacing <= stop - start + 1 <= 0.48 * spacing
               for start, stop in _bands(np.mean(ink[ys, xs] > 0, axis=1), 0.77))


def _verify_hook(page_ink, staff, left, scale, measure, first, second):
    spacing = median(np.diff(staff))
    expected_x = [left + event.style.absoluteX * scale + spacing / 2 for event in (first, second)]
    if not 1.35 * spacing <= expected_x[1] - expected_x[0] <= 4 * spacing:
        return False
    x0 = max(0, round(expected_x[0] - 1.2 * spacing))
    x1 = min(page_ink.shape[1], round(expected_x[1] + 1.2 * spacing))
    y0 = max(0, round(staff[0] - 3.5 * spacing))
    y1 = min(page_ink.shape[0], round(staff[-1] + 3.5 * spacing))
    ink = page_ink[y0:y1, x0:x1]
    if min(ink.shape) < 3 * spacing:
        return False
    local_staff = tuple(y - y0 for y in staff)
    clean = _remove_staff_lines(ink, local_staff, spacing)
    heads = [head for stem in _stem_components(ink, spacing)
             if (head := _filled_head(clean, local_staff, spacing, stem)) is not None]
    read_pitch = recovered_pitch_reader(measure, staff, left, scale)
    if read_pitch is None:
        return False
    matched = []
    for event, x in zip((first, second), expected_x):
        candidates = [head for head in heads if abs(head.x + x0 - x) < 0.7 * spacing
                      and (pitch := read_pitch(head.x + x0, head.y + y0)) is not None
                      and pitch.diatonicNoteNum == event.pitch.diatonicNoteNum]
        if len(candidates) != 1:
            return False
        matched.append(candidates[0])
    a, b = matched
    if _connected_beams(ink, a, b, spacing) != 1:
        return False
    expected_levels = (2, 1) if first.quarterLength == 0.5 else (1, 2)
    return tuple(_near_end_levels(ink, a, b, spacing, side) for side in (True, False)) == expected_levels


def recover_partial_beams(score, page_document, musicxml):
    _, regions = _measure_regions(musicxml)
    rows = _system_rows(musicxml)
    systems, pending = defaultdict(list), defaultdict(list)
    for region in regions.values():
        systems[region.page, region.system].append(region)
        for index, part in enumerate(score.parts):
            measure = part.measure(region.global_number)
            if measure is not None:
                for container, first, second in _printed_pairs(measure):
                    pending[region.page].append((region, index, measure, container, first, second))
    warnings = []
    with Image.open(page_document) as document:
        for page, image in enumerate(ImageSequence.Iterator(document), 1):
            if not pending[page]:
                continue
            page_systems = [system for number, system in systems if page == number]
            if [rows.get((page, system), system) for system in page_systems] != list(range(len(page_systems))):
                continue
            part_count = len(score.parts)
            staves = match_page_staves(image, part_count * len(page_systems))
            if not staves:
                continue
            ink = _ink_mask(_gray_array(image))
            for region, index, measure, container, first, second in pending[page]:
                staff = staves[region.system * part_count + index]
                start, end = _staff_bounds(image, staff)
                system = systems[page, region.system]
                width = sum(item.width for item in system)
                if width <= 0 or end <= start:
                    continue
                scale = (end - start) / width
                left = start + (region.x - system[0].x) * scale
                if not _verify_hook(ink, staff, left, scale, measure, first, second):
                    continue
                short = first if first.quarterLength == 0.5 else second
                short.quarterLength = Fraction(1, 4)
                short.beams.append("partial", "right" if short is first else "left")
                container.setElementOffset(second, first.offset + first.quarterLength)
                warnings.append(f"{measure.number}마디 파트 {index + 1}: 짧은 보조 빔을 대조해 16분음표 길이를 복구했습니다.")
    return warnings
