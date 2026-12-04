"""Recover a printed final piano measure omitted by optical recognition."""

from copy import deepcopy
from fractions import Fraction
from statistics import median

import cv2
import numpy as np
from music21 import layout, note, stream
from PIL import Image, ImageDraw

from score2midi.beam_image import _bands, _gray_array, _ink_mask, match_page_staves
from score2midi.beam_layout import _measure_regions, _staff_bounds
from score2midi.beam_recovery import _has_complete_timeline
from score2midi.navigation_vision import _system_rows


def _printed_dividers(ink, staves, left, right, spacing):
    upper, lower = staves
    columns = np.count_nonzero(ink[upper[0]:lower[-1] + 1], axis=0)
    bands = _bands(columns, round(0.88 * (lower[-1] + 1 - upper[0])))
    dividers = []
    for start, end in bands:
        if start < left + spacing or end > right + spacing:
            continue
        if dividers and start - dividers[-1][1] < 0.7 * spacing:
            dividers[-1] = dividers[-1][0], end
        else:
            dividers.append((start, end))
    return dividers


def _tail_image(page, ink, staves, left, divider, right, spacing):
    top = max(0, round(staves[0][0] - 3.5 * spacing))
    bottom = min(page.height, round(staves[-1][-1] + 3.5 * spacing))
    bar_a, bar_b = divider
    start = round(bar_a - 0.40 * spacing)
    context_end = round(left + 3.9 * spacing)
    if start <= context_end or right - start < 5 * spacing:
        return None
    margin = round(spacing * 3)
    context_start = max(0, round(left - 2.2 * spacing))
    join = margin + context_end - context_start
    seam = join + round(1.1 * spacing)
    crop = Image.new("L", (seam + right - start + margin, bottom - top + 2 * margin), 255)
    crop.paste(page.crop((context_start, top, context_end, bottom)), (margin, margin))

    # Preserve the neighboring glyph while removing the shared vertical divider.
    pixels = np.array(page.crop((start, top, right, bottom)).convert("L"))
    next_columns = ink[top:bottom, bar_b + 1:round(bar_b + 0.8 * spacing)].copy()
    gap = max(1, round(0.11 * spacing))
    for staff in staves:
        for y in staff:
            next_columns[y - top - gap:y - top + gap + 1] = 0
    supported = np.count_nonzero(next_columns, axis=1) >= max(2, round(0.16 * spacing))
    keep = cv2.dilate(supported.astype(np.uint8)[:, None], np.ones((max(3, round(1.8 * spacing)), 1), np.uint8)).ravel() > 0
    pixels[~keep, bar_a - start:bar_b - start + 1] = 255
    crop.paste(Image.fromarray(pixels), (seam, margin))
    draw = ImageDraw.Draw(crop)
    for staff in staves:
        for y in staff:
            y = y - top + margin
            draw.line((join - 1, y, seam + bar_b - start + 1, y), fill=0, width=max(1, round(spacing * 0.14)))
    ratio = 32 / spacing
    result = crop.resize((round(crop.width * ratio), round(crop.height * ratio)), Image.Resampling.LANCZOS)
    crop.close()
    return result


def recover_printed_tail(score, page_document, musicxml, recognize_crop):
    parts = list(score.parts)
    if len(parts) != 2:
        return []
    _, regions = _measure_regions(musicxml)
    if not regions:
        return []
    terminal = max(regions.values(), key=lambda item: (item.page, item.local_number))
    rows = _system_rows(musicxml)
    page_rows = [row for (page, _), row in rows.items() if page == terminal.page]
    if page_rows != list(range(len(page_rows))):
        return []
    system = [region for region in regions.values() if (region.page, region.system) == (terminal.page, terminal.system)]
    width = sum(region.width for region in system)
    previous = [part.measure(terminal.global_number) for part in parts]
    if width <= 0 or any(m is None or m is not part.getElementsByClass(stream.Measure)[-1]
                         for part, m in zip(parts, previous)):
        return []

    with Image.open(page_document) as image:
        image.seek(terminal.page - 1)
        staves = match_page_staves(image, 2 * len(page_rows))[-2:]
        if len(staves) != 2:
            return []
        spacing = median(np.diff(staves[0]))
        left, right = _staff_bounds(image, staves[0])
        ink = _ink_mask(_gray_array(image))
        dividers = _printed_dividers(ink, staves, left, right, spacing)
        if len(dividers) != len(system) + 1 or abs(dividers[-1][1] - right) > 0.7 * spacing:
            return []
        boundary = dividers[-2][0]
        scale = (right - left) / width
        measure_left = left + (terminal.x - system[0].x) * scale
        positions = [event.style.absoluteX for measure in previous for event in measure.recurse().notes]
        if (not positions or any(x is None or measure_left + x * scale + spacing / 2 >= boundary for x in positions)
                or boundary <= measure_left + 3 * spacing or right - boundary <= 4 * spacing):
            return []
        crop = _tail_image(image, ink, staves, left, dividers[-2], min(image.width, round(right + spacing)), spacing)
    if crop is None:
        return []
    with crop:
        new_score = recognize_crop(crop)
    fresh = [list(part.getElementsByClass(stream.Measure)) for part in new_score.parts]
    if len(fresh) != len(parts) or any(len(measures) != 1 for measures in fresh):
        return []
    replacements = [deepcopy(measures[0]) for measures in fresh]
    for old, new in zip(previous, replacements):
        duration = Fraction(old.barDuration.quarterLength)
        events = list(new.recurse().notesAndRests)
        if (not events or not any(isinstance(event, note.NotRest) for event in events)
                or new.voices or new.paddingLeft or not _has_complete_timeline(new, duration)):
            return []
    recovered_width = (right - boundary) / scale
    for part, old, new in zip(parts, previous, replacements):
        new.number = old.number + 1
        new.layoutWidth = recovered_width
        old.layoutWidth = terminal.width - recovered_width
        if old.rightBarline is not None and old.rightBarline.type == "final":
            old.rightBarline = None
        for system_layout in list(new.getElementsByClass(layout.SystemLayout)):
            new.remove(system_layout)
        part.insert(old.offset + old.barDuration.quarterLength, new)
    return [f"{previous[0].number + 1}마디: 원본의 세로줄을 확인하고 양손 마지막 마디를 다시 읽어 복구했습니다."]
