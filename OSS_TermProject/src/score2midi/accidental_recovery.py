"""Recover accidentals attached to a divider that confuses the first beat."""

from collections import defaultdict
from copy import deepcopy
from io import BytesIO
from statistics import median

import cv2
import numpy as np
from music21 import clef, note, pitch
from PIL import Image, ImageDraw, ImageFont, ImageSequence

from score2midi.beam_image import _gray_array, _ink_mask, match_page_staves
from score2midi.beam_layout import _measure_regions, _staff_bounds
from score2midi.beam_recovery import _has_complete_timeline
from score2midi.grace_recovery import _music_fonts
from score2midi.navigation_vision import _system_rows
from score2midi.tail_recovery import _printed_dividers, _tail_image


def _accidental_at(ink, staff, x, y, fonts):
    spacing = median(np.diff(staff))
    xa, xb = max(0, round(x - 3 * spacing)), min(ink.shape[1], round(x - 0.42 * spacing))
    ya, yb = max(0, round(y - 3 * spacing)), min(ink.shape[0], round(y + 2 * spacing))
    strip = ink[ya:yb]
    strip = cv2.subtract(strip, cv2.morphologyEx(strip, cv2.MORPH_OPEN, np.ones((1, round(4 * spacing)), np.uint8)))[:, xa:xb]
    matches = []
    for data in fonts:
        for scale in (0.83, 0.95, 1.05):
            font = ImageFont.truetype(BytesIO(data), round(4 * spacing * scale))
            for kind, glyph in (("flat", "\ue260"), ("natural", "\ue261"), ("sharp", "\ue262")):
                left, top, right, bottom = font.getbbox(glyph, anchor="ls")
                stamp = Image.new("L", (right - left + 6, bottom - top + 6))
                ImageDraw.Draw(stamp).text((3 - left, 3 - top), glyph, font=font, anchor="ls", fill=255)
                mask = _ink_mask(255 - np.asarray(stamp))
                if any(a < b for a, b in zip(strip.shape, mask.shape)):
                    continue
                response = cv2.matchTemplate(strip, mask, cv2.TM_CCOEFF_NORMED)
                y0 = max(0, round(y - ya - 3 + top - 0.20 * spacing))
                y1 = min(response.shape[0], round(y - ya - 3 + top + 0.20 * spacing) + 1)
                if y1 > y0:
                    matches.append((float(response[y0:y1].max()), kind))
    if not matches:
        return None
    best, kind = max(matches)
    rival = max((confidence for confidence, other in matches if other != kind), default=0)
    return kind if best >= 0.66 and best - rival >= 0.10 else None


def _replacement(old, new, image, staff, fonts):
    shown = list(new.notesAndRests)
    old_notes = list(old.notes)
    if (new.voices or not _has_complete_timeline(new, old.barDuration.quarterLength)
            or len(shown) <= len(old_notes) or any(not isinstance(event, note.Note) for event in shown)
            or any(event.style.absoluteX is None or event.tie or event.duration.isGrace for event in shown)
            or [n.pitch.diatonicNoteNum for n in old_notes] != [n.pitch.diatonicNoteNum for n in shown[:len(old_notes)]]):
        return []
    original_clef = old.getContextByClass(clef.PitchClef)
    if original_clef is None or original_clef.lowestLine is None:
        return []
    spacing = median(np.diff(staff))
    staff_left, _ = _staff_bounds(image, staff)
    first = shown[0]
    x = staff_left + first.style.absoluteX * spacing / 10 + spacing / 2
    y = staff[-1] - (first.pitch.diatonicNoteNum - original_clef.lowestLine) * spacing / 2
    sign = _accidental_at(_ink_mask(_gray_array(image)), staff, x, y, fonts)
    if sign not in ("sharp", "flat"):
        return []

    shift = old_notes[0].style.absoluteX - first.style.absoluteX
    active = True
    result = []
    for event in shown:
        copied = deepcopy(event)
        if event.pitch.diatonicNoteNum == first.pitch.diatonicNoteNum:
            existing = event.pitch.accidental
            if event is not first and existing is not None and existing.displayStatus is True:
                active = False
            if active:
                copied.pitch.accidental = pitch.Accidental(sign)
                copied.pitch.accidental.displayStatus = event is first
        copied.style.absoluteX += shift
        result.append((event.offset, copied))
    for old_note, (_, replacement) in zip(old_notes, result):
        explicit = old_note.pitch.accidental
        if abs(old_note.style.absoluteX - replacement.style.absoluteX) > 8 or (
            explicit is not None and explicit.displayStatus is True and old_note.pitch.midi != replacement.pitch.midi
        ):
            return []
    return result


def recover_barline_accidentals(score, page_document, musicxml, audiveris, recognize_crop):
    if len(score.parts) != 2:
        return []
    _, regions = _measure_regions(musicxml)
    rows = _system_rows(musicxml)
    systems, pending = defaultdict(list), defaultdict(list)
    for region in regions.values():
        systems[region.page, region.system].append(region)
    for system in systems.values():
        for index, region in enumerate(system[1:], 1):
            measures = [part.measure(region.global_number) for part in score.parts]
            if all(measure is not None and not measure.voices and len(measure.notes) >= 2
                   and measure.notes[0].offset > 0 and all(isinstance(n, note.Note) and n.style.absoluteX is not None and not n.tie
                                                          for n in measure.notes) for measure in measures):
                pending[region.page].append((region, index, system, measures))
    if not pending or not (fonts := _music_fonts(audiveris)):
        return []

    warnings = []
    with Image.open(page_document) as document:
        for number, page in enumerate(ImageSequence.Iterator(document), 1):
            if not pending[number]:
                continue
            row_count = 1 + max(row for (index, _), row in rows.items() if index == number)
            staves = match_page_staves(page, 2 * row_count)
            if not staves:
                continue
            ink = _ink_mask(_gray_array(page))
            for region, index, system, measures in pending[number]:
                row = rows[number, region.system]
                pair = staves[row * 2:row * 2 + 2]
                left, right = _staff_bounds(page, pair[0])
                spacing = median(np.diff(pair[0]))
                dividers = _printed_dividers(ink, pair, left, right, spacing)
                if len(dividers) != len(system) or any(measure.notes[0].style.absoluteX > 14 for measure in measures):
                    continue
                end = round(dividers[index][1] + spacing)
                crop = _tail_image(page, ink, pair, left, dividers[index - 1], min(end, page.width), spacing)
                if crop is None:
                    continue
                with crop:
                    source = recognize_crop(crop)
                    staffs = match_page_staves(crop, 2)
                    parts = [list(part.getElementsByClass("Measure")) for part in source.parts]
                    if len(staffs) != 2 or len(parts) != 2 or any(len(part) != 1 for part in parts):
                        continue
                    recovered = [_replacement(old, new[0], crop, staff, fonts)
                                 for old, new, staff in zip(measures, parts, staffs)]
                if not all(recovered):
                    continue
                for measure, events in zip(measures, recovered):
                    for event in list(measure.notesAndRests):
                        measure.remove(event)
                    for onset, event in events:
                        measure.insert(onset, event)
                warnings.append(f"{region.global_number}마디: 세로줄과 겹친 임시표를 확인해 양손의 음과 시작 박자를 복구했습니다.")
    return warnings
