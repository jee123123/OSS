"""Verify printed quarter rests before changing an otherwise full measure."""

from collections import defaultdict
from io import BytesIO
from statistics import median

import cv2
import numpy as np
from music21 import note
from PIL import Image, ImageDraw, ImageFont, ImageSequence

from score2midi.beam_image import _gray_array, _ink_mask, match_page_staves
from score2midi.beam_layout import _measure_regions, _staff_bounds
from score2midi.beam_recovery import _has_complete_timeline
from score2midi.grace_recovery import _music_fonts
from score2midi.navigation_vision import _system_rows


def _quarter_rest_at(ink, staff, x, fonts):
    spacing = median(np.diff(staff))
    y = staff[2]
    top, left = max(0, round(y - 2.8 * spacing)), max(0, round(x - 1.6 * spacing))
    strip = ink[top:round(y + 2.8 * spacing)]
    strip = cv2.subtract(strip, cv2.morphologyEx(strip, cv2.MORPH_OPEN, np.ones((1, round(4 * spacing)), np.uint8)))
    strip = strip[:, left:round(x + 1.6 * spacing)]
    for data in fonts:
        font = ImageFont.truetype(BytesIO(data), round(4 * spacing))
        a, b, c, d = font.getbbox("\ue4e5", anchor="ls")
        stamp = Image.new("L", (c - a + 6, d - b + 6))
        ImageDraw.Draw(stamp).text((3 - a, 3 - b), "\ue4e5", font=font, anchor="ls", fill=255)
        mask = _ink_mask(255 - np.asarray(stamp))
        if any(actual < expected for actual, expected in zip(strip.shape, mask.shape)):
            continue
        _, confidence, _, (qx, qy) = cv2.minMaxLoc(cv2.matchTemplate(strip, mask, cv2.TM_CCOEFF_NORMED))
        if (confidence >= 0.79 and abs(top + qy + 3 - b - y) <= spacing * 0.2
                and abs(left + qx + mask.shape[1] / 2 - x) <= spacing * 0.35):
            return True
    return False


def verify_trailing_quarter_rests(primary, candidate, page_document, musicxml, audiveris):
    if len(primary.parts) != len(candidate.parts) or len(candidate.parts) != 2:
        return set()
    _, regions = _measure_regions(musicxml)
    rows = _system_rows(musicxml)
    systems, pending = defaultdict(list), defaultdict(list)
    for region in regions.values():
        systems[region.page, region.system].append(region)
        confirmed = []
        for old_part, new_part in zip(primary.parts, candidate.parts):
            old, new = (part.measure(region.global_number) for part in (old_part, new_part))
            if old is None or new is None or old.voices or new.voices or old.paddingRight or new.paddingRight:
                break
            rests = list(new.getElementsByClass(note.Rest))
            if (old.getElementsByClass(note.Rest) or len(rests) != 1 or rests[0].style.absoluteX is None
                    or rests[0].quarterLength != 1 or rests[0].offset + 1 != new.barDuration.quarterLength
                    or not _has_complete_timeline(new, old.barDuration.quarterLength)):
                break
            old_notes, new_notes = list(old.notes), list(new.notes)
            if not (len(old_notes) == len(new_notes) >= 2 and all(
                isinstance(a, note.Note) and isinstance(b, note.Note) and a.pitch.midi == b.pitch.midi
                and a.style.absoluteX is not None and b.style.absoluteX is not None
                and abs(a.style.absoluteX - b.style.absoluteX) <= 8 and not a.tie and not b.tie
                and not a.duration.tuplets and not b.duration.tuplets
                for a, b in zip(old_notes, new_notes)
            )):
                break
            if not any(a.quarterLength == 1 and b.quarterLength == 0.5 and 1 in b.beams.getNumbers()
                       for a, b in zip(old_notes, new_notes)):
                break
            confirmed.append(rests[0].style.absoluteX)
        if len(confirmed) == 2 and abs(confirmed[1] - confirmed[0]) <= 8:
            pending[region.page].append((region, confirmed))
    if not pending or not (fonts := _music_fonts(audiveris)):
        return set()

    verified = set()
    with Image.open(page_document) as document:
        for page, image in enumerate(ImageSequence.Iterator(document), 1):
            if not pending[page]:
                continue
            page_systems = [system for number, system in systems if page == number]
            if [rows.get((page, system), system) for system in page_systems] != list(range(len(page_systems))):
                continue
            staves = match_page_staves(image, 2 * len(page_systems))
            if not staves:
                continue
            ink = _ink_mask(_gray_array(image))
            for region, positions in pending[page]:
                system = systems[page, region.system]
                width = sum(item.width for item in system)
                if width <= 0:
                    continue
                matched = 0
                for staff, position in zip(staves[2 * region.system:2 * region.system + 2], positions):
                    left, right = _staff_bounds(image, staff)
                    scale = (right - left) / width
                    x = left + (region.x - system[0].x + position) * scale + median(np.diff(staff)) / 2
                    matched += _quarter_rest_at(ink, staff, x, fonts)
                if matched == 2:
                    verified.add(region.global_number)
    return verified
