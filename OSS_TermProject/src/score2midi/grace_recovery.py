"""Find missed slashed and double-beamed grace notes beside recognized notes."""

from collections import defaultdict
from io import BytesIO
from pathlib import Path
from shutil import which
from statistics import median
from typing import NamedTuple
from zipfile import BadZipFile, ZipFile

import cv2
import numpy as np
from music21 import chord, harmony, note, stream
from PIL import Image, ImageDraw, ImageFont, ImageSequence

from score2midi.beam_image import _gray_array, _ink_mask, _stem_components, match_page_staves
from score2midi.beam_layout import _measure_regions, _staff_bounds
from score2midi.beam_prefix import _filled_head
from score2midi.grace_groups import find_double_beamed_graces
from score2midi.navigation_vision import _system_rows
from score2midi.pitch_recognition import recovered_pitch_reader


class _Template(NamedTuple):
    ink: np.ndarray
    head_x: float
    head_y: int
    slash_ink: np.ndarray


def _music_fonts(audiveris: str) -> list[bytes]:
    launcher = Path(which(audiveris) or audiveris).resolve()
    for directory in (
        launcher.parent / "app", launcher.parent,
        launcher.parent.parent / "app", launcher.parent.parent / "lib",
    ):
        for archive in directory.glob("audiveris*.jar"):
            try:
                with ZipFile(archive) as jar:
                    members = set(jar.namelist())
                    fonts = [
                        jar.read(name) for name in ("res/Bravura.otf", "res/Leland.otf", "res/FinaleJazz.otf")
                        if name in members
                    ]
                if fonts:
                    return fonts
            except (OSError, BadZipFile):
                continue
    return []


def _templates(fonts: list[bytes], spacing: float) -> list[_Template]:
    templates = []
    padding = max(2, round(spacing * 0.14))
    for data in fonts:
        for size in (0.72, 0.84, 1.0, 1.15):
            font = ImageFont.truetype(BytesIO(data), max(12, round(4 * spacing * size)))
            for symbol, plain in (("\ue560", "\ue562"), ("\ue561", "\ue563")):
                left, top, right, bottom = font.getbbox(symbol, anchor="ls")
                canvas = Image.new("L", (right - left + 2 * padding, bottom - top + 2 * padding))
                head_y = padding - top
                ImageDraw.Draw(canvas).text((padding - left, head_y), symbol, font=font, fill=255, anchor="ls")
                ink = _ink_mask(255 - np.asarray(canvas))
                band = ink[max(0, head_y - padding):head_y + padding + 1]
                _, columns = np.nonzero(band)
                canvas.paste(0, (0, 0, *canvas.size))
                ImageDraw.Draw(canvas).text((padding - left, head_y), plain, font=font, fill=255, anchor="ls")
                plain_ink = _ink_mask(255 - np.asarray(canvas))
                slash_ink = (ink > 0) & (cv2.dilate(plain_ink, np.ones((3, 3), np.uint8)) == 0)
                if len(columns) and slash_ink.any():
                    templates.append(_Template(ink, float(np.median(columns)), head_y, slash_ink))
    return templates


def _find_grace(ink, staff, spacing, templates) -> tuple[float, int] | None:
    matches = []
    for template in templates:
        if any(available < needed for available, needed in zip(ink.shape, template.ink.shape)):
            continue
        similarity = cv2.matchTemplate(ink, template.ink, cv2.TM_CCOEFF_NORMED)
        for y, x in np.argwhere(similarity >= 0.70):
            head_y = int(y) + template.head_y
            step = 2 * (staff[-1] - head_y) / spacing
            height, width = template.ink.shape
            patch = ink[y:y + height, x:x + width]
            if abs(step - round(step)) <= 0.28 and np.mean(patch[template.slash_ink] > 0) >= 0.42:
                matches.append((float(similarity[y, x]), x + template.head_x, head_y))

    if not matches:
        return None
    confidence, x, y = max(matches)
    if any(score >= confidence - 0.08 and abs(other_x - x) >= spacing * 0.6
           for score, other_x, _ in matches):
        return None
    return x, y


def _note_x(event) -> float | None:
    positions = [event.style.absoluteX]
    if isinstance(event, chord.Chord):
        positions.extend(member.style.absoluteX for member in event.notes)
    return min((float(value) for value in positions if value is not None), default=None)


def _recover_measure(measure, ink, staff, left, right, scale, templates) -> int:
    read_pitch = recovered_pitch_reader(measure, staff, left, scale)
    if read_pitch is None:
        return 0

    spacing = median(np.diff(staff))
    containers = [measure, *measure.voices]
    graces = {
        (id(container), event.getOffsetBySite(container))
        for container in containers for event in container.notes if event.duration.isGrace
    }
    anchors = [
        (left + x * scale + spacing / 2, event, container)
        for container in containers for event in container.notesAndRests
        if not isinstance(event, harmony.Harmony) and (x := _note_x(event)) is not None
    ]
    anchors.sort(key=lambda item: item[0])
    recovered = 0
    previous = left - spacing
    for index, (x, event, container) in enumerate(anchors):
        start = max(0, round(left), round(x - spacing * 4.2), round(previous + spacing * 0.65))
        end = min(round(right), round(x - spacing * 0.32), ink.shape[1])
        following = anchors[index + 1][0] if index + 1 < len(anchors) else float("inf")
        ambiguous = min(x - previous, following - x) < 0.60 * spacing
        previous = x
        offset = event.getOffsetBySite(container)
        site = id(container), offset
        if ambiguous or not isinstance(event, (note.Note, chord.Chord)) or site in graces or end <= start:
            continue
        found = _find_grace(ink[:, start:end], staff, spacing, templates)
        if found is None:
            continue
        head_x, head_y = start + found[0], found[1]
        pitch = read_pitch(head_x, head_y)
        if pitch is None:
            continue
        grace = note.Note(pitch, type="eighth").getGrace()
        grace.style.absoluteX = round((head_x - left - spacing * 0.35) / scale)
        container.insert(offset, grace)
        graces.add(site)
        recovered += 1
    return recovered


def _recover_group(measure, group, raw, clean, staff, left, scale, spacing) -> int:
    read_pitch = recovered_pitch_reader(measure, staff, left, scale)
    if read_pitch is None:
        return 0
    pitched = [
        (left + x * scale + spacing / 2, event, container)
        for container in [measure, *measure.voices]
        for event in container.notes
        if isinstance(event, (note.Note, chord.Chord)) and not isinstance(event, harmony.Harmony)
        and not event.duration.isGrace and (x := _note_x(event)) is not None
    ]
    first_x, last_x = group[0].x, group[-1].x
    nearby = [item for item in pitched if 0.25 * spacing <= item[0] - last_x <= 2.4 * spacing]
    if len(nearby) != 1:
        # A missed group can also displace the recognized first note's horizontal position.
        if not pitched or measure.voices:
            return 0
        earliest = min(pitched, key=lambda item: item[1].getOffsetBySite(item[2]))
        x, principal, container = earliest
        if not isinstance(principal, note.Note) or principal.offset != 0 or not first_x - spacing <= x <= last_x:
            return 0
        start, stop = round(last_x + 0.22 * spacing), round(last_x + 2.7 * spacing)
        detected = [
            head for stem in _stem_components(raw[:, start:stop], spacing)
            if (head := _filled_head(clean[:, start:stop], staff, spacing, stem)) is not None
        ]
        if len(detected) != 1:
            return 0
        head = detected[0]
        following = read_pitch(start + head.x, head.y)
        if following is None or following.diatonicNoteNum != principal.pitch.diatonicNoteNum:
            return 0
    else:
        _, principal, container = nearby[0]
        if any(first_x - 0.15 * spacing <= x <= last_x and event is not principal for x, event, _ in pitched):
            return 0

    onset = principal.getOffsetBySite(container)
    if any(event.duration.isGrace and event.getOffsetBySite(container) == onset for event in container.notes):
        return 0
    pitches = [read_pitch(head.x, head.y) for head in group]
    if any(value is None for value in pitches):
        return 0
    for index, (head, value) in enumerate(zip(group, pitches)):
        grace = note.Note(value, type="16th").getGrace()
        grace.duration.slash = False
        grace.style.absoluteX = round((head.x - left - spacing * 0.30) / scale)
        role = "start" if index == 0 else "stop" if index + 1 == len(group) else "continue"
        grace.beams.append(role)
        grace.beams.append(role)
        container.insert(onset, grace)
    return len(group)


def recover_slashed_graces(
    score: stream.Score, page_document: Path, musicxml: Path, audiveris: str,
) -> list[str]:
    fonts = _music_fonts(audiveris)
    part_count = len(score.parts)
    if not fonts or not part_count:
        return []

    _, regions = _measure_regions(musicxml)
    rows = _system_rows(musicxml)
    by_page = defaultdict(lambda: defaultdict(list))
    for region in regions.values():
        row = rows.get((region.page, region.system), region.system)
        by_page[region.page][row].append(region)

    counts = defaultdict(int)
    templates_by_spacing = {}
    with Image.open(page_document) as document:
        for page_number, image in enumerate(ImageSequence.Iterator(document), 1):
            page_rows = by_page.get(page_number)
            if not page_rows:
                continue
            staves = match_page_staves(image, len(page_rows) * part_count)
            if not staves:
                continue
            ink = _ink_mask(_gray_array(image))
            for row_index, (_, line) in enumerate(sorted(page_rows.items())):
                system_width = sum(region.width for region in line)
                if system_width <= 0 or len({region.system for region in line}) != 1:
                    continue
                system_left = min(region.x for region in line)
                for index, part in enumerate(score.parts):
                    staff = staves[row_index * part_count + index]
                    spacing = median(np.diff(staff))
                    if spacing < 8:
                        continue
                    try:
                        left, right = _staff_bounds(image, staff)
                    except ValueError:
                        continue
                    scale = (right - left) / system_width
                    top = max(0, round(staff[0] - 4 * spacing))
                    bottom = min(image.height, round(staff[-1] + 3.5 * spacing))
                    raw = ink[top:bottom]
                    rules = cv2.morphologyEx(raw, cv2.MORPH_OPEN, np.ones((1, round(5 * spacing)), np.uint8))
                    strip = cv2.subtract(raw, rules)
                    local_staff = tuple(y - top for y in staff)
                    groups = find_double_beamed_graces(raw, strip, local_staff, spacing)
                    if spacing not in templates_by_spacing:
                        templates_by_spacing[spacing] = _templates(fonts, spacing)
                    for region in line:
                        measure = part.measure(region.global_number)
                        if measure is None or region.width <= 0:
                            continue
                        start = left + (region.x - system_left) * scale
                        end = start + region.width * scale
                        for group in groups:
                            if start <= group[0].x <= group[-1].x < end:
                                counts[region.global_number] += _recover_group(
                                    measure, group, raw, strip, local_staff, start, scale, spacing,
                                )
                        counts[region.global_number] += _recover_measure(
                            measure, strip, local_staff, start, end,
                            scale, templates_by_spacing[spacing],
                        )

    return [
        f"{measure}마디: 원본 악보에서 짧은 앞꾸밈음 {count}개를 복구했습니다."
        for measure, count in sorted(counts.items()) if count
    ]
