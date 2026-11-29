"""Check the pitch of recognized single notes against the original staff image."""

from collections import defaultdict
from pathlib import Path
from statistics import median
from xml.etree.ElementTree import ParseError

from music21 import chord, harmony, note, stream
from PIL import Image, ImageSequence

from score2midi.beam_image import (
    _gray_array,
    _ink_mask,
    _notehead_candidates,
    _remove_staff_lines,
    match_page_staves,
)
from score2midi.beam_layout import _measure_regions, _staff_bounds
from score2midi.navigation_vision import _system_rows
from score2midi.pitch_recognition import recovered_pitch_reader


def _verify_measure(measure, staff, left, scale, heads) -> int:
    if len(measure.voices) > 1:
        return 0
    read_pitch = recovered_pitch_reader(measure, staff, left, scale)
    if read_pitch is None:
        return 0

    spacing = median(b - a for a, b in zip(staff, staff[1:]))
    positions = []
    for event in measure.recurse().notes:
        if isinstance(event, harmony.Harmony):
            continue
        members = event.notes if isinstance(event, chord.Chord) else (event,)
        for member in members:
            x = member.style.absoluteX
            if x is None:
                x = event.style.absoluteX
            if x is not None:
                positions.append((left + float(x) * scale + spacing / 2, event))

    matches = defaultdict(list)
    for x, y, confidence in heads:
        if confidence < 0.52:
            continue
        nearby = [
            event for expected_x, event in positions
            if abs(x - expected_x) <= spacing * 0.65
        ]
        if len(nearby) != 1 or not isinstance(nearby[0], note.Note):
            continue
        matches[id(nearby[0])].append((x, y, confidence))

    anchors = 0
    corrections = []
    for expected_x, event in positions:
        if not isinstance(event, note.Note) or event.duration.isGrace:
            continue
        # The detector uses a filled-notehead template.
        if event.duration.type not in {"quarter", "eighth", "16th", "32nd", "64th", "128th"}:
            continue
        heads_at_note = matches.get(id(event), ())
        if len(heads_at_note) != 1:
            continue
        x, y, confidence = heads_at_note[0]
        half_steps = 2 * (staff[-1] - y) / spacing
        if abs(half_steps - round(half_steps)) > 0.25:
            continue
        visual = read_pitch(x, y)
        if visual is None:
            continue
        difference = abs(visual.diatonicNoteNum - event.pitch.diatonicNoteNum)
        if difference == 0 and confidence >= 0.60:
            anchors += 1
        elif (
            difference == 1 and confidence >= 0.67
            and abs(x - expected_x) <= spacing * 0.45
            and event.tie is None
            and not (event.pitch.accidental and event.pitch.accidental.displayStatus is True)
        ):
            corrections.append((event, visual))

    # Check local registration before acting on a disagreement.
    if anchors < max(2, 2 * len(corrections)):
        return 0
    for event, visual in corrections:
        event.pitch = visual
    return len(corrections)


def verify_recognized_pitches(
    score: stream.Score, page_document: Path, musicxml: Path,
) -> list[str]:
    if not score.parts:
        return []
    try:
        _, regions = _measure_regions(musicxml)
        rows = _system_rows(musicxml)
        document = Image.open(page_document)
    except (OSError, ValueError, ParseError, StopIteration):
        return []

    by_page = defaultdict(lambda: defaultdict(list))
    for region in regions.values():
        row = rows.get((region.page, region.system), region.system)
        by_page[region.page][row].append(region)

    corrected: dict[int, int] = defaultdict(int)
    part_count = len(score.parts)
    with document:
        for page_number, page in enumerate(ImageSequence.Iterator(document), 1):
            page_rows = by_page.get(page_number)
            if not page_rows:
                continue
            expected_count = len(page_rows) * part_count
            staves = match_page_staves(page, expected_count)
            if not staves:
                continue

            ink = _ink_mask(_gray_array(page))
            for row_index, (_, line) in enumerate(sorted(page_rows.items())):
                if len({region.system for region in line}) != 1:
                    continue
                system_left = min(region.x for region in line)
                system_width = sum(region.width for region in line)
                if system_width <= 0:
                    continue

                for part_index, part in enumerate(score.parts):
                    staff = staves[row_index * part_count + part_index]
                    spacing = median(b - a for a, b in zip(staff, staff[1:]))
                    try:
                        left, right = _staff_bounds(page, staff)
                    except ValueError:
                        continue
                    if right <= left:
                        continue
                    scale = (right - left) / system_width
                    top = max(0, round(staff[0] - 4 * spacing))
                    bottom = min(page.height, round(staff[-1] + 4 * spacing))
                    local_staff = tuple(y - top for y in staff)
                    crop = ink[top:bottom, left:right + 1]
                    if crop.shape[1] < 3 * spacing:
                        continue
                    heads = [
                        (x + left, y + top, confidence)
                        for x, y, confidence in _notehead_candidates(
                            _remove_staff_lines(crop, local_staff, spacing), local_staff, spacing
                        )
                    ]
                    for region in line:
                        measure = part.measure(region.global_number)
                        if measure is None or region.width <= 0:
                            continue
                        start = left + (region.x - system_left) * scale
                        end = start + region.width * scale
                        covered = [head for head in heads if start <= head[0] < end]
                        corrected[region.global_number] += _verify_measure(
                            measure, staff, start, scale, covered
                        )

    return [
        f"{measure}마디: 원본 오선 위치를 대조해 음높이 {count}개를 보정했습니다."
        for measure, count in sorted(corrected.items()) if count
    ]
