"""Read recovered notehead positions using the notation on their staff."""

from bisect import bisect_right
from collections import defaultdict
from collections.abc import Callable
from copy import copy
from statistics import median

from music21 import chord, clef, harmony, key, note, pitch, stream


def _staff_changes(measure: stream.Measure, kind):
    changes = []
    initial = measure.getContextByClass(kind)
    part = measure.getContextByClass(stream.Part)
    if part is not None:
        # A courtesy clef at the end of the previous measure can share this
        # measure's onset, where context lookup may still return the old clef.
        previous = []
        for bar in part.getElementsByClass(stream.Measure):
            if bar is measure:
                break
            previous.extend(bar.getElementsByClass(kind))
        if previous:
            initial = previous[-1]
    bar_end = measure.barDuration.quarterLength - measure.paddingLeft - measure.paddingRight
    for item in measure.getElementsByClass(kind):
        offset = item.getOffsetBySite(measure)
        if offset == 0:
            initial = item
        elif offset < bar_end:
            if item.style.absoluteX is None:
                return None
            changes.append((float(item.style.absoluteX), item))
    return [(-float("inf"), initial), *sorted(changes, key=lambda item: item[0])]


def recovered_pitch_reader(
    measure: stream.Measure,
    staff: tuple[int, int, int, int, int],
    left: float,
    scale: float,
) -> Callable[[float, float], pitch.Pitch | None] | None:
    clefs = _staff_changes(measure, clef.Clef)
    keys = _staff_changes(measure, key.KeySignature)
    if clefs is None or keys is None or scale <= 0:
        return None
    clef_starts, _ = zip(*clefs)
    key_starts, _ = zip(*keys)
    spacing = median(b - a for a, b in zip(staff, staff[1:]))
    if spacing <= 0:
        return None

    accidentals: dict[int, list[tuple[float, pitch.Accidental]]] = defaultdict(list)
    for event in measure.recurse().notes:
        if isinstance(event, harmony.Harmony):
            continue
        members = event.notes if isinstance(event, chord.Chord) else (event,)
        for member in members:
            if not isinstance(member, note.Note):
                continue
            accidental = member.pitch.accidental
            x = member.style.absoluteX
            if x is None:
                x = event.style.absoluteX
            if x is not None and accidental is not None and accidental.displayStatus is True:
                accidentals[member.pitch.diatonicNoteNum].append((float(x), accidental))

    def read(x: float, y: float) -> pitch.Pitch | None:
        local_x = (x - left) / scale
        active_clef = clefs[bisect_right(clef_starts, local_x) - 1][1]
        if not isinstance(active_clef, clef.PitchClef) or active_clef.lowestLine is None:
            return None
        diatonic = active_clef.lowestLine + round(2 * (staff[-1] - y) / spacing)
        octave, step = divmod(diatonic - 1, 7)
        result = pitch.Pitch("CDEFGAB"[step])
        result.octave = octave
        key_x, signature = keys[bisect_right(key_starts, local_x) - 1]
        printed = max(
            (item for item in accidentals[diatonic] if key_x <= item[0] < local_x),
            key=lambda item: item[0], default=None,
        )
        accidental = printed[1] if printed else (
            signature.accidentalByStep(result.step) if signature is not None else None
        )
        if accidental is not None:
            result.accidental = copy(accidental)
            result.accidental.displayStatus = None
        return result if 0 <= result.ps <= 127 else None

    return read
