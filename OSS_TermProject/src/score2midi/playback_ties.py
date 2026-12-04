"""Realize explicit, contiguous ties one pitch at a time on a playback copy."""

from collections import defaultdict
from copy import deepcopy
from fractions import Fraction

from music21 import chord, harmony, note, stream


def voice_label(event):
    site = event.activeSite
    return site.id if isinstance(site, stream.Voice) else None


def realize_verified_ties(part: stream.Stream, voices=None) -> int:
    by_end, by_start = defaultdict(list), defaultdict(list)
    notes, parents = {}, []
    for event in part.recurse().notes:
        if event.duration.isGrace or isinstance(event, harmony.Harmony):
            continue
        if not isinstance(event, (note.Note, chord.Chord)):
            continue
        members = event.notes if isinstance(event, chord.Chord) else (event,)
        start = Fraction(event.getOffsetInHierarchy(part))
        length = Fraction(event.quarterLength)
        if length <= 0:
            continue
        voice = voice_label(event) if voices is None else voices.get(id(event))
        parents.append((event, event.activeSite, members))
        for member in members:
            key = id(member)
            kind = getattr(member.tie, "type", None)
            notes[key] = length, kind
            by_start[voice, member.pitch.midi, start].append(key)
            by_end[voice, member.pitch.midi, start + length].append(key)

    following, attached = {}, set()
    for position, before in by_end.items():
        after = by_start.get(position, ())
        if len(before) != 1 or len(after) != 1:
            continue
        left, right = before[0], after[0]
        if notes[left][1] in ("start", "continue") and notes[right][1] in ("stop", "continue"):
            following[left] = right
            attached.add(right)

    lengths = {}
    for first in following.keys() - attached:
        total = notes[first][0]
        current = first
        while current in following:
            current = following[current]
            total += notes[current][0]
        lengths[first] = total

    unpaired = 0
    for event, container, members in parents:
        keys = [id(member) for member in members]
        for key, member in zip(keys, members):
            kind = notes[key][1]
            unpaired += bool(kind is not None and (
                (kind in ("stop", "continue") and key not in attached)
                or (kind in ("start", "continue") and key not in following)
            ))
            member.tie = None
        if not any(key in attached or key in lengths for key in keys):
            continue
        if isinstance(event, note.Note):
            if keys[0] in attached:
                container.remove(event)
            else:
                event.quarterLength = lengths[keys[0]]
            continue
        offset = event.getOffsetBySite(container)
        container.remove(event)
        for key, member in zip(keys, members):
            if key not in attached:
                played = deepcopy(member)
                played.quarterLength = lengths.get(key, notes[key][0])
                if played.volume.velocity is None:
                    played.volume.velocity = event.volume.velocity
                container.insert(offset, played)
    return unpaired
