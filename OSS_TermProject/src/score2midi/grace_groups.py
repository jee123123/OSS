"""Locate small noteheads joined by two printed beams."""

import numpy as np

from score2midi.beam_image import _stem_components
from score2midi.beam_prefix import _StemNote, _connected_beams


def _small_head(ink, staff, spacing, stem):
    x, y, width, height, _ = stem
    if width > 0.20 * spacing or not 1.35 * spacing <= height <= 4 * spacing:
        return None
    stem_x = x + (width - 1) / 2
    matches = []
    for direction, edge, tip in ((1, y, y + height - 1), (-1, y + height - 1, y)):
        head_x = round(stem_x + direction * spacing * 0.29)
        steps = round((edge + direction * spacing * 0.12 - staff[-1]) / (spacing / 2))
        head_y = round(staff[-1] + steps * spacing / 2)
        half_x, half_y = round(0.62 * spacing), round(0.32 * spacing)
        left, top = head_x - half_x, head_y - half_y
        if left < 0 or top < 0 or head_x + half_x >= ink.shape[1] or head_y + half_y >= ink.shape[0]:
            continue
        yy, xx = np.ogrid[-half_y:half_y + 1, -half_x:half_x + 1]
        pixels = ink[top:head_y + half_y + 1, left:head_x + half_x + 1] > 0
        body = (xx / (spacing * 0.34)) ** 2 + (yy / (spacing * 0.23)) ** 2 <= 1
        body = body & (abs(xx + head_x - stem_x) > spacing * 0.095)
        extension = (0.41 * spacing <= direction * xx) & (abs(yy) < 0.21 * spacing)
        for line in staff:
            outside = abs(yy + head_y - line) > spacing * 0.08
            body &= outside
            extension &= outside
        if not body.any() or not extension.any():
            continue
        if np.mean(pixels[extension]) > 0.21:
            continue
        support = np.mean(pixels[body])
        if support >= 0.64:
            matches.append((support, _StemNote(head_x, head_y, stem_x, tip, direction)))
    if len(matches) != 1:
        return None
    return matches[0][1]


def find_double_beamed_graces(raw, clean, staff, spacing):
    heads = sorted(
        (head for stem in _stem_components(raw, spacing)
         if (head := _small_head(clean, staff, spacing, stem)) is not None),
        key=lambda item: item.x,
    )
    groups = []
    current = []
    for first, second in zip(heads, heads[1:]):
        distance = second.x - first.x
        if 0.75 * spacing <= distance <= 1.7 * spacing and _connected_beams(clean, first, second, spacing) == 2:
            if not current:
                current.append(first)
            current.append(second)
        elif current:
            groups.append(current)
            current = []
    if current:
        groups.append(current)
    return [group for group in groups if 2 <= len(group) <= 4]
