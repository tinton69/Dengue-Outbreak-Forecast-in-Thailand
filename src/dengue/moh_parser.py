"""Parse the Ministry of Public Health 'cases by province and month' RTF tables.

Every table row is one RTF paragraph whose cells are separated by \\tab:
name, total cases, total deaths, then (cases, deaths) for January..December.
"""
import re

_CONTROL = re.compile(r"\\[a-z]+-?\d* ?")
CELLS = 27  # name + 13 (cases, deaths) pairs


def rows(text: str):
    """Yield (name, total, [12 monthly case counts]) for each data row."""
    text = text.replace("\r", "").replace("\n", "")
    for paragraph in re.split(r"\\pard(?![a-z])", text):
        cells = [_CONTROL.sub("", c).replace("{", "").replace("}", "").strip()
                 for c in re.split(r"\\tab(?![a-z])", paragraph)]
        cells = [c for c in cells if c]
        # Data rows end in 26 whole numbers; headers never do.
        if len(cells) < CELLS or not all(c.isdigit() for c in cells[-26:]):
            continue
        name = " ".join(cells[:-26])
        numbers = [int(c) for c in cells[-26:]]
        yield name, numbers[0], numbers[2::2]
