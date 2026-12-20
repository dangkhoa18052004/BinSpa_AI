"""Locked P0/P1 window geometry. Uses only the decoded image width/height; never annotations or scores."""
from scripts.skin_multicondition_v1.recall_recovery import tile_windows

DETAIL = 768
OVERLAP = .25
STRIDE = 576  # round(768*(1-.25))
P0_TILE = 1920


def axis_origins(length, size=DETAIL, stride=STRIDE):
    """L<=size: origin 0 extent L. Else 0,stride,...<=L-size plus L-size when missing."""
    if length <= size:
        return [(0, length)]
    starts = list(range(0, length-size+1, stride))
    if starts[-1] != length-size:
        starts.append(length-size)
    return [(s, s+size) for s in starts]


def p0_windows(w, h):
    """Exactly the pilot profile ordering: full image first, then tile1920 (y then x), unchanged."""
    return [(0, 0, w, h)]+tile_windows(w, h, P0_TILE)


def detail_windows(w, h):
    """Cartesian grid768, y then x, no padding."""
    return [(x0, y0, x1, y1) for y0, y1 in axis_origins(h) for x0, x1 in axis_origins(w)]


def p1_windows(w, h):
    """P0 list untouched, then grid768 appended; drop exact duplicates inside the addition and against P0."""
    base = p0_windows(w, h)
    seen = set(base)
    extra = []
    dropped = []
    for win in detail_windows(w, h):
        if win in seen:
            dropped.append(win)
            continue
        seen.add(win)
        extra.append(win)
    return base, extra, dropped


def coverage_ok(windows, w, h):
    """Every pixel of the image is inside at least one window (checked per axis on the Cartesian grid)."""
    xs = sorted({(a, c) for a, _, c, _ in windows})
    ys = sorted({(b, d) for _, b, _, d in windows})
    def covered(spans, length):
        reach = 0
        for s, e in spans:
            if s > reach:
                return False
            reach = max(reach, e)
        return reach >= length
    return covered(xs, w) and covered(ys, h)
