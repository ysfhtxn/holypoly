"""Blind raw-sample evidence. All intervals are absolute and half-open."""

import numpy as np


def points(ms, fs):
    """Convert milliseconds to samples at the recorded sampling frequency."""
    return round(ms * fs / 1000)


def merge(spans):
    """Take the union without counting overlap twice."""
    result = []
    for start, end in sorted(spans):
        if end <= start:
            raise ValueError("invalid span")
        if result and result[-1][1] >= start:
            result[-1][1] = max(result[-1][1], int(end))
        else:
            result.append([int(start), int(end)])
    return result


def robust(signal):
    """Return median pA, scaled median absolute deviation and half-window drift."""
    mid = signal.shape[-1] // 2
    level = np.median(signal, axis=-1)
    mad = 1.4826 * np.median(np.abs(signal - np.expand_dims(level, -1)), axis=-1)
    drift = abs(
        np.median(signal[..., :mid], axis=-1) - np.median(signal[..., mid:], axis=-1)
    )
    return level, mad, drift


def runs(mask):
    """Yield consecutive true runs as [first, stop) offsets."""
    edges = np.diff(np.r_[0, mask.astype(int), 0])
    return zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True)


class Evidence:
    """Cache local window features in one raw candidate, with no labels or model."""

    def __init__(self, signal, start, end, fs, scale, cfg, rules):
        """Use a center grid without allowing a window to overrun the candidate."""
        self.signal, self.start, self.end = signal, start, end
        self.scale, self.fs, self.cfg, self.rules = scale, fs, cfg, rules
        self.step = points(cfg["hop_ms"], fs)
        self.width = points(cfg["window_ms"], fs)
        if not 0 <= start < end <= len(signal) or scale <= 0 or self.width < 2:
            raise ValueError("invalid candidate")
        self.starts = np.arange(start, end - self.width + 1, self.step)
        self.center = self.starts + self.width // 2
        if len(self.starts):
            windows = np.lib.stride_tricks.sliding_window_view(signal, self.width)
            level, mad, drift = robust(windows[self.starts])
            self.level = level
            self.core = (mad <= rules["core_s_max"] * scale) & (
                drift <= rules["core_d_max"] * scale
            )
            self.stable = (mad <= rules["extend_s_max"] * scale) & (
                drift <= rules["extend_d_max"] * scale
            )

    def consistent(self, reference):
        """Keep runs of stable centers close to the same fixed reference current."""
        matches = self.stable & (
            abs(self.level - reference) <= self.rules["level_tolerance"] * self.scale
        )
        for left, right in runs(matches):
            if (right - left) * self.step >= points(self.cfg["min_run_ms"], self.fs):
                yield (
                    int(self.center[left] - self.step // 2),
                    int(self.center[right - 1] + self.step - self.step // 2),
                )

    def conflict(self, a, b, reference):
        """Veto a gap containing stable signal at a distinctly different level."""
        width = points(self.cfg["veto_ms"], self.fs)
        if b - a < width:
            return False
        windows = np.lib.stride_tricks.sliding_window_view(self.signal[a:b], width)
        level, mad, _ = robust(windows)
        return bool(
            np.any(
                (mad <= self.rules["extend_s_max"] * self.scale)
                & (abs(level - reference) >= self.cfg["veto_offset"] * self.scale)
            )
        )

    def grow(self, seeds, gap_ms, veto=False):
        """Extend each seed independently, never resetting its level after a gap."""
        if not len(self.starts):
            return merge(seeds)
        limit = points(gap_ms, self.fs)
        output = []
        for left, right in seeds:
            if not self.start <= left < right <= self.end:
                raise ValueError("seed outside candidate")
            if right - left >= points(self.rules["min_duration_ms"], self.fs):
                reference = np.median(self.signal[left:right])
                matches = list(self.consistent(reference))
                for a, b in reversed(matches):
                    if b >= left - limit and a < left:
                        if veto and self.conflict(b, left, reference):
                            break
                        left = a
                for a, b in matches:
                    if a <= right + limit and b > right:
                        if veto and self.conflict(right, a, reference):
                            break
                        right = b
            output.append((left, right))
        return merge(output)

    def search(self):
        """Seek one stable near-head alternative with upstream level contrast."""
        if not len(self.starts):
            return []
        width = points(self.cfg["search_min_ms"], self.fs)
        contrast = self.rules["boundary_level_min"] * self.scale
        for i in np.flatnonzero(self.core):
            left = int(self.starts[i])
            if left - self.start > points(self.cfg["search_head_ms"], self.fs):
                break
            if left < width or left + width > self.end:
                continue
            level, mad, drift = robust(self.signal[left : left + width])
            if (
                mad > self.rules["extend_s_max"] * self.scale
                or drift > self.rules["extend_d_max"] * self.scale
                or abs(level - np.median(self.signal[left - width : left])) < contrast
            ):
                continue
            for a, b in self.consistent(level):
                if a <= self.center[i] < b and b - a >= width:
                    return [[a, b]]
        return []


def gap_spans(signal, anchors, scale, fs, s_local, cfg, rules):
    """Detect prolonged low-variation, move-free spans with both anchors observed."""
    thresholds = {
        key: max(points(ms, fs), factor * s_local)
        for key, (ms, factor) in cfg["risk"].items()
    }
    groups = {key: [] for key in thresholds}
    if not np.isfinite(s_local):
        return groups
    durations = np.diff(anchors)
    for i in np.flatnonzero(durations >= min(thresholds.values())):
        a, b = map(int, anchors[i : i + 2])
        _, mad, drift = robust(signal[a:b])
        if (
            mad <= scale * rules["extend_s_max"]
            and drift <= scale * rules["extend_d_max"]
        ):
            for key, threshold in thresholds.items():
                if b - a >= threshold:
                    groups[key].append([a, b])
    return groups


def move_stats(positions, left, right, fs, s_local, cfg):
    """Summarize observed move onsets, censoring and variation in complete time bins."""
    anchors = np.unique(positions[:-1])
    anchors = anchors[(anchors >= left) & (anchors < right)]
    span = right - left
    covered = int(anchors[-1] - anchors[0]) if len(anchors) > 1 else 0
    stats = dict(
        anchors=len(anchors),
        coverage=covered / span,
        rel_density=len(anchors) * s_local / span,
        max_ms=np.diff(anchors).max() * 1000 / fs if covered else np.nan,
        anchored_density=(len(anchors) - 1) * s_local / covered if covered else np.nan,
        gap_cv=np.diff(anchors).std() / np.diff(anchors).mean()
        if len(anchors) > 2
        else np.nan,
    )
    width = points(cfg["profile_ms"], fs)
    if covered >= 2 * width:
        edges = np.arange(anchors[0], anchors[-1] + 1, width)
        counts = np.diff(np.searchsorted(anchors, edges))
        stats.update(
            window_cv=counts.std() / counts.mean(),
            empty=np.mean(counts == 0),
            n_windows=len(counts),
        )
    else:
        stats.update(window_cv=np.nan, empty=np.nan, n_windows=0)
    return anchors, stats


def waveform(signal, scale):
    """Characterize 1-D pA samples independently of frame activations."""
    level, mad, drift = robust(signal)
    x, y = signal[:-1], signal[1:]
    corr = np.corrcoef(x, y)[0, 1] if np.ptp(x) and np.ptp(y) else np.nan
    return dict(
        pa=level,
        mad_pa=mad,
        mad=mad / scale,
        drift=drift / scale,
        diff_pa=np.median(abs(x - y)),
        lag1=corr,
    )
