"""Terminal layout of the progress bar: label truncation and bar shrinking."""

import re


def _truncate_label(clean_label, label_len, excess):
    if label_len <= 20:
        return clean_label, label_len, 0
    label_can_give = max(0, label_len - 15)
    shrink_label = min(excess, label_can_give)
    label_len -= shrink_label
    clean_label = clean_label[:label_len] + "..."
    return clean_label, label_len, shrink_label


def _shrink_bar(width, excess):
    can_shrink = max(0, width - 5)
    return min(excess, can_shrink)


def _hard_truncate_label(clean_label, excess):
    label_available = max(0, len(clean_label) - excess - 3)
    if label_available < 5:
        return ""
    return clean_label[:label_available] + "..."


def _truncate_bar_label(clean_label, label_len, total_len, columns):
    if total_len <= columns:
        return clean_label, label_len, total_len
    excess = total_len - columns
    clean_label, label_len, shrink_label = _truncate_label(clean_label, label_len, excess)
    if shrink_label:
        total_len -= shrink_label - 3
    return clean_label, label_len, total_len


def _shrink_bar_width(width, total_len, columns):
    if total_len <= columns:
        return width, total_len
    shrink_amt = _shrink_bar(width, total_len - columns)
    return width - shrink_amt, total_len - shrink_amt


def _apply_hard_label_truncation(clean_label, total_len, columns):
    if total_len <= columns:
        return clean_label
    return _hard_truncate_label(clean_label, total_len - columns)


def _adjust_bar_layout(width, info_str, label, columns):
    """Adjusts bar width and truncates label to fit terminal."""
    overhead = 8  # Indent(4) + [] + Space + Safety(1)
    clean_label = re.sub(r"[\r\n]", "", label).strip()

    label_len = len(clean_label) if clean_label else 0
    total_len = overhead + width + len(info_str) + label_len + 3  # +3 for '   ' padding

    clean_label, label_len, total_len = _truncate_bar_label(clean_label, label_len, total_len, columns)
    width, total_len = _shrink_bar_width(width, total_len, columns)
    clean_label = _apply_hard_label_truncation(clean_label, total_len, columns)

    return width, info_str, clean_label
