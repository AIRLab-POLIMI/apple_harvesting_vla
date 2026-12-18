"""Optional target admission, independent of the fruit used for contact geometry."""


def allowed(name, admitted):
    """None admits every name; an empty set admits nothing."""
    return admitted is None or name in admitted


def admitted_snapshot_count(snapshot, admitted):
    return sum(allowed(row['name'], admitted) for row in snapshot)


def selection_names(names, admitted):
    """Filter identities before ranking, preserving the bbox row/slot mapping."""
    return names if admitted is None else [n for n in names if n in admitted]
