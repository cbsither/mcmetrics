"""Groups of test cases that belong together.

Test cases from one place, family, patient or month are more alike than others, so a test set of
them says less than its size suggests. ``Hierarchy`` holds these groups, and
``MCMetrics(hierarchy=...)`` takes them into account.
"""

import contextlib
from collections.abc import Iterable, Mapping
from typing import Any, NamedTuple

import numpy as np

__all__ = ["Hierarchy"]

MIN_GROUPS = 3  # fewer groups cannot show how much groups differ

# Below these numbers of groups the intervals were too narrow in some simulations
FEW_WIDEST_GROUPS = 5
FEW_GROUPS_IN_ONE_LEVEL = 30


class Grouping(NamedTuple):
    """Levels of groups inside each other, the widest first.

    Attributes:
        names: Name of every level.
        codes: Levels x test cases, the number of each case's group. A group is numbered within
            its wider group, so the groups inside one wider group follow each other.
        equal_groups: Whether every group of the widest level counts the same.
    """

    names: tuple[str, ...]
    codes: np.ndarray
    equal_groups: bool

    def __repr__(self) -> str:
        return " > ".join(
            f"{name}: {codes.max() + 1} groups"
            for name, codes in zip(self.names, self.codes, strict=True)
        )


class Hierarchy:
    """Groups of test cases that belong together, such as regions and the places inside them.

    ``MCMetrics(hierarchy=...)`` accepts the labels directly, so this class is only needed for its
    options: ``equal_groups`` and groupings that cross.

    Example:
        >>> # Two levels, the widest first
        >>> Hierarchy(specimens[["region", "place"]])
        >>> # One region holds most of the specimens, but every region should count the same
        >>> Hierarchy(specimens[["region", "place"]], equal_groups=True)
        >>> # Every photo session covers several places
        >>> Hierarchy.crossed(specimens[["region", "place"]], specimens["session"])
    """

    def __init__(self, groups: Any, equal_groups: bool = False):
        """Initialize Hierarchy.

        Args:
            groups: The group of every test case, in the order of ``y_true``: one sequence of
                labels, or several levels, the widest first. Pass levels as a table with one
                column per level (DataFrame or 2-D array), a dict of labels by level name, or a
                list with one sequence of labels per level. A label counts within its wider
                group, so "site 1" in two regions is two places.
            equal_groups: Let every group of the widest level count the same, however many test
                cases it has. By default every test case counts the same.

        Raises:
            TypeError: If the labels are not sequences of hashable values.
            ValueError: If labels are missing, the levels do not fit together, or there are fewer
                than 3 groups on the widest level.
        """
        levels = _split_levels(groups)
        names = tuple(name for name, _ in levels)
        codes = [_number_labels(labels, name) for name, labels in levels]
        if len({len(c) for c in codes}) > 1:
            lengths = ", ".join(f"{name}: {len(c)}" for name, c in zip(names, codes, strict=True))
            raise ValueError(
                f"Every level needs one label per test case, but the levels differ in length "
                f"({lengths}). Pass a list with one sequence of labels per level, or a table with "
                "one column per level."
            )
        if len(codes) > 1 and len(codes) >= len(codes[0]):
            raise ValueError(
                f"hierarchy has {len(codes)} levels with {len(codes[0])} labels each. Pass one "
                "sequence of labels per level, or a table with one row per test case and one "
                "column per level."
            )
        _check_order(names, codes)
        grouping = Grouping(names, _nest(codes), bool(equal_groups))
        n_widest = int(grouping.codes[0].max()) + 1
        if n_widest < MIN_GROUPS:
            raise ValueError(
                f"hierarchy needs at least {MIN_GROUPS} groups on its widest level, but "
                f"'{names[0]}' has {n_widest}: fewer cannot show how much groups differ."
            )
        self.groupings: tuple[Grouping, ...] = (grouping,)

    @classmethod
    def crossed(cls, first: Any, second: Any) -> "Hierarchy":
        """Two groupings that cross, such as places and photo sessions, or companies and months.

        Args:
            first: The first grouping: anything ``Hierarchy`` accepts, or a ``Hierarchy``.
            second: The second grouping.

        Returns:
            A hierarchy in which test cases are related if they share a group of either grouping.

        Raises:
            ValueError: If the groupings differ in length, are crossed already, or use
                ``equal_groups``.
        """
        parts = [part if isinstance(part, cls) else cls(part) for part in (first, second)]
        if any(len(part.groupings) > 1 for part in parts):
            raise ValueError("crossed() takes two groupings that are not crossed themselves.")
        if any(part.groupings[0].equal_groups for part in parts):
            raise ValueError("equal_groups is not available for groupings that cross.")
        if len(parts[0]) != len(parts[1]):
            raise ValueError(
                "Both groupings need one label per test case, but they have "
                f"{len(parts[0])} and {len(parts[1])}."
            )
        result = cls.__new__(cls)
        result.groupings = (parts[0].groupings[0], parts[1].groupings[0])
        return result

    def __len__(self) -> int:
        """Number of test cases."""
        return int(self.groupings[0].codes.shape[1])

    def __repr__(self) -> str:
        """String representation."""
        equal = ", equal_groups=True" if self.groupings[0].equal_groups else ""
        return f"Hierarchy({' x '.join(map(repr, self.groupings))}{equal})"


def weak_points(hierarchy: Hierarchy, actual: np.ndarray, class_names: list[str]) -> list[str]:
    """What could make the intervals too narrow, or wider than needed: one sentence or more each.

    Args:
        hierarchy: Groups of the test cases.
        actual: Number of the actual class of every test case.
        class_names: Name of every class.
    """
    found = []
    can_be_equal = len(hierarchy.groupings) == 1
    for names, codes, equal_groups in hierarchy.groupings:
        sizes = np.bincount(codes[0])
        n_widest, largest = len(sizes), sizes.max() / sizes.sum()
        if n_widest < FEW_WIDEST_GROUPS:
            found.append(
                f"'{names[0]}' has only {n_widest} groups. With fewer than {FEW_WIDEST_GROUPS} on "
                "the widest level the intervals can be too narrow. More groups help; more test "
                "cases per group do not."
            )
        else:
            is_one_level = codes[-1].max() + 1 == n_widest  # no group has several groups inside
            if is_one_level and n_widest < FEW_GROUPS_IN_ONE_LEVEL:
                found.append(
                    f"'{names[0]}' has {n_widest} groups. With fewer than about "
                    f"{FEW_GROUPS_IN_ONE_LEVEL} the intervals are slightly too narrow if the "
                    "groups differ a lot."
                )
            n_groups = np.bincount(np.unique(actual * n_widest + codes[0]) // n_widest)
            few = [
                f"'{class_names[i]}' ({n})"
                for i, n in enumerate(n_groups)
                if 0 < n < FEW_WIDEST_GROUPS
            ]
            if few:
                more = f" and {len(few) - 10} more" if len(few) > 10 else ""
                found.append(
                    f"Only a few groups of '{names[0]}' contain these classes: "
                    f"{', '.join(few[:10])}{more}. With fewer than {FEW_WIDEST_GROUPS} groups the "
                    "interval of a class's sensitivity can be too narrow."
                )
        if largest > 0.5 and not equal_groups:
            option = (
                " Hierarchy(..., equal_groups=True) lets every group count the same."
                if can_be_equal
                else ""
            )
            found.append(
                f"One group of '{names[0]}' holds {largest:.0%} of the test cases, so the "
                f"intervals can be too narrow.{option}"
            )
        if len(names) > 2:
            found.append(
                f"{len(names)} levels inside each other ({', '.join(names)}) make the intervals "
                "wider than needed. The two widest are usually enough."
            )
    return found


def _split_levels(groups: Any) -> list[tuple[str, Any]]:
    """The name and the labels of every level."""
    if hasattr(groups, "columns"):  # a DataFrame
        levels = [(str(name), groups[name]) for name in groups.columns]
    elif isinstance(groups, Mapping):
        levels = [(str(name), labels) for name, labels in groups.items()]
    elif isinstance(groups, (list, tuple)) and any(_is_sequence(labels) for labels in groups):
        levels = [(_name_of(v, f"level {i}"), v) for i, v in enumerate(groups, start=1)]
    elif isinstance(groups, np.ndarray) and groups.ndim == 2:
        levels = [(f"level {i}", column) for i, column in enumerate(groups.T, start=1)]
    else:
        levels = [(_name_of(groups, "group"), groups)]
    if not levels:
        raise ValueError("hierarchy has no levels.")
    return levels


def _is_sequence(value: Any) -> bool:
    return isinstance(value, Iterable) and not isinstance(value, (str, bytes))


def _name_of(labels: Any, default: str) -> str:
    """The name of a pandas Series, or a default."""
    name = getattr(labels, "name", None)
    return default if name is None else str(name)


def _is_missing(label: Any) -> bool:
    """Whether a label is None, NaN, NaT or pandas' NA."""
    try:
        return label is None or bool(label != label)
    except (TypeError, ValueError):  # pandas' NA cannot be compared
        return True


def _number_labels(labels: Any, name: str) -> np.ndarray:
    """Number the different labels of one level, in sorted order if they can be sorted."""
    if not _is_sequence(labels) or np.ndim(labels) != 1:
        raise TypeError(
            f"The groups of '{name}' must be a sequence with one label per test case, got "
            f"{type(labels).__name__}."
        )
    values = labels.tolist() if hasattr(labels, "tolist") else list(labels)
    if not values:
        raise ValueError(f"The groups of '{name}' are empty.")
    try:
        different: list = list(dict.fromkeys(values))
    except TypeError:
        raise TypeError(
            f"The labels of '{name}' must be hashable values such as strings or numbers."
        ) from None
    if any(map(_is_missing, different)):
        raise ValueError(
            f"{sum(map(_is_missing, values))} test cases have no label for '{name}'. Leave them "
            "out, or give each of them a group of its own."
        )
    with contextlib.suppress(TypeError):  # labels of mixed types cannot be sorted
        different = sorted(different)
    number = {label: i for i, label in enumerate(different)}
    return np.array([number[label] for label in values], dtype=np.int64)


def _check_order(names: tuple[str, ...], codes: list[np.ndarray]) -> None:
    """Refuse levels that go from the narrowest to the widest."""
    for i in range(len(codes) - 1):
        wide, narrow = codes[i], codes[i + 1]
        n_wide, n_narrow = wide.max() + 1, narrow.max() + 1
        if n_narrow < n_wide and len(np.unique(wide * n_narrow + narrow)) == n_wide:
            raise ValueError(
                f"The widest level must come first, but every group of '{names[i]}' lies in one "
                f"group of '{names[i + 1]}'. Put '{names[i + 1]}' before '{names[i]}'. Or, if its "
                f"labels start again in every group of '{names[i]}', leave '{names[i + 1]}' out: "
                "it adds nothing."
            )


def _nest(codes: list[np.ndarray]) -> np.ndarray:
    """Number the groups of every level within their wider groups."""
    nested = codes[:1]
    for inner in codes[1:]:
        nested.append(
            np.unique(nested[-1] * (inner.max() + 1) + inner, return_inverse=True)[1].ravel()
        )
    return np.stack(nested)
