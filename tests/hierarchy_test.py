"""Tests for test cases that belong together in groups."""

import warnings

import numpy as np
import pytest
from scipy import stats

from mcmetrics import Hierarchy, MCMetrics

CLASSES = 3


def simulate(n_regions=8, n_places=3, n_cases=10, seed=0):
    """Actual and predicted classes of test cases from places in regions, with their labels."""
    rng = np.random.default_rng(seed)
    region = np.repeat(np.arange(n_regions), n_places * n_cases)
    place = np.tile(np.repeat(np.arange(n_places), n_cases), n_regions)
    accuracy = 0.8 + rng.normal(0, 0.08, n_regions)[region]
    accuracy += rng.normal(0, 0.08, (n_regions, n_places))[region, place]
    y_true = rng.integers(CLASSES, size=len(region))
    wrong = (y_true + rng.integers(1, CLASSES, size=len(region))) % CLASSES
    y_pred = np.where(rng.random(len(region)) < accuracy, y_true, wrong)
    return y_true, y_pred, region, place


Y_TRUE, Y_PRED, REGION, PLACE = simulate()


def model_of(hierarchy, y_true=Y_TRUE, y_pred=Y_PRED, seed=1, **options):
    """A model with this hierarchy, without the warnings about its weak points."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return MCMetrics(y_true=y_true, y_pred=y_pred, hierarchy=hierarchy, seed=seed, **options)


def samples_of(hierarchy, n=2_000, **options):
    return model_of(hierarchy, **options).sample(n).storage.get_samples()


def warnings_of(hierarchy, y_true=Y_TRUE, y_pred=Y_PRED, **options):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        MCMetrics(y_true=y_true, y_pred=y_pred, hierarchy=hierarchy, **options)
    return [str(w.message) for w in caught]


class TestLabels:
    """The ways to pass labels, and labels that make no sense."""

    def test_forms_of_one_level(self):
        expected = samples_of(REGION)
        names = [f"region {r}" for r in REGION]
        for groups in (REGION.tolist(), tuple(REGION), names, Hierarchy(REGION), {"r": REGION}):
            np.testing.assert_array_equal(samples_of(groups), expected)

    def test_forms_of_two_levels(self):
        expected = samples_of([REGION, PLACE])
        table = np.column_stack([REGION, PLACE])
        for groups in ({"region": REGION, "place": PLACE}, (REGION, PLACE), table):
            np.testing.assert_array_equal(samples_of(groups), expected)

    def test_pandas(self):
        pd = pytest.importorskip("pandas")
        frame = pd.DataFrame({"region": REGION, "place": PLACE}).sample(frac=1, random_state=0)
        ordered = frame.sort_index()
        np.testing.assert_array_equal(samples_of(ordered), samples_of([REGION, PLACE]))
        np.testing.assert_array_equal(samples_of(ordered["region"]), samples_of(REGION))
        assert repr(Hierarchy(ordered)) == "Hierarchy(region: 8 groups > place: 24 groups)"
        for missing in (pd.NA, pd.NaT):
            with pytest.raises(ValueError, match="1 test cases have no label for 'place'"):
                Hierarchy(pd.Series(["a", "b", "c", missing], name="place", dtype=object))

    def test_inner_labels_count_within_their_wider_group(self):
        numbered_again = Hierarchy([REGION, PLACE])
        numbered_through = Hierarchy([REGION, 3 * REGION + PLACE])
        assert repr(numbered_again) == "Hierarchy(level 1: 8 groups > level 2: 24 groups)"
        assert repr(numbered_again) == repr(numbered_through)
        np.testing.assert_array_equal(samples_of(numbered_again), samples_of(numbered_through))

    @pytest.mark.parametrize("equal_groups", [False, True])
    def test_order_of_the_test_cases_makes_no_difference(self, equal_groups):
        order = np.random.default_rng(0).permutation(len(Y_TRUE))
        ordered = Hierarchy([REGION, PLACE], equal_groups=equal_groups)
        shuffled = Hierarchy([REGION[order], PLACE[order]], equal_groups=equal_groups)
        np.testing.assert_array_equal(
            samples_of(ordered), samples_of(shuffled, y_true=Y_TRUE[order], y_pred=Y_PRED[order])
        )

    def test_labels_of_mixed_types(self):
        assert repr(Hierarchy(["a", 1, "b", 2.5])) == "Hierarchy(group: 4 groups)"

    def test_too_few_groups(self):
        with pytest.raises(ValueError, match="at least 3 groups on its widest level.* has 2"):
            Hierarchy([REGION % 2, PLACE])

    @pytest.mark.parametrize("missing", [None, np.nan, np.datetime64("NaT")])
    def test_missing_labels(self, missing):
        with pytest.raises(ValueError, match="2 test cases have no label for 'site'"):
            Hierarchy({"site": ["a", "b", missing, "c", missing]})

    def test_wrong_order_of_levels(self):
        with pytest.raises(ValueError, match="Put 'region' before 'place'"):
            Hierarchy({"place": 3 * REGION + PLACE, "region": REGION})
        with pytest.raises(ValueError, match="leave 'visit' out: it adds nothing"):
            Hierarchy({"patient": REGION, "visit": np.ones(len(REGION))})

    def test_levels_of_different_length(self):
        with pytest.raises(ValueError, match=r"differ in length \(level 1: 240, level 2: 239\)"):
            Hierarchy([REGION, PLACE[1:]])

    def test_table_the_wrong_way_round(self):
        with pytest.raises(ValueError, match="240 levels with 2 labels each"):
            Hierarchy(np.stack([REGION, PLACE]))
        with pytest.raises(ValueError, match="240 levels with 2 labels each"):
            Hierarchy(list(zip(REGION, PLACE, strict=True)))

    @pytest.mark.parametrize("bad", ["abc", 5, {"a": 1}, {"a", "b", "c"}])
    def test_not_a_sequence_of_labels(self, bad):
        with pytest.raises(TypeError, match="must be a sequence with one label per test case"):
            Hierarchy(bad)

    def test_labels_that_cannot_be_compared(self):
        labels = np.empty(3, dtype=object)
        labels[:] = [["a"], ["b"], ["c"]]
        with pytest.raises(TypeError, match="hashable"):
            Hierarchy(labels)

    @pytest.mark.parametrize("empty", [[], {}, np.empty(0)])
    def test_empty(self, empty):
        with pytest.raises(ValueError, match="empty|no levels"):
            Hierarchy(empty)


class TestCrossed:
    def test_repr_and_length(self):
        crossed = Hierarchy.crossed({"region": REGION, "place": PLACE}, {"day": PLACE})
        assert repr(crossed) == "Hierarchy(region: 8 groups > place: 24 groups x day: 3 groups)"
        assert len(crossed) == len(REGION)

    def test_accepts_hierarchies(self):
        expected = samples_of(Hierarchy.crossed(REGION, PLACE))
        crossed = Hierarchy.crossed(Hierarchy(REGION), Hierarchy(PLACE))
        np.testing.assert_array_equal(samples_of(crossed), expected)

    def test_errors(self):
        with pytest.raises(ValueError, match="one label per test case, but they have 240 and 239"):
            Hierarchy.crossed(REGION, PLACE[1:])
        with pytest.raises(ValueError, match="not crossed themselves"):
            Hierarchy.crossed(Hierarchy.crossed(REGION, PLACE), PLACE)
        with pytest.raises(ValueError, match="equal_groups is not available"):
            Hierarchy.crossed(Hierarchy(REGION, equal_groups=True), PLACE)


def reference(y_true, y_pred, groupings, equal_groups=False, draws=100_000):
    """Samples by the rule written out in full, with a weight for every single test case."""
    rng = np.random.default_rng(7)
    n_cases, correct = len(y_true), y_true == y_pred
    counts_as = np.ones(n_cases)
    if equal_groups:
        widest = groupings[0][0]
        for g in np.unique(widest):
            counts_as[widest == g] = n_cases / len(np.unique(widest)) / np.sum(widest == g)

    def share_out(total, cases, levels, weights):
        """Give a group's total weight to the groups inside it, or to its test cases."""
        if not levels:
            weights[:, cases] = total[:, np.newaxis] / counts_as[cases].sum()
            return
        groups = [cases[levels[0][cases] == g] for g in np.unique(levels[0][cases])]
        g, shape = len(groups), 1.0
        if total is None:  # the widest level
            t_ratio = stats.t.ppf(0.975, g - 1) / stats.norm.ppf(0.975)
            shape = max(((g - 1) / t_ratio**2 - 1) / g, 0.05)
        shares = [rng.gamma(shape, size=draws) * counts_as[group].sum() for group in groups]
        if total is not None:
            sum_of_shares = np.sum(shares, axis=0)
            shares = [total * share / sum_of_shares for share in shares]
        for group, share in zip(groups, shares, strict=True):
            share_out(share, group, levels[1:], weights)

    product, effect = np.ones((draws, n_cases)), 0.0
    for levels in groupings:
        weights = np.empty((draws, n_cases))
        share_out(None, np.arange(n_cases), levels, weights)
        product *= weights
        groups = [levels[-1] == g for g in np.unique(levels[-1])]
        size = np.array([counts_as[g].sum() for g in groups])
        n_correct = np.array([(counts_as * correct)[g].sum() for g in groups])
        p = (n_correct.sum() + 0.5) / (size.sum() + 1)
        spread = np.sum((n_correct - p * size) ** 2) / (size.sum() * p * (1 - p))
        effect = max(effect, min(max(spread, 1.0), size.mean()))

    product *= counts_as
    product *= n_cases / product.sum(axis=1, keepdims=True)
    samples = np.empty((draws, CLASSES, CLASSES))
    for i in range(CLASSES):
        for j in range(CLASSES):
            cell = product[:, (y_true == i) & (y_pred == j)].sum(axis=1)
            samples[:, i, j] = cell + effect * rng.gamma(1 / CLASSES, size=draws)
    return samples


class TestWeights:
    """The samples follow the rule, whatever the hierarchy."""

    @pytest.mark.parametrize(
        "kind", ["one level", "two levels", "equal groups", "crossed", "three"]
    )
    def test_same_distribution_as_the_rule_written_out(self, kind):
        # Groups of unequal size: only a part of the test cases of most places
        kept = np.random.default_rng(3).random(len(Y_TRUE)) < np.repeat(np.linspace(0.2, 1, 24), 10)
        y_true, y_pred, region, place = (v[kept] for v in (Y_TRUE, Y_PRED, REGION, PLACE))
        through, half = 3 * region + place, region // 2
        hierarchy, groupings = {
            "one level": (region, [[region]]),
            "two levels": ([region, place], [[region, through]]),
            "equal groups": (Hierarchy([region, place], equal_groups=True), [[region, through]]),
            "crossed": (Hierarchy.crossed([region, place], place), [[region, through], [place]]),
            "three": ([half, region, place], [[half, region, through]]),
        }[kind]
        model = model_of(hierarchy, y_true=y_true, y_pred=y_pred).sample(100_000)
        package = model.storage.get_samples()
        rule = reference(y_true, y_pred, groupings, equal_groups=kind == "equal groups")
        for value in (
            lambda m: np.trace(m, axis1=1, axis2=2) / m.sum(axis=(1, 2)),
            lambda m: m[:, 0, 0] / m[:, 0].sum(axis=1),
            lambda m: m[:, 1, 1] / m[:, :, 1].sum(axis=1),
        ):
            quantiles = [0.025, 0.25, 0.5, 0.75, 0.975]
            np.testing.assert_allclose(
                np.quantile(value(package), quantiles),
                np.quantile(value(rule), quantiles),
                atol=0.01,
            )

    @pytest.mark.parametrize("n_groups", [5, 12, 40])
    def test_as_wide_as_a_t_interval(self, n_groups):
        """With equally large groups, the accuracy varies as much as a t interval says."""
        y_true, y_pred, group, _ = simulate(n_regions=n_groups, n_places=1, n_cases=50, seed=2)
        model = model_of(group, y_true=y_true, y_pred=y_pred, prior=1e-6).sample(200_000)
        samples = model.storage.get_samples()
        accuracy = np.trace(samples, axis1=1, axis2=2) / len(y_true)
        by_group = (y_true == y_pred).reshape(n_groups, 50).mean(axis=1)
        t_ratio = stats.t.ppf(0.975, n_groups - 1) / stats.norm.ppf(0.975)
        expected = t_ratio * by_group.std(ddof=1) / np.sqrt(n_groups)
        assert accuracy.mean() == pytest.approx(by_group.mean(), abs=0.001)
        assert accuracy.std() == pytest.approx(expected, rel=0.01)

    def test_independent_test_cases_change_nothing(self):
        """With a group of its own for every test case, the usual posterior comes out."""
        grouped = model_of(np.arange(len(Y_TRUE)))
        usual = MCMetrics(y_true=Y_TRUE, y_pred=Y_PRED, prior=1 / CLASSES, seed=2)
        for metric in ("accuracy", "sensitivity", "precision"):
            results = [
                m.sample(200_000, resample=True).calculate_metric(metric).get_summary(metric)
                for m in (grouped, usual)
            ]
            for name in usual.class_names:
                for key in ("ci_lower", "mean", "ci_upper"):
                    assert results[0][name][key] == pytest.approx(results[1][name][key], abs=0.004)

    def test_equal_groups(self):
        """One big region without errors: it counts for more, unless all regions count the same."""
        size = np.array([400, 20, 20, 20, 20, 20])
        region = np.repeat(np.arange(6), size)
        y_true = np.arange(len(region)) % 2
        is_wrong = (region > 0) & (np.arange(len(region)) % 10 < 4)
        y_pred = np.where(is_wrong, 1 - y_true, y_true)

        def mean_accuracy(hierarchy):
            model = model_of(hierarchy, y_true=y_true, y_pred=y_pred, prior=1e-6).sample(100_000)
            return model.calculate_metric("accuracy").get_summary("accuracy", "Class 1")["mean"]

        assert mean_accuracy(Hierarchy(region, equal_groups=True)) == pytest.approx(
            (1.0 + 5 * 0.6) / 6, abs=0.005
        )
        assert mean_accuracy(region) > 0.75

    def test_samples_are_on_the_scale_of_the_counts(self):
        for hierarchy in ([REGION, PLACE], Hierarchy(REGION, equal_groups=True)):
            np.testing.assert_allclose(samples_of(hierarchy).sum(axis=(1, 2)), len(Y_TRUE))

    def test_perfect_predictions(self):
        model = model_of(REGION, y_pred=Y_TRUE).sample(10_000).calculate_metric("sensitivity")
        for summary in model.get_summary("sensitivity").values():
            assert 0.9 < summary["ci_lower"] < summary["ci_upper"] <= 1

    @pytest.mark.parametrize("crossed", [False, True])
    def test_same_samples_for_any_number_of_threads(self, crossed, monkeypatch):
        monkeypatch.setattr("mcmetrics.constants.MIN_SAMPLES_PER_THREAD", 100)
        monkeypatch.setattr("mcmetrics.constants.CHUNK_BYTES", 2**14)
        hierarchy = Hierarchy.crossed([REGION, PLACE], PLACE) if crossed else [REGION, PLACE]
        metrics = ["accuracy", "f1_score"]
        one, four = (model_of(hierarchy).sample(5_000, n_threads=t) for t in (1, 4))
        assert four.sampler.n_threads > 1
        np.testing.assert_array_equal(one.storage.get_samples(), four.storage.get_samples())
        streamed = model_of(hierarchy).sample(5_000, metrics, storage_mode="streaming", n_threads=4)
        one.calculate_metric(metrics)
        streamed.calculate_metric(metrics)
        for metric in metrics:
            for name in one.class_names:
                a, b = (m.get_summary(metric, name) for m in (one, streamed))
                assert a["mean"] == pytest.approx(b["mean"], abs=1e-12)
                assert a["ci_lower"] == pytest.approx(b["ci_lower"], abs=1e-3)

    def test_chunks_get_smaller_with_more_groups(self):
        few, many = model_of(REGION).sample(100), model_of(np.arange(len(REGION))).sample(100)
        assert few.sampler.default_chunk_size() > many.sampler.default_chunk_size()


class TestModel:
    """The hierarchy as an argument of MCMetrics."""

    def test_wider_than_without_a_hierarchy(self):
        def width(model):
            summary = model.sample(20_000).calculate_metric("accuracy").get_summary("accuracy")
            return summary["Class 0"]["ci_upper"] - summary["Class 0"]["ci_lower"]

        usual = MCMetrics(y_true=Y_TRUE, y_pred=Y_PRED, seed=0)
        assert width(model_of([REGION, PLACE])) > 1.3 * width(usual)

    def test_default_prior(self):
        np.testing.assert_array_equal(model_of(REGION).prior, np.full((3, 3), 1 / 3))
        np.testing.assert_array_equal(model_of(REGION, prior=1).prior, np.ones((3, 3)))
        two = model_of(REGION, y_true=Y_TRUE % 2, y_pred=Y_PRED % 2)
        np.testing.assert_array_equal(two.prior, np.full((2, 2), 0.5))
        usual = MCMetrics(y_true=Y_TRUE, y_pred=Y_PRED)
        np.testing.assert_array_equal(usual.prior, np.ones((3, 3)))
        assert usual.hierarchy is None

    def test_labels_and_class_names(self):
        names = np.array(["ant", "bee", "fly"])
        model = model_of(REGION, y_true=names[Y_TRUE], y_pred=names[Y_PRED])
        np.testing.assert_array_equal(
            model.sample(1_000).storage.get_samples(), samples_of(REGION, n=1_000)
        )
        more = model_of(REGION, labels=[2, 1, 0, 9]).sample(1_000)
        assert more.storage.get_samples().shape == (1_000, 4, 4)
        observed = np.zeros((4, 4))
        np.add.at(observed, (2 - Y_TRUE, 2 - Y_PRED), 1)
        np.testing.assert_array_equal(more.confusion_matrix, observed)
        counts = more.sampler._counts.toarray().sum(axis=1).reshape(4, 4)
        np.testing.assert_array_equal(counts, observed)

    def test_a_matrix_has_no_groups(self):
        with pytest.raises(ValueError, match="hierarchy needs y_true and y_pred"):
            MCMetrics(cm=[[9, 1], [2, 8]], hierarchy=REGION)

    def test_wrong_length(self):
        with pytest.raises(ValueError, match="it has 239 for 240 test cases"):
            model_of(REGION[1:])

    def test_unknown_method(self):
        with pytest.raises(ValueError, match="method must be 'weights', got 'tree'"):
            model_of(REGION, method="tree")

    def test_save_load_and_continue(self, tmp_path):
        model = model_of([REGION, PLACE]).sample(1_000)
        model.save(tmp_path / "model.pkl")
        loaded = MCMetrics.load(tmp_path / "model.pkl")
        assert repr(loaded.hierarchy) == repr(model.hierarchy)
        for m in (model, loaded):
            m.sample(1_000)
        assert loaded.n_samples == 2_000
        np.testing.assert_array_equal(loaded.storage.get_samples(), model.storage.get_samples())


class TestWarnings:
    """Warnings for hierarchies whose intervals were unreliable in simulations."""

    def test_no_warning_for_a_good_design(self):
        assert warnings_of([REGION, PLACE]) == []
        assert warnings_of(np.arange(len(Y_TRUE)) // 6) == []  # one level with 40 groups

    def test_few_groups(self):
        (message,) = warnings_of({"region": REGION // 2, "place": PLACE})
        assert message.startswith("'region' has only 4 groups")

    def test_one_level_with_few_groups(self):
        for groups in ({"region": REGION}, {"region": REGION, "the same again": REGION}):
            (message,) = warnings_of(groups)
            assert message.startswith("'region' has 8 groups")

    def test_one_group_with_most_test_cases(self):
        region = np.where(np.arange(len(REGION)) < 144, 0, REGION)
        (message,) = warnings_of([region, 3 * REGION + PLACE])
        assert "holds 60% of the test cases" in message and "equal_groups=True" in message
        assert warnings_of(Hierarchy([region, 3 * REGION + PLACE], equal_groups=True)) == []
        crossed = warnings_of(Hierarchy.crossed([region, 3 * REGION + PLACE], REGION))
        assert "60%" in crossed[0] and "equal_groups" not in crossed[0]

    def test_classes_in_few_groups(self):
        y_true = np.where((Y_TRUE == 2) & (REGION > 1), 0, Y_TRUE)
        (message,) = warnings_of([REGION, PLACE], y_true=y_true, class_names=["a", "b", "rare"])
        assert "contain these classes: 'rare' (2)." in message

    def test_many_classes_in_few_groups(self):
        classes = REGION * 3 + PLACE  # every class occurs in one region
        (message,) = warnings_of([REGION, PLACE], y_true=classes, y_pred=classes)
        assert "'Class 9' (1) and 14 more" in message

    def test_three_levels(self):
        (message,) = warnings_of({"month": REGION, "week": PLACE, "day": np.arange(240) % 10})
        assert message.startswith("3 levels inside each other (month, week, day)")

    def test_warning_points_to_the_caller(self):
        with pytest.warns(UserWarning) as caught:
            MCMetrics(y_true=Y_TRUE, y_pred=Y_PRED, hierarchy=REGION)
        assert caught[0].filename == __file__
