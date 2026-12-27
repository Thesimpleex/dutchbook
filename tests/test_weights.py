import numpy as np
import pytest

from conftest import random_truth_matrix
from dutchbook import (
    MilpOracle,
    brier_scores,
    dominance_certificate,
    euclidean_projection,
    repair,
    world_space,
)
from test_projection import brute_force_projection


def test_weights_of_one_reproduce_the_unweighted_result_exactly(rng):
    for _ in range(25):
        W = random_truth_matrix(rng, 3, 5)
        q = rng.random(5)
        plain, ones = euclidean_projection(W, q), euclidean_projection(W, q, weights=np.ones(5))
        np.testing.assert_array_equal(plain.point, ones.point)
        assert plain.gap == ones.gap
        assert ones.objective_weights is None


def test_repair_with_weights_of_one_is_identical(rng):
    fs, q = ["A", "B", "A & B"], rng.random(3)
    a, b = repair(fs, q), repair(fs, q, weights=[1, 1, 1])
    np.testing.assert_array_equal(a.repaired, b.repaired)
    np.testing.assert_array_equal(a.certificate.margin, b.certificate.margin)
    assert b.weights is None


def test_two_complementary_forecasts_closed_form(rng):
    # minimise w1 (p - q1)^2 + w2 (1 - p - q2)^2: the excess is split in proportion to 1 / w
    for _ in range(30):
        q = rng.uniform(0.3, 0.7, 2)
        w = rng.uniform(0.2, 5.0, 2)
        excess = q.sum() - 1.0
        expected = q - excess * (1 / w) / (1 / w).sum()
        np.testing.assert_allclose(repair(["A", "~A"], q, weights=w).repaired, expected, atol=1e-9)


def test_matches_brute_force_in_scaled_coordinates(rng):
    for _ in range(40):
        W = random_truth_matrix(rng, int(rng.integers(1, 4)), int(rng.integers(2, 6)))
        if W.shape[0] > 7:
            continue
        m = W.shape[1]
        q, w = rng.random(m), np.exp(rng.uniform(-3, 3, m))
        root = np.sqrt(w)
        scaled, d = brute_force_projection(W * root, q * root)
        proj = euclidean_projection(W, q, weights=w)
        np.testing.assert_allclose(proj.point, scaled / root, atol=1e-7)
        assert np.sum(w * (proj.point - q) ** 2) == pytest.approx(d, abs=1e-9)
        # rescaling all weights changes the score, not the projection
        np.testing.assert_allclose(
            euclidean_projection(W, q, weights=100 * w).point, proj.point, atol=1e-9
        )


def test_certificate_holds_for_the_weighted_score(rng):
    fs = ["A", "B", "A & B", "A | B", "A -> B"]
    for _ in range(25):
        q, w = rng.uniform(0.02, 0.98, 5), np.exp(rng.uniform(-2, 2, 5))
        r = repair(fs, q, weights=w)
        assert r.certificate.holds
        np.testing.assert_array_equal(r.certificate.weights, w)
        before, after = brier_scores(r.space.W, q, w), brier_scores(r.space.W, r.repaired, w)
        assert (before - after >= r.certificate.divergence - 1e-8).all()


def test_the_unweighted_score_can_get_worse_in_some_world():
    q, w = np.array([0.9, 0.9]), np.array([10.0, 1.0])
    r = repair(["A", "~A"], q, weights=w)
    W = r.space.W
    assert r.certificate.min_improvement > 0
    # A false: the trusted forecast of A stays high and the plain Brier score rises
    plain = brier_scores(W, q) - brier_scores(W, r.repaired)
    assert plain.min() < -0.4


def test_a_trusted_forecast_moves_less():
    fs, q = ["A", "B", "A & B"], [0.7, 0.4, 0.55]
    light = np.abs(repair(fs, q).repaired - q)
    trusted = np.abs(repair(fs, q, weights=[1, 1, 9]).repaired - q)
    assert trusted[2] < light[2]
    assert trusted[1] > light[1]


def test_weights_with_the_projection_oracle(rng):
    fs = ["A", "B", "A & B", "B | C"]
    W, oracle = world_space(fs).W, MilpOracle(fs)
    for _ in range(10):
        q, w = rng.random(4), rng.uniform(0.2, 5, 4)
        np.testing.assert_allclose(
            euclidean_projection(oracle, q, weights=w).point,
            euclidean_projection(W, q, weights=w).point,
            atol=1e-8,
        )
    a = repair(fs, q, weights=w, method="column-generation")
    b = repair(fs, q, weights=w, method="enumerate")
    np.testing.assert_allclose(a.repaired, b.repaired, atol=1e-8)
    assert a.certificate.holds


@pytest.mark.parametrize("weights", [[1, 0], [1, -1], [1, np.nan], [1, np.inf], [1]])
def test_bad_weights(weights):
    with pytest.raises(ValueError, match="weights"):
        repair(["A", "~A"], [0.6, 0.6], weights=weights)


def test_weights_are_refused_for_the_log_score():
    with pytest.raises(ValueError, match="Brier score only"):
        repair(["A", "~A"], [0.6, 0.6], weights=[1, 2], divergence="kl")
    with pytest.raises(ValueError, match="Brier score only"):
        dominance_certificate(np.eye(2), np.full(2, 0.6), np.full(2, 0.5), "log", weights=[1, 2])
    assert repair(["A", "~A"], [0.6, 0.6], weights=[1, 1], divergence="kl").certificate.holds
