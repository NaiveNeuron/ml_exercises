from otter.test_files import test_case

OK_FORMAT = False

name = "q3_projection"
points = 1


@test_case(points=None, hidden=False)
def test_basis(np, V, basis):
    assert basis is not None, "Store the two principal directions in basis."
    basis = np.asarray(basis)
    assert basis.shape == (3, 2), f"basis has shape {basis.shape}, expected (3, 2): one direction per column."
    assert np.allclose(np.abs(basis[:, 0] @ V[:, -1]), 1), "The first column of basis should be the eigenvector with the largest eigenvalue."
    assert np.allclose(np.abs(basis[:, 1] @ V[:, -2]), 1), "The second column of basis should be the eigenvector with the second largest eigenvalue."


@test_case(points=None, hidden=False)
def test_scores(np, X, basis, X_new):
    from sklearn.decomposition import PCA

    assert X_new is not None, "Store the projected data in X_new."
    X_new = np.asarray(X_new)
    assert X_new.shape == (150, 2), f"X_new has shape {X_new.shape}, expected (150, 2)."
    assert np.allclose(X_new, X @ np.asarray(basis)), "Project the centered data X onto basis."
    reference = PCA(n_components=2).fit_transform(X)
    sign = np.where((X_new * reference).sum(axis=0) < 0, -1, 1)
    assert np.allclose(X_new * sign, reference, atol=1e-8), "Your scores differ from scikit-learn's PCA by more than a sign flip per column."
