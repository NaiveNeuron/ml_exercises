from otter.test_files import test_case

OK_FORMAT = False

name = "q5_scaling"
points = 1


@test_case(points=None, hidden=False)
def test_raw(np, wine_X, wine_pca_raw):
    assert wine_pca_raw is not None, "Fit a PCA with 2 components on wine_X and store it in wine_pca_raw."
    assert hasattr(wine_pca_raw, "components_"), "Call fit on wine_pca_raw."
    assert wine_pca_raw.components_.shape == (2, 13), f"wine_pca_raw has components_ of shape {wine_pca_raw.components_.shape}, expected (2, 13)."
    assert np.allclose(wine_pca_raw.mean_, np.mean(wine_X, axis=0)), "Fit wine_pca_raw on the original columns wine_X, without scaling."


@test_case(points=None, hidden=False)
def test_scaled_data(np, wine_X, wine_scaled):
    assert wine_scaled is not None, "Store the standardized columns in wine_scaled."
    values = np.asarray(wine_scaled, dtype=float)
    assert values.shape == np.shape(wine_X), f"wine_scaled has shape {values.shape}, expected {np.shape(wine_X)}."
    assert np.allclose(values.mean(axis=0), 0, atol=1e-6), "Each column of wine_scaled should have mean 0."
    assert np.allclose(values.std(axis=0), 1, atol=0.01), "Each column of wine_scaled should have standard deviation 1."


@test_case(points=None, hidden=False)
def test_scaled_pca(np, PCA, wine_scaled, wine_pca_scaled):
    assert wine_pca_scaled is not None, "Fit a PCA with 2 components on wine_scaled and store it in wine_pca_scaled."
    assert hasattr(wine_pca_scaled, "components_"), "Call fit on wine_pca_scaled."
    assert wine_pca_scaled.components_.shape == (2, 13), f"wine_pca_scaled has components_ of shape {wine_pca_scaled.components_.shape}, expected (2, 13)."
    assert np.allclose(wine_pca_scaled.mean_, 0, atol=1e-6), "Fit wine_pca_scaled on wine_scaled, not on the original columns."
    expected = PCA(n_components=2).fit(np.asarray(wine_scaled, dtype=float)).components_
    agreement = np.abs(np.sum(wine_pca_scaled.components_ * expected, axis=1))
    assert np.allclose(agreement, 1, atol=1e-4), "The components of wine_pca_scaled do not match a PCA fitted on wine_scaled."
