from otter.test_files import test_case

OK_FORMAT = False

name = "q4_variance"
points = 1


@test_case(points=None, hidden=False)
def test_fitted(np, data, data_pca):
    assert data_pca is not None, "Fit a PCA on data and store it in data_pca."
    assert hasattr(data_pca, "explained_variance_ratio_"), "Call data_pca.fit(data) before plotting."
    assert len(data_pca.explained_variance_ratio_) == data.shape[1], "Keep all components so the plots show every one of them."
    assert np.isclose(data_pca.explained_variance_ratio_.sum(), 1), "With all components kept, the explained variance ratios should add up to 1."


@test_case(points=None, hidden=False)
def test_count(np, data_pca, n_components_99):
    assert n_components_99 is not None, "Store the number of components in n_components_99."
    cumulative = np.cumsum(data_pca.explained_variance_ratio_)
    expected = int(np.argmax(cumulative >= 0.99)) + 1
    assert n_components_99 != expected - 1, "Count components, not indices: the first component has index 0."
    assert n_components_99 == expected, "n_components_99 should be the smallest number of components whose cumulative ratio reaches 0.99."
