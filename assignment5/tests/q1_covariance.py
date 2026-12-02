from otter.test_files import test_case

OK_FORMAT = False

name = "q1_covariance"
points = 1


@test_case(points=None, hidden=False)
def test_covariance(np, X, sigma):
    assert sigma is not None, "Compute the covariance matrix and store it in sigma."
    sigma = np.asarray(sigma)
    assert sigma.shape == (3, 3), f"sigma has shape {sigma.shape}, expected (3, 3): np.cov treats rows as variables, so pass X.T or set rowvar=False."
    assert np.allclose(sigma, sigma.T), "A covariance matrix is symmetric."
    assert np.allclose(sigma, np.cov(X, rowvar=False)), "Compute the covariance of the centered data X, dividing by n - 1."
