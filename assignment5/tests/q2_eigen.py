from otter.test_files import test_case

OK_FORMAT = False

name = "q2_eigen"
points = 1


@test_case(points=None, hidden=False)
def test_shapes(np, W, V):
    assert W is not None and V is not None, "Compute W and V with np.linalg.eigh."
    assert np.shape(W) == (3,), f"W has shape {np.shape(W)}, expected (3,): one eigenvalue per measurement."
    assert np.shape(V) == (3, 3), f"V has shape {np.shape(V)}, expected (3, 3)."


@test_case(points=None, hidden=False)
def test_eigenpairs(np, sigma, W, V):
    W, V = np.asarray(W), np.asarray(V)
    assert np.all(np.diff(W) >= 0), "Keep the eigenvalues in the ascending order that np.linalg.eigh returns."
    assert np.allclose(V.T @ V, np.eye(3)), "The eigenvectors should have unit length and be orthogonal."
    assert np.allclose(sigma @ V, V * W), "Each column of V should be an eigenvector of sigma, with the matching eigenvalue in W."
