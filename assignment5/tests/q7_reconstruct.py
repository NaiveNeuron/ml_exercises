from otter.test_files import test_case

OK_FORMAT = False

name = "q7_reconstruct"
points = 1


@test_case(points=None, hidden=False)
def test_shape(np, face_pca, test_faces, reconstruct):
    sample = test_faces[:3].copy()
    result = reconstruct(face_pca, sample, 5)
    assert result is not None, "reconstruct should return the reconstructed faces."
    assert np.shape(result) == sample.shape, f"reconstruct returned shape {np.shape(result)}, expected {sample.shape}."
    assert np.array_equal(sample, test_faces[:3]), "reconstruct should not modify the input faces."


@test_case(points=None, hidden=False)
def test_extremes(np, face_pca, test_faces, reconstruct):
    sample = test_faces[:3]
    assert np.allclose(reconstruct(face_pca, sample, 0), np.broadcast_to(face_pca.mean_, sample.shape), atol=1e-5), "With k = 0, every reconstruction should be the training mean face."
    assert np.allclose(reconstruct(face_pca, sample, 20), face_pca.inverse_transform(face_pca.transform(sample)), atol=1e-5), "With k = 20, use all scores."


@test_case(points=None, hidden=False)
def test_partial(np, face_pca, test_faces, reconstruct):
    sample = test_faces[:3]
    scores = face_pca.transform(sample)
    expected = face_pca.mean_ + scores[:, :5] @ face_pca.components_[:5]
    assert np.allclose(reconstruct(face_pca, sample, 5), expected, atol=1e-5), "With k = 5, keep the first 5 scores and set the rest to zero."
