from otter.test_files import test_case

OK_FORMAT = False

name = "q5_eigenfaces"
points = 1


@test_case(points=None, hidden=False)
def test_fitted(np, face_pca, train_faces):
    assert hasattr(face_pca, "components_"), "Call face_pca.fit(train_faces)."
    assert face_pca.components_.shape == (20, 4096), f"components_ has shape {face_pca.components_.shape}, expected (20, 4096)."
    assert face_pca.n_samples_ == len(train_faces), "Fit face_pca on the training faces only, not on the held-out faces."
    assert np.allclose(face_pca.mean_, train_faces.mean(axis=0), atol=1e-6), "Pass the original pixel values of the training faces to fit."
