from otter.test_files import test_case

OK_FORMAT = False

name = "q8_recognition"
points = 1


def reference(PCA, KNeighborsClassifier, make_pipeline, train_faces, train_people, test_faces, test_people, k):
    model = make_pipeline(PCA(n_components=k, random_state=0), KNeighborsClassifier(n_neighbors=1))
    return model.fit(train_faces, train_people).score(test_faces, test_people)


@test_case(points=None, hidden=False)
def test_returns_accuracy(np, recognition_accuracy):
    result = recognition_accuracy(5)
    assert result is not None, "recognition_accuracy should return the accuracy."
    assert np.ndim(result) == 0, "recognition_accuracy should return a single number."
    assert 0 <= result <= 1, f"recognition_accuracy returned {result}, but accuracy is a fraction between 0 and 1."


@test_case(points=None, hidden=False)
def test_values(np, PCA, KNeighborsClassifier, make_pipeline, train_faces, train_people, test_faces, test_people, recognition_accuracy):
    data = (train_faces, train_people, test_faces, test_people)
    for k in [1, 5, 10]:
        expected = reference(PCA, KNeighborsClassifier, make_pipeline, *data, k)
        result = recognition_accuracy(k)
        assert result is not None, "recognition_accuracy should return the accuracy."
        assert np.isclose(result, expected, atol=0.03), f"recognition_accuracy({k}) returned {result:.3f}, expected {expected:.3f}. Fit on the training faces with k components and score on the held-out faces."
