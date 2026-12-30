import ml_sentinel


def test_public_names_exist():
    for name in ml_sentinel.__all__:
        assert hasattr(ml_sentinel, name)
