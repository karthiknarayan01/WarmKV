import mlx.core as mx

import warmkv


def test_package_imports_and_mlx_can_compute():
    assert warmkv.__version__
    assert mx.sum(mx.array([1, 2, 3])).item() == 6
