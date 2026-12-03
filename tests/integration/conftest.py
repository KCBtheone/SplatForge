import pytest
import torch

from splatforge.studio import native_kernels


@pytest.fixture
def studio_cuda_launches(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("Studio CUDA kernels require an NVIDIA GPU and CUDA PyTorch")
    pytest.importorskip("cupy")
    launches = set()
    launch = native_kernels._launch

    def record(name, count, like, *args, **kwargs):
        launch(name, count, like, *args, **kwargs)
        if count:
            launches.add(name)

    monkeypatch.setattr(native_kernels, "_launch", record)
    return launches
