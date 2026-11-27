import mlx.core as mx
import pytest

from core.runtime.loading import read_header, stream_tensors


class CountingFile:
    """Wraps a file and records the size of every read."""

    def __init__(self, f):
        self.f, self.reads = f, []

    def seek(self, position):
        return self.f.seek(position)

    def read(self, n):
        data = self.f.read(n)
        self.reads.append(len(data))
        return data


@pytest.fixture
def weights(tmp_path):
    arrays = {
        "a.weight": mx.random.normal((7, 33)).astype(mx.bfloat16),
        "b.weight": mx.random.randint(0, 2**31, (64, 5)).astype(mx.uint32),
        "skipped.weight": mx.random.normal((300, 9)),
        "c.bias": mx.random.normal((11,)),
        "d.weight": mx.random.normal((40, 40)).astype(mx.float16),
    }
    path = tmp_path / "model.safetensors"
    mx.save_safetensors(str(path), arrays)
    return path, arrays


@pytest.mark.parametrize("chunk_bytes", [64, 1000, 1 << 20])
def test_streams_the_wanted_tensors_bit_for_bit(weights, chunk_bytes):
    path, arrays = weights
    wanted = {name: name for name in arrays if name != "skipped.weight"}
    with open(path, "rb") as raw:
        base, tensors = read_header(raw)
        f = CountingFile(raw)
        got = {name: array for name, array, _ in stream_tensors(f, base, tensors, wanted, chunk_bytes)}

    assert set(got) == set(wanted)
    for name, array in got.items():
        assert array.dtype == arrays[name].dtype and array.shape == arrays[name].shape
        assert mx.array_equal(array.view(mx.uint8), arrays[name].view(mx.uint8))
    assert max(f.reads) <= chunk_bytes


def test_reports_every_byte_it_fetched(weights):
    path, arrays = weights
    with open(path, "rb") as raw:
        base, tensors = read_header(raw)
        f = CountingFile(raw)
        fetched = sum(n for _, _, n in stream_tensors(f, base, tensors, dict.fromkeys(arrays), 256))
    assert fetched == sum(f.reads)


def test_does_not_fetch_tensors_the_model_skips(weights):
    path, arrays = weights
    with open(path, "rb") as raw:
        base, tensors = read_header(raw)
        f = CountingFile(raw)
        list(stream_tensors(f, base, tensors, {"c.bias": "c.bias"}, 64))
    assert sum(f.reads) < arrays["skipped.weight"].nbytes


def test_fails_on_a_truncated_file(weights):
    path, arrays = weights
    data = path.read_bytes()
    path.write_bytes(data[: len(data) - 100])
    with open(path, "rb") as f:
        base, tensors = read_header(f)
        with pytest.raises(EOFError):
            list(stream_tensors(f, base, tensors, dict.fromkeys(arrays), 256))
