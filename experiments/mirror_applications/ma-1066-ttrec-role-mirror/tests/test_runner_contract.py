"""CPU-only adapter checks. No dataset, CUDA build or model fitting."""
import importlib.util
from pathlib import Path
import sys
import types

import pytest
import torch
from torch import nn

SOURCE = Path(__file__).resolve().parents[1] / "source"
sys.path.insert(0, str(SOURCE))
import train


class Bag(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("sentinel", torch.ones(1))

    def forward(self, ids, offsets):
        assert offsets.device == ids.device
        assert offsets.dtype == torch.long
        assert torch.equal(offsets, torch.arange(len(ids) + 1))
        return ids[:, None].expand(-1, train.D).float()


@pytest.mark.parametrize("values", [[27], [8, 7, 8, 5], list(range(4096))])
def test_full_range_and_order(monkeypatch, values):
    monkeypatch.setattr(train, "make_tt", lambda *_: Bag())
    model = train.TTRecRoleModel("shared_tt", "cpu")
    ids = torch.tensor(values)
    assert torch.equal(model.lookup(model.shared_tt, ids)[:, 0], ids)


@pytest.mark.parametrize("method", train.METHODS)
def test_whole_model_on_requested_device(monkeypatch, method):
    monkeypatch.setattr(train, "make_tt", lambda *_: Bag())
    # A CPU host can catch a forgotten .to() via PyTorch's allocation-free meta device.
    model = train.TTRecRoleModel(method, "meta")
    assert all(t.device.type == "meta" for t in model.state_dict().values())


def test_role_boundaries_and_invalid_bags(monkeypatch):
    monkeypatch.setattr(train, "make_tt", lambda *_: Bag())
    model = train.TTRecRoleModel("shared_tt_mirror", "cpu")
    u, i = torch.tensor([1, train.NU, 1]), torch.tensor([1, 1, train.NI])
    assert torch.equal(model.embed(u, i, 0)[:, 0], u - 1)
    assert torch.equal(model.embed(u, i, 1)[:, 0], i - 1 + train.NU)
    for bad in (torch.tensor([]), u[:, None]):
        with pytest.raises(ValueError):
            model.lookup(model.shared_tt, bad)
    with pytest.raises(RuntimeError, match="unexpected TT bag output"):
        model.lookup(lambda *_: torch.zeros(2, train.D), u)


def test_real_python_wrapper_with_stubbed_kernels(monkeypatch):
    # Exercise the unmodified upstream single-table forward and TTLookupFunction.
    ext = types.ModuleType("tt_embeddings")
    def preprocess(ids, offsets, tables, *_):
        assert tables == 1 and offsets[-1] == len(ids)
        rows = torch.arange(len(offsets) - 1).repeat_interleave(offsets.diff())
        return ids, rows, torch.zeros_like(rows), len(ids), None

    def forward(batch, tables, count, dim, p, q, ranks, L, nnz, ids, rows, table, cores):
        assert count == nnz == ids.numel()
        result = torch.zeros((tables, count, dim))
        result[table, rows] = ids[:, None].float()
        return result

    ext.preprocess_indices_sync = preprocess
    ext.tt_forward = forward
    monkeypatch.setitem(sys.modules, "tt_embeddings", ext)
    spec = importlib.util.spec_from_file_location("fbtt_under_test", train.VENDOR / "tt_embeddings_ops.py")
    vendor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vendor)
    # Skip the CUDA-only constructor. Attributes consumed by forward are explicit.
    table = vendor.TTEmbeddingBag.__new__(vendor.TTEmbeddingBag)
    nn.Module.__init__(table)
    table.num_tables, table.embedding_dim = 1, train.D
    table.use_cache, table.warmup, table.sparse = False, True, False
    table.tt_p_shapes, table.tt_q_shapes, table.tt_ranks = [22]*3, [4, 4, 2], [1, 16, 16, 1]
    table.tt_cores, table.L = [torch.ones(1)], torch.tensor([484, 22, 1])
    table.optimizer_state, table.optimizer, table.learning_rate, table.eps = [], vendor.OptimType.SGD, 0.1, 1e-10
    table.hashtbl = table.cache_state = torch.empty(0, dtype=torch.long)
    table.cache_optimizer_state = table.cache_weight = None
    ids = torch.tensor([0, 5, 5, train.N - 1])
    result = train.TTRecRoleModel.lookup(None, table, ids)
    assert torch.equal(result[:, 0], ids)


def test_no_archive_or_audit_marker_on_retired_data(monkeypatch, tmp_path):
    monkeypatch.setattr(train, "RUNS", tmp_path)
    monkeypatch.setattr(train, "acquire_archive", lambda: pytest.fail("reached dataset"))
    with pytest.raises(RuntimeError, match="retired"):
        train.run_audit()
    with pytest.raises(RuntimeError, match="retired"):
        train.read_rows(True)
    assert not list(tmp_path.iterdir())


def test_cpu_dev_guard_precedes_download(monkeypatch):
    monkeypatch.setattr(train.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(train, "acquire_archive", lambda: pytest.fail("reached dataset"))
    with pytest.raises(RuntimeError, match="requires a reviewed CUDA"):
        train.run_dev()

def test_freeze_rejects_modified_helpers(monkeypatch, tmp_path):
    import hashlib
    import json
    import shutil

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    monkeypatch.setattr(train, "ROOT", tmp_path)
    monkeypatch.setattr(train, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(train, "VENDOR", tmp_path / "vendor")
    monkeypatch.setattr(train.torch.cuda, "get_device_name", lambda _: "test")
    (tmp_path / "source").mkdir()
    train.RUNS.mkdir()
    train.VENDOR.mkdir()
    keys = {"runner": "train.py", "views": "views.py", "freeze": "freeze.py", "bootstrap": "bootstrap_tt.py"}
    f = dict(audit_opened=False, gpu_model="test", cuda_version=torch.version.cuda, torch_version=torch.__version__)
    for key, filename in keys.items():
        path = tmp_path / "source" / filename
        shutil.copyfile(SOURCE / filename, path)
        f[key + "_sha256"] = digest(path)
    (train.VENDOR / "__pycache__").mkdir()
    (train.VENDOR / "__pycache__" / "local.pyc").write_bytes(b"ignored bytecode")
    for key, path in [("protocol", tmp_path / "PROTOCOL.json"),
                      ("selection", train.RUNS / "DEVELOPMENT_SELECTION.json"),
                      ("tt_ops", train.VENDOR / "tt_embeddings_ops.py"),
                      ("tt_cuda", train.VENDOR / "tt_embeddings_cuda.cu")]:
        path.write_bytes(b"")
        f[key + "_sha256"] = digest(path)
    f["vendor_tree_sha256"] = hashlib.sha256(b"tt_embeddings_cuda.cu\x00tt_embeddings_ops.py\x00").hexdigest()
    (tmp_path / "FRESH_FREEZE.json").write_text(json.dumps(f))
    assert train.load_freeze() == f
    for key, filename in keys.items():
        path = tmp_path / "source" / filename
        path.write_bytes(b"changed")
        with pytest.raises(ValueError, match=key + "_sha256"):
            train.load_freeze()
        shutil.copyfile(SOURCE / filename, path)
