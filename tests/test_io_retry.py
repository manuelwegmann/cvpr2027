"""Scan reads survive the shared filesystem's transient "file not found".

Jobs 6237/6238/6242/6248/6266 died on FileNotFoundError for scans that existed before and
after. The retry must ride out a transient failure, still fail on a file that is really
gone, and never retry an error that is not I/O.
"""

import numpy as np
import pytest
import torch

from rsqr_eval import _io


def _flaky(n_fail, exc=FileNotFoundError, value="ok"):
    calls = {"n": 0}

    def fn():
        calls["n"] += 1
        if calls["n"] <= n_fail:
            raise exc("No such file or directory: 'AC0000000.nii.gz'")
        return value
    return fn, calls


def test_transient_failure_is_retried_with_backoff(capsys):
    fn, calls = _flaky(2)
    waits = []
    assert _io.with_retry(fn, "scan", attempts=5, base_delay=2, sleep=waits.append) == "ok"
    assert calls["n"] == 3 and waits == [2, 4]
    assert capsys.readouterr().err.count("[io] read failed") == 2


def test_a_file_that_is_really_gone_still_fails():
    fn, calls = _flaky(99)
    with pytest.raises(FileNotFoundError):
        _io.with_retry(fn, "scan", attempts=4, base_delay=0, sleep=lambda s: None)
    assert calls["n"] == 4


def test_non_io_errors_are_not_retried():
    fn, calls = _flaky(1, exc=ValueError)
    with pytest.raises(ValueError):
        _io.with_retry(fn, "scan", attempts=5, base_delay=0, sleep=lambda s: None)
    assert calls["n"] == 1


def test_pillar0_getitem_survives_a_flaky_read(tmp_path, monkeypatch):
    """The real __getitem__ and `preprocess`, with rave's expensive steps stubbed out: one
    failed sitk.ReadImage (a RuntimeError, as SimpleITK raises it) must be retried rather than
    reach the DataLoader worker, and the volume must be the file's."""
    import nibabel as nib
    import SimpleITK as sitk                   # pinned requirements: not skippable
    from rsqr_eval.models import pillar0

    vol = np.arange(24, dtype=np.int16).reshape(2, 3, 4)
    path = tmp_path / "scan.nii.gz"
    nib.save(nib.Nifti1Image(vol, np.eye(4)), str(path))
    want = torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(str(path))).astype(np.float32))

    real_read, fails = sitk.ReadImage, {"n": 1}

    def flaky_read(p, *a, **k):
        if fails["n"]:
            fails["n"] -= 1
            # what SimpleITK really raises for an unreadable file: RuntimeError, not OSError
            raise RuntimeError(f'sitk::ERROR: The file "{p}" does not exist.')
        return real_read(p, *a, **k)

    class _Proc:
        def _process_volume(self, img, spacing):
            return sitk.GetArrayFromImage(img)

    monkeypatch.setattr(sitk, "ReadImage", flaky_read)
    monkeypatch.setattr(_io, "BASE_DELAY", 0.0)
    monkeypatch.setattr(pillar0, "_processor", lambda: _Proc())
    monkeypatch.setattr(pillar0, "hevc_roundtrip", lambda v: v)
    monkeypatch.setattr(pillar0, "_z_fit", lambda v: v)
    monkeypatch.setattr(pillar0, "to_channels", lambda v: v)
    monkeypatch.setattr(pillar0, "IMAGE_SIZE", tuple(want.shape))

    class _Index:
        samples = [(str(path),)]

        def __len__(self):
            return 1

    x, _ = pillar0._Pillar0Dataset(_Index())[0]
    assert fails["n"] == 0, "the flaky read was never hit"
    assert torch.equal(x, want)
