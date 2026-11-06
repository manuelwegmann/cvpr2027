"""Pillar-0's input is the OFFICIAL preprocessing (METHOD A7), step by step.

Ported from the archive's tests/test_pillar0_rave.py (where the official pipeline lived beside
a reconstruction). rave and SimpleITK are pinned requirements here, so these tests are not
skippable: an environment without them must fail, not pass quietly.
"""

import json

import numpy as np
import torch

from rsqr_eval.models import pillar0 as P

# Independently typed from rave's ANATOMICAL_WINDOWS (center, width), in dict order.
EXPECTED = [("lung", -600, 1500), ("mediastinum", 50, 400), ("abdomen", 40, 400),
            ("liver", 80, 150), ("bone", 400, 1800), ("brain", 40, 80),
            ("subdural", 75, 215), ("stroke", 40, 40), ("temporal_bone", 600, 2800),
            ("soft_tissue", 50, 350)]


def test_the_reconstruction_is_gone_and_the_pins_are_the_verified_ones():
    for name in ("WINDOWS", "TARGET_SPACING", "_to_windows", "_resample_and_fit",
                 "IMAGE_MEAN"):
        assert not hasattr(P, name), name
    assert P.RAVE_COMMIT == "20adeb873021c864e9410fae8898b0c8da309769"
    # and the rave that is INSTALLED is that commit: steps 1-3 run its code, so another
    # commit could change resampling or fill values under every other test here
    from importlib.metadata import distribution
    url = json.loads(distribution("rad-vision-engine").read_text("direct_url.json"))["url"]
    assert P.RAVE_COMMIT in url, url
    assert (P.SPACING, P.TARGET_SLICES, P.HU_MIN, P.HU_MAX, P.Z_PAD_VALUE) == \
        (1.5, 384, -1024, 3071, -1024.0)


def test_channel_order_and_values():
    import rve
    assert rve.get_available_windows("CT") == [n for n, _, _ in EXPECTED] + ["minmax"]
    g = torch.Generator().manual_seed(0)
    hu = (torch.rand(8, 9, 10, generator=g) * 4095 - 1024).round()
    out = P.to_channels(hu)
    flipped = torch.flip(hu, dims=[0])
    for i, (_, c, w) in enumerate(EXPECTED):
        lo, hi = c - w / 2, c + w / 2
        ref = (flipped.clamp(lo, hi) - lo) / (hi - lo)       # [0, 1], no mean/std step
        assert torch.allclose(out[i], ref, atol=1e-5), EXPECTED[i][0]
    mm = (flipped - flipped.min()) / (flipped.max() - flipped.min())
    assert torch.allclose(out[10], mm, atol=1e-5)


def test_hevc_roundtrip_is_a_10bit_clip():
    hu = np.arange(-2000, 4000, dtype=np.int16)
    out = P.hevc_roundtrip(hu)
    assert out.dtype == np.int16
    assert out.min() == P.HU_MIN and out.max() <= P.HU_MAX
    inside = (hu >= P.HU_MIN) & (hu <= P.HU_MAX)
    assert np.abs(out[inside].astype(int) - hu[inside]).max() <= 5    # one 10-bit level ~4 HU
    assert len(np.unique(out)) <= 1024
    # the decoder replicates the top bits into the low ones, so both ends of the HU map come
    # back exactly (without it 3071 would read 3067)
    assert out[hu == P.HU_MAX][0] == P.HU_MAX and out[hu == P.HU_MIN][0] == P.HU_MIN


def test_z_fit_pads_with_air_and_crops_centre():
    short = torch.zeros(380, 4, 4)
    out = P._z_fit(short)
    assert out.shape[0] == 384 and out[0, 0, 0] == -1024 and out[2, 0, 0] == 0
    assert out[-3, 0, 0] == 0 and out[-1, 0, 0] == -1024        # 2 before, 2 after
    tall = torch.arange(400.0)[:, None, None].expand(400, 2, 2)
    assert P._z_fit(tall)[0, 0, 0] == 8          # (400 - 384) // 2
    assert P._z_fit(torch.ones(384, 2, 2)).equal(torch.ones(384, 2, 2))


def test_preprocess_end_to_end(tmp_path):
    import nibabel as nib
    import SimpleITK as sitk
    rng = np.random.default_rng(0)
    # 160 slices at 2.5 mm -> 267 at 1.5 mm: tall enough that any Z crop below 2048 slices
    # (rave's release slice selection for abdomen CT) would show
    data = rng.integers(-1000, 1500, (40, 36, 160)).astype(np.int16)
    aff = np.diag([-2.5, -2.5, 2.5, 1.0])               # LAS like the Merlin files, 2.5 mm
    path = str(tmp_path / "s.nii.gz")
    nib.save(nib.Nifti1Image(data, aff), path)
    v = P.preprocess(path)
    assert v.shape == (P.IN_CHANS, *P.IMAGE_SIZE) and v.dtype == torch.float32
    assert torch.isfinite(v).all()
    # both Z ends are -1024 HU padding; the lung window is [-1350, 150]
    lung_pad = (-1024 + 1350) / 1500
    assert abs(float(v[0, 0, 0, 0]) - lung_pad) < 1e-4
    assert abs(float(v[0, -1, 0, 0]) - lung_pad) < 1e-4
    tissue = [z for z in range(384)
              if not torch.allclose(v[0, z], torch.full_like(v[0, z], lung_pad))]
    # _z_fit pads 58 slices before and 59 after (centred, odd remainder after); step 6 then
    # flips Z, so the tissue starts at slice 59
    assert len(tissue) == 267 and tissue == list(range(59, 59 + 267))
    # and it is exactly the composition of the documented steps, none skipped
    img = sitk.ReadImage(path)
    vol = P._processor()._process_volume(img, np.array(img.GetSpacing()))
    want = P.to_channels(P._z_fit(torch.from_numpy(P.hevc_roundtrip(vol).astype(np.float32))))
    assert torch.equal(v, want)
