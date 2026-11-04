# data/: what goes here and how to get it

Everything the code reads as **input** lives under this directory, and nothing else does.
Code never writes here; outputs go to `runs/`. Only this README and `checksums.sha256` are
committed; everything else in `data/` is gitignored.

The location can be moved, e.g. to a large scratch filesystem: either replace `data/` with
a symlink, or set `RSQR_DATA=/path/to/data` (`rsqr_eval/data/paths.py`). The layout below stays the
same either way.

Run every command below **from the repository root**, on a machine with internet access (a
login node). Compute nodes never download anything. With `RSQR_DATA` set, replace `data/`
in the commands by `"$RSQR_DATA"`.

## Layout

```
data/
├── README.md, checksums.sha256          (committed)
├── merlin/                              Merlin Abdominal CT Dataset, as downloaded
│   ├── merlin_data/                     one CT volume per scan: <study id>.nii.gz
│   ├── reports_final.xlsx               report findings + Merlin's own train/val/test split
│   ├── zero_shot_findings_disease_cls.csv   labels: 1 positive, 0 negative, -1 not determinable
│   │                                    (masked; not simply missing: see METHOD A5/A6)
│   ├── metadata.csv                     demographics + acquisition parameters
│   ├── five_years_disease_task.csv      present, unused
│   └── README.md                        Merlin's own README, unused
├── stl10/
│   └── stl10_binary/                    torchvision's STL-10 format
├── checkpoints/
│   └── Pillar0-AbdomenCT/               Hugging Face snapshot, pinned revision
└── torch_home/
    └── hub/checkpoints/                 torchvision ImageNet weights (ResNet18, ViT-B/16)
```

## 1. Merlin Abdominal CT Dataset (~25.5k scans, ~3 TB)

- **Access:** hosted by the Stanford AIMI Center behind a data-use agreement
  (non-commercial research only). Request it at
  https://stanfordaimi.azurewebsites.net/datasets/60b9c7ff-877b-48ce-96c3-0194c8205c40.
  Approval comes with a personal Azure Blob Storage URL. Official instructions:
  https://github.com/StanfordMIMI/Merlin/blob/main/documentation/download.md
- **Download** with AzCopy
  (https://learn.microsoft.com/en-us/azure/storage/common/storage-use-azcopy-v10). The
  download arrives as a folder `merlinabdominalctdataset/`; its *contents* go into
  `data/merlin/`:

  ```bash
  azcopy cp --recursive "<YOUR_BLOB_URL>" data/
  mv data/merlinabdominalctdataset data/merlin
  ```
- **Size:** the official docs don't state it. On the old cluster, 5,097 volumes hold 597 GB
  (~117 MB each; 647 GiB of disk use there), so the full 25,494 scans come to roughly 3 TB.
  Check free space first.
- **Never commit or push any of it.** The data-use agreement forbids redistribution.
- **File names:** Merlin's docs say `.nii`, but the copy used so far has gzipped `.nii.gz`
  files named by study id (`<study id>.nii.gz`). The scan index
  (`rsqr_eval/data/merlin_index.py`) accepts both.

## 2. STL-10 (public, ~2.6 GB archive)

```bash
python -c "from torchvision import datasets as d; d.STL10('data/stl10', split='train', download=True); d.STL10('data/stl10', split='test', download=True)"
rm data/stl10/stl10_binary.tar.gz          # optional, once extracted
```

torchvision checks the archive's md5 (`91f7769df0f17e558f3565bffb0c7dfb`) while
downloading. The large `unlabeled_X.bin` (2.8 GB) is not used and may be deleted.

## 3. ImageNet teacher weights for STL-10 (public)

```bash
TORCH_HOME=data/torch_home python -c "from torchvision import models as m; m.resnet18(weights=m.ResNet18_Weights.IMAGENET1K_V1); m.vit_b_16(weights=m.ViT_B_16_Weights.IMAGENET1K_V1)"
```

torchvision verifies each file against the hash prefix in its name (`resnet18-f37072fd.pth`,
`vit_b_16-c867db91.pth`). The ViT runs as a `timm` architecture carrying these torchvision
weights, so `timm` downloads nothing.

## 4. Pillar-0 checkpoint (gated, pinned revision)

1. Log in at https://huggingface.co/YalaLab/Pillar0-AbdomenCT and accept the access terms.
   The model license is ecl-2.0.
2. `hf auth login` with an access token (huggingface_hub ≥ 1.0 provides the `hf` command).
3. Download the **exact revision** used so far:

```bash
hf download YalaLab/Pillar0-AbdomenCT \
    --revision d73d111bb278b3f6411f3c8e72c7e6f8a5fb1bb8 \
    --local-dir data/checkpoints/Pillar0-AbdomenCT
```

The snapshot includes YalaLab's model code (`multimodal_msa.py` etc.). The adapter loads
it from this folder (and writes nothing there). It is their code, so it is not copied into this
repository.

**Fallback:** copy the 411 MB folder from the old cluster with `rsync`. The checksums
below prove whether it is byte-identical.

## Verify

```bash
cd data && sha256sum -c checksums.sha256 && cd ..
```

This covers the Pillar-0 checkpoint and model code, the two ImageNet weight files, the
STL-10 files used, and the four Merlin tables. The Merlin volumes are too many to
checksum; `python -m rsqr_eval.check_data` counts them, matches them
against the tables and opens a sample.

**On the Merlin tables:** their checksums record the versions used on the old cluster. A
mismatch after a fresh download means Stanford has updated the tables. That is not
necessarily wrong, but it changes labels or reports, so stop and look before using them.

## Hendrix: data/ as a symlink farm (step-5 testing only)

On the old cluster the files are not in this layout, and nothing is downloaded there. To
test the own Merlin index and `check_data` on Hendrix, build the layout from symlinks and
point `data/` (or `RSQR_DATA`) at it:

```
data/merlin/merlin_data                  -> /home/nlr950/Dir/CT-CLIP/data/merlin_data
data/merlin/reports_final.xlsx           -> /home/nlr950/Dir/CT-CLIP/data/reports_final.xlsx
data/merlin/zero_shot_findings_disease_cls.csv -> /home/nlr950/Dir/CT-CLIP/data/zero_shot_findings_disease_cls.csv
data/merlin/metadata.csv                 -> /home/nlr950/Dir/CT-CLIP/data/metadata.csv
data/merlin/five_years_disease_task.csv  -> /home/nlr950/Dir/CT-CLIP/data/five_years_disease_task.csv
data/stl10/stl10_binary                  -> /home/nlr950/Dir/qit/data/stl10/stl10_binary
data/checkpoints/Pillar0-AbdomenCT       -> /home/nlr950/Dir/rsqr/checkpoints/Pillar0-AbdomenCT
data/torch_home/hub/checkpoints          -> ~/.cache/torch/hub/checkpoints
```

That `merlin_data/` holds 5,099 entries: the 5,097 `*.nii.gz` volumes plus two folders that
are not volumes (`teacher_cache/`, `teacher_features_all/`). The index must ignore them.
