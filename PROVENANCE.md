# Provenance of the copied files

Every file below was copied **byte for byte** on 2026-10-21 from the archive `/home/nlr950/Dir/rsqr`, at commit `86f5fb8`. Its working tree was clean when last checked (2026-10-20); it was not re-checked at copy time, because Claude runs no git commands. Timestamps are preserved. The sha256 is the same in source and copy; this was checked after copying.

The only exception is `.gitignore`: it was copied, then had a clearly marked block appended (the anchored data rule). Its sha256 below is of the archive original.

The table records the step-2 snapshot only (the first commit). Later units change or delete files; they are recorded in PORTING.md, "Step 3 progress", and rows for deleted files are marked here.

Status (see PORTING.md, approved group by group with the user on 2026-10-21):
- **keep**: no planned change.
- **keep-trim**: changed in later commits, per PORTING_trims.md.
- **temporary**: copied only so the snapshot imports; deleted in a later commit.

Three **keep** files may still change as a side effect of other items (PORTING.md, PORTING_trims.md): `tests/test_decomp.py` (the decomp trims), `tests/_fixtures/tiny_backbone.py` (B1b) and `tests/test_stats.py` (if `stats.benjamini_hochberg` is trimmed).

Files written new in this repo (not copies): CLAUDE.md, METHOD.md, PORTING.md, PORTING_trims.md, PROVENANCE.md, ROADMAP.md (added with R2), data/README.md, data/checksums.sha256.

| File | Status | sha256 |
|---|---|---|
| `.gitignore` | keep-trim | `7704f83ada655170a5b5a0e5a97e8ed6acd26a7f64be19c22c16ac8390b02054` |
| `LICENSE` | keep | `4de2530449359a8f8418f2175f1c656966e6710a8d21405ec4f2629a16e32d9b` |
| `README.md` | keep-trim | `2300124cd24241cea12d4f1db9a6f5e54d2b6909fda0ff8b4435d2c63b9482f5` |
| `examples/pillar0_finetune_seeds.sh` | keep-trim | `afa4c119b240c48c06c5671da495871c313086fbf09023307a607645133ee134` |
| `examples/pillar0_seeds.sh` | keep-trim | `8624d195a5f651729594e4fcafe416b4037f467d95eb4a917689b6d3d62f8138` |
| `examples/pillar0_seeds_extract.sh` | keep-trim | `333a0734340472dd5de17201f73838b8f9a2e10edc8c9e8ddbca181afda5e586` |
| `examples/pillar0_seeds_report.sh` | keep-trim | `ff30c66100cae9a5b04d8d9043af168394a015ad1d1de9e231d22a105bd34f9a` |
| `pyproject.toml` | keep-trim | `175b22312b246fbc9a4b075ad5375516df5dda62504029033f5b45f07ef49481` |
| `rsqr/__init__.py` | keep-trim | `86cc6266905be6edea59b800e27f7dad1b9233cabe0559607bd07bc34dc8c0fa` |
| `rsqr/_provenance.py` | keep | `48572d75ef7cf119041e4e0122e866523f23fe2ad1ec5f1cd914a435c041d633` |
| `rsqr/_quant.py` | keep-trim; **deleted in R2** | `e3687c38d00836e969a3db931d11ddf43e8e844240ac94f77889e63db1b4a6ac` |
| `rsqr/fit.py` | keep-trim | `00b2d10897535380e5914cfd3b16e88be6af663a7d3b9977a0d5e22b3bc502db` |
| `rsqr/ptq.py` | keep-trim | `61317005e758fea0a711f8a7d1b5b316047fe32e03b1c1d07284d5514da4ba1e` |
| `rsqr_eval/__init__.py` | keep | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `rsqr_eval/_analysis.py` | keep-trim | `5d91ff529ddf520d1267425da27f04d5e07d12f1e373ac6b9b5c0a7fe259bf8d` |
| `rsqr_eval/_io.py` | keep-trim | `918cf330d9f18f530fb101229a7bb09877613ec65cc8a6c470cc38fdb6b57b2f` |
| `rsqr_eval/_probe_rank.py` | keep-trim | `f5a129a9ff242cd5e92ce579cfa38ec516b8cc5eca3318c307d6b93590e25c97` |
| `rsqr_eval/_slurm.py` | keep-trim | `2dabb2c0965d7a3a23de31e39d6dc89458479204a191f4e4bb6abb32e544fd13` |
| `rsqr_eval/analyze.py` | keep-trim | `8759763578cdb01443f63296fea68e3f01c2f8adb6da351049f488b3f7787710` |
| `rsqr_eval/analyze_cls.py` | keep-trim | `7209e5781b2a54b9de2405aab8ac5e2144b0c30246446e60a85e2fc8ee057acf` |
| `rsqr_eval/analyze_ft.py` | keep-trim | `4887e338145973a17c6eafe6f8e54dd495b5b5be92faa8ea758b267535ded24d` |
| `rsqr_eval/analyze_wonly.py` | temporary; **deleted in R4** | `75c9129ef33dfa992cf3a5d55bade7738d9873928e4d374892b749eaaf62a0da` |
| `rsqr_eval/audit_labels.py` | keep-trim | `5186cbd198043f7ecaa76b47e29a4fab57a510477a86acf209649062386d1f8a` |
| `rsqr_eval/decomp.py` | keep-trim | `d94ea7e27b50b04fd46565a353fbd8a1c1b2399b5ab7cc574960d17fc6c7c6c2` |
| `rsqr_eval/embed.py` | temporary; **deleted in R9** | `b037a2168508691f6347d53b0332dfecc734c7a83accf254fed27b2976f46b1e` |
| `rsqr_eval/embed_cls.py` | temporary; **deleted in R9** | `b8d38d5c83243404b64071491d99acc4f9e7c9c8fee89ab293c19fe8558a0a04` |
| `rsqr_eval/extract.py` | keep-trim | `ec63cc20e307673305c1e9d7634cd3e2a30e465571c34d67fa7f9b02f3ca0b01` |
| `rsqr_eval/figures.py` | keep-trim | `afab2e12aeb19b0c185694511b7d2852cbdf36f8bfaf819397db06a7a65c15dd` |
| `rsqr_eval/finetune.py` | keep-trim | `ff737e1d367e16286736083085d229b6bbf7de20965469a0e49b52ccb49ce9d7` |
| `rsqr_eval/fit_head.py` | keep-trim | `0fd8c0d00571aafb0ed4f390d66818558a93ff932ffa4f89fe022877370ed3a1` |
| `rsqr_eval/fold_bn.py` | keep-trim | `31097c49a269a4837e844548f26e087e0665e06ca2bcbbeca2d45356e63fbecc` |
| `rsqr_eval/ft_seeds_report.py` | keep-trim | `715c3600c2d779f81ffce5c5acd3a36a32446aa319eba84629e679bad8306c9e` |
| `rsqr_eval/labels.py` | keep-trim | `f2297dd1245e5111cbb05592d3eddf17c4729ef15acb95c609b9be4f07d12d5c` |
| `rsqr_eval/marginals.py` | keep-trim | `9d4070adef75ed7715c2b3fce71df9a023bfcc1b85b2796acb7d4456baa467eb` |
| `rsqr_eval/mem_probe.py` | keep-trim | `e2340dd61a23ca6afc87b424d8535d666e00e4ac6140a9b07bc5aa5e3c06f99a` |
| `rsqr_eval/merge_features.py` | keep-trim | `2760ce76a228fa677df49f0565dfb860b38fda9c01af03656ded52e94b879857` |
| `rsqr_eval/models/__init__.py` | keep-trim | `6e36ec9c0bb870f867bf675f2a8660bf4287ab61a8158d928d91c5870b8d5589` |
| `rsqr_eval/models/_vision.py` | keep-trim | `7940bc48a1dce3d553c85f18f77618536b6c0b1712993bbe88568462ded7e281` |
| `rsqr_eval/models/ctclip.py` | temporary | `1b9fca4dd50027cd5cf23757fe37b9447def5ab04aa3e001f5f5271fe097f988` |
| `rsqr_eval/models/pillar0.py` | keep-trim | `83ef71df8025e1c0c68b45b4a91a966ec744d92f40bdaf96e2c8a6bbdb5d6dc8` |
| `rsqr_eval/models/stl10_resnet18.py` | keep-trim | `fae03479b09a50522d2d113d7c7d99d347e1cbb78b05744aed0f33b669a5f5e8` |
| `rsqr_eval/models/stl10_vit_b16.py` | keep-trim | `a7d5b75e509bc441e7e1aa0b7b567206cb97cd15c5564995a9c99e033ddf8e53` |
| `rsqr_eval/plot_ft.py` | keep-trim | `1db65ae7eac1a9186c72af63569e04d63e853de24b846bcc79ad67c56089f2eb` |
| `rsqr_eval/plot_ft_seeds.py` | keep-trim | `fff0e626f6125491189343820c732614eb7b22ecd70e6bd10530506c284f0a25` |
| `rsqr_eval/probe_rank.py` | temporary; **deleted in R9** | `0f0384a3b3fa5d170baf76250604c0f1ada3067c553f564a2353ddc2f3e5547f` |
| `rsqr_eval/probe_rank_cls.py` | keep-trim | `b50dddaa46806bfb0bb3253d1c748351f7507ccc5cc814ebdbf3b337bfa13762` |
| `rsqr_eval/probe_rank_grid.py` | keep-trim | `0512b6f105ac9cb276e3d709d5de858758e7e625eb3ead8b776eb2f7dbd0e7f9` |
| `rsqr_eval/probing.py` | keep | `d5d63c1adeb7c1005928384757e0234b6c80ace01f92e532c2e2d303346e6113` |
| `rsqr_eval/seeds_report.py` | keep-trim | `43dfb2711d76b212d0d2d781bbc7d1e1eba6ed690a8a74c91b08c9a721afe447` |
| `rsqr_eval/spectrum.py` | keep-trim | `bfea5abcf66800101004b8123d473510cb41642f88344e962d415a40d8b165df` |
| `rsqr_eval/splits.py` | keep-trim | `b542914b4ec769dc6de5f49f536f23e27e95d77a9b677323494d8d77c918c85a` |
| `rsqr_eval/stats.py` | keep | `0818316d3fad084859d1cbeff052b14382033e0a4441fa161599bede2833ac32` |
| `rsqr_eval/train.py` | keep-trim | `1777c4487ce46ba93f8cbb36d65598aea3bad3b4c41fbe5627f29c36b6c9cd4e` |
| `rsqr_eval/verify_quant.py` | keep-trim | `41e80283447d1d3ca6fa7950c54a28e7a6b8f9a5f27ce7e1ee17735bf01a89bf` |
| `tests/_fixtures/__init__.py` | keep | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `tests/_fixtures/tiny_backbone.py` | keep | `8c3e585c2e6af7d74643b3777e28f489bd850407b111b511dcd41a9bfa589457` |
| `tests/test_analysis.py` | keep-trim | `a00ce0eb6c45df944541cf7c8810cccad39c082aef2d3bf5916e141cd661f4e7` |
| `tests/test_attn_probs_linear.py` | keep-trim | `47442e6146eecbd924ae11599051f3f0562218b183596aa4b73e0f62ff71e917` |
| `tests/test_bn_fold_published.py` | keep-trim | `0697221d1600bc9970cf0c5238abcdb68e671d13a5c86c573c038071d7486296` |
| `tests/test_decomp.py` | keep | `6b24fd28c0e181f25f8be0a801c123bd937840bd6b098bf0af52ad050dc8612a` |
| `tests/test_finetune.py` | keep-trim | `a65fb8261815efd0d0a92cc205ee693169ecc4cdfd5987f7bd39d0a24d590b2c` |
| `tests/test_fit.py` | keep-trim | `5d42cb2fb67b8fccc3110353cef6a4f9904199bea4992913bdfae1e914105e79` |
| `tests/test_frozen_transfer.py` | keep-trim | `53afd613eed1b736d46501a13e963d2937f5092f35c64b4aabe03a1fc1c3a40a` |
| `tests/test_ft_seeds_report.py` | keep-trim | `dac30ec6603cb41421876489ad8100605023cdb4b08db4bf5915cd1a36a733f3` |
| `tests/test_integration.py` | keep-trim | `cde52b25a5f0ab854b51f254f81c6d68260d8eb744a4e61f1fe56b65001b0e56` |
| `tests/test_io_retry.py` | keep-trim | `d0779cc2bfebc6e9e5e5aac5007ee48853d007f8c968630deb10fda1e7e775ec` |
| `tests/test_marginals.py` | keep-trim | `b3d0a4894e0fa9d0d86f40d6b3a744ce5d69a697a1005413f6c6d67d4c53e697` |
| `tests/test_probe_rank.py` | keep-trim | `b3a0813a57896d8d9c3920eff432b6a817c7a346740ea59e82f22f28b8dbdc8b` |
| `tests/test_probe_rank_cls.py` | keep-trim | `3a5dca3d0f81049f7047a4d73a8960b5cbd036a430aac21b2d09fb7a05eb042e` |
| `tests/test_probe_rank_grid.py` | keep-trim | `130e5e0bd501bb73c11ba192639a1579bd19a2f4c59145e0c1dc05606a85032f` |
| `tests/test_ptq.py` | keep-trim | `907f49217fd3e89836568d40ada94c42c3566a5cb0ecd61b933e04259545cb59` |
| `tests/test_randinit.py` | keep-trim | `4340930cd86950446d2233c615e1223e393469640e5db28c24a42867991f26a7` |
| `tests/test_seed_replication.py` | keep-trim | `ffddbaf937ab3a009a8a09afd8e3ce2f79b69927743ec23e64ad1f36551c2eb5` |
| `tests/test_seeds_report.py` | keep-trim | `f0e59292009684c33b45dd8b309f14ad4ba6acb5f60cddd22c864d4bc598fd60` |
| `tests/test_spectral.py` | keep-trim | `6ad98025bafb65ef67d9de70e4141d0e6981d22926022662bf130fe5577f940c` |
| `tests/test_stats.py` | keep | `86033df323c8ccc1068dbeda4545cd3738b2b5e2d041c05e0225ab6637463cf4` |
