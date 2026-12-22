# ZJD9 — Scope of the rebuild, and the rulings of the user against the guide

**Status:** accepted, 2026-12-21 (user).

## Decision

1. **Scope.** One family, `rfdetr`: the detection models nano, small, medium and large, each in `fp32`
   and `fp16`. The upstream library is `rfdetr` 1.13.2 (read on 2026-12-21). The EP keys of the `fp16`
   placement check are `cuda` and `trt-rtx`.
2. **Excluded sizes.** Atto, Femto, Pico, XL and 2XL are not in the scope. Their licence is PML 1.0. It
   allows a distribution only under a platform agreement, and the target repository is public.
3. **Pipeline.** The repository also gives the pipeline `rfdetr-rtmw-wholebody`. It is the built-in
   `yolox-rtmw-wholebody` with RF-DETR medium in place of YOLOX. The pipeline keeps only the class
   `person`. Each other node keeps its values.
4. **All classes stay in the model.** The graph and the sidecar keep all classes of the upstream model.
   `min_score` is 0.5, the default of the upstream library.
5. **Publish ban.** The user waives the publish ban of the sidecar spec for the repository
   `experimental` of skellytracker only.
6. **End gate.** The work ends at a checked upload to `experimental`, with the PRs of the `top_k`
   decode open. There is no model PR to skellytracker.
7. **skellytracker branch.** The host and each PR use the branch `dom/sidecars-pipelines`. The guide
   names `dom/sidecars-pipelines-jpegs`. Only the batch check runs from that branch, because the tool
   is only there.
8. **Graph changes.** A graph change that gives bit-identical outputs for the same input needs no
   question. The user decides each other change. If a b3 file does not convert to the other batches,
   stop and tell the user.
9. **Tests.** The parity run of each size and precision, and a run of the old and the new pipeline on
   the FreeMoCap sample recording, on the CPU and on CUDA. No COCO accuracy run.
10. **Approvals.** The user approves each push, each PR and the list of files before the upload.

## Reason

- Item 4: an exported model that is equal to the upstream model needs no approximate mapping.
- Item 5: the repository `prod` already holds sidecars, and `experimental` has no other use.
- Item 6: skellytracker ADR-T0C1 keeps only the built-in models in the package.
- Item 7: another session works on `dom/sidecars-pipelines`. The two branches have diverged.
