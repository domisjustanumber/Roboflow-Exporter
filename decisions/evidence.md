# Decision log: evidence entries

<!-- kit:evidence-intro -->
These entries are `evidence`: measurements. They are not in the read path. Scan these rows before
you make a measurement, and read the entries that apply ([Rules](README.md#rules)). An entry that an
accepted entry uses, or that a later measurement replaces, is in [historical.md](historical.md).
<!-- /kit -->

### Evidence

| # | Decision | Status |
|---|----------|--------|
| [SS6K](entries/SS6K-corrections-to-the-training-data-sources.md) | The model cards of RF-DETR name COCO 2017, and a possible start checkpoint of large is public | evidence |
| [TYS3](entries/TYS3-tf32-moves-one-box-of-small.md) | TF32 of the CUDA EP makes two slots of small exchange their roles for one person, and the box moves 18.5 px | evidence |
| [C1BQ](entries/C1BQ-gpu-minimum-and-overflow-test.md) | The 8 published files pass on the GPU EPs that the spec requires, and the overflow test; fp16 does not open on `directml` | evidence |
| [0SQZ](entries/0SQZ-pipeline-comparison-rf-detr-and-yolox.md) | RF-DETR medium against YOLOX in the whole-body pipeline: almost equal keypoints, 6 fewer frames | evidence |
| [TPM8](entries/TPM8-effect-of-an-antialiased-resize.md) | An antialiased resize adds 0.1 to 0.4 AP on COCO for nano to medium, and gives no measurable change for persons at 1080p | evidence |
