# Production Model Diagnosis

## Summary

The strongest evidence points to an intentionally tiny smoke-test training run
being used as the production candidate, rather than a full 100-epoch experiment:
the only training run directory has one row in `results.csv`, and its saved
arguments say `epochs: 1`, `imgsz: 160`, and `batch: 4`. The configured baseline
uses 100 epochs, 640 pixels, and batch 16. The checkpoint and dataset class
names match in order, and sampled labels have valid class IDs. PyTorch and the
production FP16 ONNX model select the same top class on all 10 sampled images,
but their detection counts match on only 2/10.

## 1. Run folders and epoch counts

Folders found under `models/`:

```text
models/baseline/
models/baseline/weights/
models/baseline_val/
models/production/
```

`runs/` does not exist. `baseline_val` contains validation plots and batches,
not a separate training run. `production` contains exported model variants and
metadata. The only training run with `results.csv` is `models/baseline`.

`models/baseline/results.csv` has **1 data row** (epoch 1). The file contains
only this recorded epoch:

```csv
epoch,time,train/box_loss,train/cls_loss,train/dfl_loss,metrics/precision(B),metrics/recall(B),metrics/mAP50(B),metrics/mAP50-95(B),val/box_loss,val/cls_loss,val/dfl_loss,lr/pg0,lr/pg1,lr/pg2
1,2.33574,2.61983,4.38402,1.53674,0.83911,0.05556,0.06272,0.02879,2.39097,4.03931,0.9872,0.000625,0.000625,0.000625
```

No training `results.csv` exists for `baseline_val` or `production`.

| Experiment | Configured epochs | Evidence found |
|---|---:|---|
| baseline | 100 | One completed epoch in `models/baseline/results.csv`; saved args say 1 |
| bigger | 100 | No run folder or results |
| tuned_aug | 100 | No run folder or results |
| rare_boost | 100 | No run folder or results |

Thus, the production candidate did not receive the configured 100-epoch
baseline training, and the other three configured experiments are absent.

## 2. Production metadata and MLflow records

The current `models/production/metadata.json` after adding run provenance:

```json
{
  "name": "ppe-detector",
  "architecture": "yolov8n",
  "run_name": "baseline",
  "trained_epochs": 1,
  "version": "1.0.0",
  "imgsz": 640,
  "classes": [
    "helmet",
    "gloves",
    "vest",
    "boots",
    "goggles",
    "Person",
    "no_helmet",
    "no_goggle",
    "no_gloves",
    "no_boots",
    "forklift",
    "no_vest"
  ],
  "violation_class_ids": [
    6,
    7,
    8,
    9,
    11
  ],
  "person_class_id": 5,
  "variant": "fp16",
  "metrics": {
    "precision": 0.23098990574060993,
    "recall": 0.05731866730746867,
    "mAP50": 0.052670461345013915,
    "mAP50_95": 0.03087522230085825,
    "AP_helmet": 3.273977465349446e-05,
    "AP_gloves": 0.0,
    "AP_vest": 7.343579365390039e-06,
    "AP_boots": 0.0,
    "AP_goggles": 0.0,
    "AP_Person": 0.3513115324356976,
    "AP_no_helmet": 0.0,
    "AP_no_goggle": 0.0,
    "AP_no_gloves": 0.0,
    "AP_no_boots": 1.5512971812184412e-05,
    "AP_forklift": 0.0187970897317497,
    "AP_no_vest": 0.0003384491170205456
  },
  "trained_on": {
    "dataset": "Ultralytics Construction-PPE",
    "license": "CC BY 4.0"
  },
  "git_commit": null,
  "evaluation_run": "baseline",
  "created_at": "2026-11-25T17:20:59.644863+00:00"
}
```

MLflow tracking was read from the repository's `mlflow.db`, experiment
`ppe-detection` (ID `1`).

### Training run used for the candidate

Run `012ff855538b4ae09b449318d09ee185`, name `baseline`, status `FINISHED`.
This is the training run associated with `models/baseline/weights/best.pt`.
Its logged parameters were:

```json
{
  "model": "yolov8n.pt",
  "epochs": "1",
  "imgsz": "160",
  "batch": "4",
  "patience": "30",
  "workers": "0",
  "data": ".tmp_smoke/dataset.yaml",
  "seed": "42",
  "deterministic": "True",
  "device": "cpu",
  "dataset_train_images": "650",
  "dataset_val_images": "200",
  "dataset_test_images": "150",
  "dataset_train_boxes": "9768",
  "dataset_val_boxes": "2961",
  "dataset_test_boxes": "2134",
  "model_name": "best",
  "model_parameters": "3140676",
  "model_gflops": "8.7636992",
  "model_classes": "12"
}
```

Its logged metrics included:

```json
{
  "mAP50": 0.04479676985965083,
  "mAP50_95": 0.02170494688784926,
  "precision": 0.7183507737430395,
  "recall": 0.03989217183209269,
  "AP_helmet": 0.0,
  "AP_gloves": 0.0,
  "AP_vest": 0.00026627486355325277,
  "AP_boots": 2.984021092987689e-06,
  "AP_goggles": 0.0,
  "AP_Person": 0.23445256657619312,
  "AP_no_helmet": 0.0,
  "AP_no_goggle": 0.0,
  "AP_no_gloves": 0.0,
  "AP_no_boots": 0.0,
  "AP_forklift": 0.025722859038270596,
  "AP_no_vest": 1.4678155081152891e-05,
  "train/box_loss": 2.61983,
  "train/cls_loss": 4.38402,
  "train/dfl_loss": 1.53674,
  "metrics/precision_B_": 0.83911,
  "metrics/recall_B_": 0.05556,
  "metrics/mAP50_B_": 0.06272,
  "metrics/mAP50-95_B_": 0.02879,
  "val/box_loss": 2.39097,
  "val/cls_loss": 4.03931,
  "val/dfl_loss": 0.9872
}
```

There is also an earlier `baseline` run, ID `b949e385a33c4b9796a2b3cf8f6fbbf9`,
with status `FAILED` and no logged metrics.

### Evaluation/production run

Run `a7398a1fbca241e2b250154895fbc343`, name `evaluation`, status `FINISHED`.
Its parameters were `evaluation_run=baseline` and `production_variant=fp16`.
Its test metrics match the metadata above: precision `0.23099`, recall
`0.05732`, mAP50 `0.05267`, and mAP50–95 `0.03088`; only `Person` has
substantial AP (`0.35131`). This confirms the metadata points back to the
one-epoch baseline candidate, evaluated/exported as FP16.

## 3. Dataset labels and rendered boxes

The configured dataset class list in `data/processed/dataset.yaml` is:

```text
0 helmet
1 gloves
2 vest
3 boots
4 goggles
5 Person
6 no_helmet
7 no_goggle
8 no_gloves
9 no_boots
10 forklift
11 no_vest
```

The checkpoint's `best.pt` class names were also read from Ultralytics and
match this list exactly and in order (`checkpoint matches dataset: True`).

Five train images were selected with deterministic sample seed 42. Every
observed class ID was within `[0, 11]`. Ground-truth boxes were decoded from
normalized YOLO `class x_center y_center width height` labels and drawn with
class names. The rendered images are:

1. [label-check-1.jpg](../reports/diagnosis/label-check-1.jpg)
2. [label-check-2.jpg](../reports/diagnosis/label-check-2.jpg)
3. [label-check-3.jpg](../reports/diagnosis/label-check-3.jpg)
4. [label-check-4.jpg](../reports/diagnosis/label-check-4.jpg)
5. [label-check-5.jpg](../reports/diagnosis/label-check-5.jpg)

The exact label-file contents printed for these samples:

### `source-8c0d78fec1834523dca02ec4b5e3782e.txt`

```text
0 0.332300 0.523920 0.018400 0.024720
2 0.319110 0.566400 0.028240 0.064320
5 0.326160 0.599590 0.042660 0.178030
0 0.387460 0.590340 0.019040 0.026730
2 0.369880 0.634740 0.028890 0.075170
5 0.377430 0.672370 0.044680 0.195880
0 0.429940 0.635250 0.022340 0.030670
2 0.419460 0.688940 0.040050 0.087070
5 0.424310 0.723140 0.050580 0.211720
0 0.438220 0.558110 0.015750 0.025730
2 0.445550 0.586400 0.033510 0.048480
5 0.444820 0.577620 0.034840 0.068250
0 0.486110 0.589840 0.018400 0.025730
2 0.493660 0.620100 0.039410 0.078140
5 0.490500 0.618170 0.047290 0.084090
3 0.316500 0.670000 0.019000 0.018000
3 0.335500 0.675500 0.019000 0.021000
3 0.366000 0.752500 0.014000 0.019000
3 0.383500 0.758500 0.021000 0.021000
3 0.410500 0.805000 0.019000 0.020000
3 0.432500 0.816500 0.023000 0.017000
1 0.345000 0.581000 0.014000 0.022000
1 0.339500 0.569000 0.009000 0.018000
1 0.403000 0.632500 0.016000 0.015000
1 0.443000 0.686500 0.012000 0.017000
1 0.431000 0.587000 0.014000 0.018000
1 0.473000 0.627000 0.012000 0.026000
1 0.482500 0.644500 0.013000 0.019000
5 0.649500 0.430500 0.029000 0.065000
6 0.645500 0.408500 0.011000 0.017000
5 0.852500 0.024500 0.005000 0.021000
5 0.858000 0.024500 0.004000 0.021000
```

### `source-21b5c4f737564d611ad72bf77e9ff8fc.txt`

```text
5 0.182010 0.242210 0.054060 0.171890
2 0.185170 0.214370 0.034520 0.063490
3 0.174460 0.309090 0.019550 0.038090
3 0.199590 0.309090 0.018860 0.036120
0 0.164430 0.168460 0.020190 0.024400
5 0.725110 0.284690 0.066420 0.208010
2 0.729000 0.249990 0.052090 0.082030
3 0.698740 0.379400 0.014330 0.020510
3 0.729000 0.378440 0.020190 0.020510
0 0.742180 0.197760 0.022160 0.034200
5 0.308860 0.647470 0.097000 0.234380
2 0.318380 0.590800 0.063770 0.095720
3 0.338160 0.736320 0.020190 0.056630
3 0.318610 0.718750 0.021470 0.046880
0 0.340580 0.649390 0.023440 0.037130
5 0.750010 0.720710 0.121080 0.265640
2 0.730970 0.666510 0.082030 0.102540
3 0.712890 0.833970 0.029940 0.039050
3 0.753900 0.811990 0.038410 0.032230
0 0.782700 0.614240 0.034520 0.054700
6 0.275500 0.553000 0.029000 0.050000
1 0.266500 0.656000 0.015000 0.028000
1 0.276500 0.673000 0.015000 0.030000
8 0.787500 0.750500 0.023000 0.035000
8 0.806500 0.728000 0.025000 0.030000
8 0.171000 0.255500 0.012000 0.019000
8 0.737000 0.278500 0.014000 0.013000
8 0.750500 0.283500 0.013000 0.015000
7 0.269500 0.553000 0.013000 0.012000
```

### `ultralytics-ppe-nov2026-133.txt`

```text
0 0.647470 0.097600 0.252230 0.099840
0 0.399680 0.143190 0.185720 0.103090
1 0.350330 0.303230 0.140170 0.042660
1 0.349870 0.352300 0.150610 0.061110
2 0.684550 0.370840 0.340990 0.359350
2 0.369150 0.353540 0.372440 0.302770
3 0.408190 0.767090 0.172900 0.049900
3 0.302720 0.803710 0.088760 0.051220
3 0.565900 0.826640 0.200920 0.057130
3 0.678230 0.916500 0.256860 0.063040
5 0.566900 0.497830 0.588420 0.924380
5 0.336190 0.460200 0.444860 0.755920
1 0.520490 0.499750 0.030350 0.037450
7 0.391000 0.197500 0.082000 0.015000
7 0.589500 0.156000 0.055000 0.016000
1 0.178500 0.333500 0.067000 0.035000
```

### `ultralytics-ppe-nov2026-085.txt`

```text
10 0.419000 0.554000 0.838000 0.854000
```

### `ultralytics-ppe-nov2026-055.txt`

```text
0 0.538060 0.180180 0.132020 0.083410
1 0.359620 0.196150 0.078830 0.076910
1 0.391350 0.390890 0.107070 0.061750
2 0.543470 0.418450 0.185210 0.323140
3 0.498050 0.833510 0.124790 0.103780
3 0.580540 0.907710 0.115630 0.127440
5 0.479510 0.554680 0.323140 0.853970
7 0.506500 0.232000 0.027000 0.016000
```

These are structural checks on five samples, not a complete annotation-quality
audit.

## 4. Training arguments and warnings

`models/baseline/args.yaml` records:

| Argument | Saved value | Configured baseline |
|---|---|---|
| `model` | `yolov8n.pt` | `yolov8n.pt` |
| `pretrained` | `true` | intended pretrained checkpoint |
| `imgsz` | `160` | `640` |
| `epochs` | `1` | `100` |
| `batch` | `4` | `16` |
| `data` | `.tmp_smoke/dataset.yaml` | `data/processed/dataset.yaml` |
| `patience` | `30` | `30` |

The weights source is a pretrained `.pt`, not a model-definition `.yaml`. The
saved dataset path is a temporary smoke-test YAML, not the configured canonical
dataset YAML. That `.tmp_smoke/dataset.yaml` file is absent now, so its contents
and exact image subset cannot be verified retrospectively. The MLflow summary
parameters report the prepared dataset's 650/200/150 image counts, but those
summary counts alone do not prove which files the temporary YAML referenced.

No `args.yaml` or `results.csv` was found for another training run. No retained
`.log` or `.txt` training console log was found in the baseline artifacts; the
only retained training artifacts in MLflow are `best.pt` and `results.csv`.
Therefore, the absence of “No labels found” or “corrupt” warnings cannot be
confirmed from saved logs. The five sampled label files had no invalid class
IDs, but that is not a substitute for checking the complete dataset or the
original training console output.

## 5. PyTorch versus production ONNX

Ten test images were sampled deterministically with seed 42. PyTorch used
`models/baseline/weights/best.pt` with Ultralytics `predict`, `conf=0.25`,
`imgsz=640`, CPU, and `iou=0.45`. ONNX used
`models/production/model.onnx` (metadata says FP16) through
`backend/app/inference.py` with the same confidence and IoU thresholds.

| Test image | PyTorch detections | PyTorch top class | ONNX detections | ONNX top class |
|---|---:|---|---:|---|
| `source-a221c5bce61774564bb52fa445977871.jpg` | 45 | Person | 52 | Person |
| `source-2e27333e41769f0937c3111892af7957.jpg` | 37 | Person | 41 | Person |
| `ultralytics-ppe-nov2026-181.jpg` | 25 | Person | 29 | Person |
| `ultralytics-ppe-nov2026-144.jpg` | 26 | Person | 29 | Person |
| `ultralytics-ppe-nov2026-114.jpg` | 9 | helmet | 9 | helmet |
| `source-d7438871aefee49d413dcede6cd5d626.jpg` | 55 | Person | 57 | Person |
| `source-9ba04898abfcdd5d414807101c5b223c.jpg` | 19 | Person | 21 | Person |
| `ultralytics-ppe-nov2026-659.jpg` | 17 | Person | 17 | Person |
| `source-93168c9434209cfd03d41783e32cd24a.jpg` | 52 | Person | 56 | Person |
| `ultralytics-ppe-nov2026-445.jpg` | 13 | goggles | 14 | goggles |

Top class agrees on **10/10** images. Detection count agrees on **2/10**;
therefore, exact `(count, top class)` agreement is **2/10**. The count
discrepancy is evidence of a PyTorch/FP16-ONNX or postprocessing difference,
but this test does not isolate whether the cause is FP16 export, output
decoding, or the different NMS implementations. The dominant `Person`
predictions occur in both paths.

## Ranked likely causes

1. **Smoke-test training checkpoint used as production — confirmed, decisive.**
   The production candidate traces to a baseline run with one epoch at 160
   pixels and batch 4, while configuration requires 100 epochs at 640 pixels
   and batch 16. Its validation mAP50–95 was only about 2.17%; the subsequent
   FP16 test mAP50–95 was about 3.09%. No full runs for `bigger`, `tuned_aug`,
   or `rare_boost` exist.
2. **Temporary/wrong training dataset configuration — likely, not fully
   verifiable.** Saved args point to `.tmp_smoke/dataset.yaml`, which is
   missing now, instead of `data/processed/dataset.yaml`. The exact temporary
   dataset contents are unavailable; logged full-dataset summary counts do not
   prove what the temporary path referenced.
3. **ONNX export or postprocess discrepancy — observed, secondary.** PyTorch
   and production FP16 ONNX top classes agree on all sampled images, but
   detection counts agree on only 2/10. This merits a controlled FP32 ONNX and
   NMS comparison; it does not explain why the PyTorch checkpoint itself has
   very poor validation AP.
4. **Wrong class order — unlikely based on available evidence.** The dataset
   YAML, checkpoint names, and production metadata all contain the same 12
   classes in the same order. The five sampled files use only valid IDs.

**Conclusion:** the near-zero score is primarily consistent with deploying a
one-epoch smoke-test model. The saved training dataset path is a separate
reproducibility concern. Available evidence does not support a class-order
mapping error; ONNX/postprocessing differs in detection count and should be
isolated after training a full candidate.
