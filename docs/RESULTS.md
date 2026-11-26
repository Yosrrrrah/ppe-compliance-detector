# Résultats d'évaluation

Generated from the measured reports under `reports/eval/` and `reports/benchmark.csv`.

The configured set contains only the runs listed in `params.yaml` under `export.runs`.
Une expérience de sur-échantillonnage des classes rares (rare_boost) a été conçue, mais n'a pas pu être entraînée faute de quota GPU ; elle est listée en perspectives.
L'écart de validation entre bigger et tuned_aug (~0.002) est dans le bruit. Le split test contient 150 images; il sert au rapport et aux garde-fous de déploiement, jamais à sélectionner le run.
Le modèle est sélectionné exclusivement d'après la dernière mAP50-95 de validation.

## Validation mAP50-95

| run | validation_mAP50_95 |
| --- | --- |
| baseline | 0.53894 |
| bigger | 0.56704 |
| tuned_aug | 0.56868 |

## Test-set run comparison (reporting only)

| run | precision | recall | mAP50 | mAP50_95 |
| --- | --- | --- | --- | --- |
| baseline | 0.8610448111650367 | 0.7154801251490737 | 0.768427799217683 | 0.5458519394648375 |
| bigger | 0.8669698569580446 | 0.762720013922442 | 0.7974919166144018 | 0.5848729745335106 |
| tuned_aug | 0.9005279019739448 | 0.7556631583023224 | 0.8013847763913916 | 0.581103715263371 |

## Per-class AP

| run | AP_helmet | AP_gloves | AP_vest | AP_boots | AP_goggles | AP_Person | AP_no_helmet | AP_no_goggle | AP_no_gloves | AP_no_boots | AP_forklift | AP_no_vest |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | 0.7387583364118602 | 0.6265382704154734 | 0.7409222355706295 | 0.6293314052465779 | 0.5893613696038196 | 0.7869066124212462 | 0.30958385360694257 | 0.1179063491292679 | 0.3822783280668354 | 0.546726225747289 | 0.555867308502316 | 0.5260429788557913 |
| bigger | 0.7621839153401025 | 0.6636408438461378 | 0.7470440856074407 | 0.6740073609514903 | 0.6449826739565677 | 0.8218238610337549 | 0.3072069757204968 | 0.17529517325767177 | 0.41289698511782447 | 0.5940184987961413 | 0.6645866109212264 | 0.5507887098532721 |
| tuned_aug | 0.7681306314936484 | 0.6560675439382129 | 0.7372909938436834 | 0.6740835472147454 | 0.6724771456253589 | 0.8322801698086078 | 0.33606080655624415 | 0.20074548698198225 | 0.40853609700847937 | 0.5780167139576176 | 0.5849540997515134 | 0.5246013469803597 |

## CPU ONNX benchmark

mAP drop is measured against the FP32 test mAP50-95; rejection reasons are recorded.

| variant | provider | file_size_mb | test_mAP50_95 | mAP_drop | latency_p50_ms | latency_p95_ms | throughput_fps | decision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fp32 | cpu | 36.18762683868408 | 0.49493987015132296 | 0.0 | 104.70655001699924 | 114.36742002260871 | 9.550500898345412 | Not selected: eligible, but p50 latency 104.707 ms exceeds 103.177 ms for fp16. |
| fp16 | cpu | 18.125651359558105 | 0.4948241861199314 | 0.000116 | 103.17745001520962 | 112.7449849853292 | 9.692040265121767 | Selected: fastest CPU variant within the 0.015 mAP50-95 drop limit. |
| int8 | cpu | 9.679779052734375 | 0.0 | 0.49494 | 42.410850059241056 | 48.912855004891746 | 23.578871883095076 | Rejected: mAP50-95 drop 0.494940 exceeds the 0.015 maximum. |

## PyTorch and ONNX parity

| matched_percentage | mean_matched_iou | pytorch_mAP50_95 | onnx_mAP50_95 | map_difference |
| --- | --- | --- | --- | --- |
| 1.0 | 0.9457545991347173 | 0.5779317951321997 | 0.5708358380552337 | 0.007095957076965975 |
