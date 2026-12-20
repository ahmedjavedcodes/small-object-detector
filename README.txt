Small Object Detection Using YOLOv8: Baseline vs Fine-Tuned (VisDrone2019-DET)
AI 375 Computer Vision, Assignment 2
Student: Muhammad Ahmed Javed | ID: F2023376340 | Section: A3

DATASET
VisDrone2019-DET from Kaggle: banuprasadb/visdrone-dataset (original: github.com/VisDrone/VisDrone-Dataset).
10 classes: pedestrian, people, bicycle, car, van, truck, tricycle, awning-tricycle, bus, motor.
Splits: train, val, test-dev (the notebook prints the exact image counts). The test-challenge split has no labels and is not used.
Test-dev is never used for training or for choosing the best checkpoint.

PREPROCESSING
Labels are already in YOLO format (class, x center, y center, width, height, normalized), so no conversion is needed.
The notebook finds the three split folders and writes visdrone.yaml. Images are resized to 640 x 640 by Ultralytics.

ENVIRONMENT
Kaggle notebook, NVIDIA Tesla T4 GPU, Python 3, ultralytics, torch, opencv, pandas, matplotlib, python-docx (see requirements.txt).
Random seed: 42. Training settings are in the CONFIG cell of the notebook and saved in args.yaml after training.

HOW TO REPRODUCE
1. Open small_object_detection_yolov8.ipynb on Kaggle.
2. Settings: Accelerator GPU T4, Internet ON, (dataset is downloaded automatically with kagglehub: banuprasadb/visdrone-dataset).
3. Run All. Training runs 50 epochs on a T4 (YOLOv8n, batch 8, SGD, lr0 0.01, patience 15).
4. Outputs appear in /kaggle/working/outputs: best.pt, args.yaml, results.csv, results.json, comparison_table.csv,
   comparison_chart.png, loss_curves.png, qualitative_1-5.png, demo_video.mp4, Technical_Report_draft.docx.

EVALUATION
Both models are evaluated on the same test-dev images at 640 px, batch 16, class-agnostic (single class) because COCO and VisDrone
have different label sets. The fine-tuned model's 10-class result is reported separately. Metrics: precision, recall, mAP@0.5,
mAP@0.5:0.95, inference time (ms), FPS. Extra analysis: small-object recall, crowded vs sparse scenes, false positives per image.

RESULTS (fine-tuned YOLOv8n, 10 classes, read from results/curves/BoxPR_curve.svg and BoxF1_curve.svg)
Overall: mAP@0.5 = 32.1%, best F1 = 36.5% at confidence 0.189, max recall = 61.0%.

Class             AP@0.5
pedestrian        0.328
people            0.265
bicycle           0.083
car               0.738
van               0.377
truck             0.303
tricycle          0.219
awning-tricycle   0.121
bus               0.423
motor             0.350
all classes       0.321

Small, rare classes (bicycle, awning-tricycle, tricycle) score lowest; large, frequent classes (car, bus) score highest.
See results/confusion_matrix/ for per-class errors and results/comparisons/ for baseline vs fine-tuned examples.

FILES
small_object_detection_yolov8.ipynb  source code
requirements.txt                      Python dependencies
results/args.yaml                     training settings used
results/comparisons/                  qualitative baseline vs fine-tuned images (comparison_1-5.png)
results/confusion_matrix/             confusion matrix (raw and normalized)
results/curves/                       box F1, precision, recall and PR curves
results/video/demo_video.mp4          demo video
results/Technical_Report.pdf          technical report (source: results/report.html)
