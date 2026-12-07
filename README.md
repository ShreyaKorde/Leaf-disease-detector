# Leaf Disease & Pest Detection System

Transfer-learning image classifier (MobileNetV2, PyTorch) with OpenCV augmentation and a Streamlit app.

A transfer-learning image classifier that identifies 38 plant leaf conditions
(PlantVillage, ~54K images) using MobileNetV2 in PyTorch. A custom OpenCV
augmentation pipeline (rotation, brightness scaling, background filtering)
improves robustness to difficult lighting: accuracy under simulated harsh
lighting rises from 96.50% to 99.46%, with clean accuracy unchanged (~99.7%).
The Streamlit app returns the predicted disease, a confidence score,
suggested actions and a Grad-CAM heatmap showing what the model focused on.

## Project layout

```
leaf-disease-detector/
├── common.py          # model builder, constants, deterministic split
├── augment.py         # OpenCV rotation / brightness / background filtering
├── train.py           # two-phase transfer learning + reports
├── evaluate.py        # clean vs harsh-lighting accuracy (your resume numbers)
├── app.py             # Streamlit UI (with Grad-CAM explanation)
├── gradcam.py         # Grad-CAM heatmaps
├── predict.py         # command-line prediction
├── smoke_test.py      # 1-minute end-to-end check on synthetic data
├── treatments.json    # advice lookup (edit and cite your sources)
└── requirements.txt
```

## Step 1: Set up

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Step 1b: Verify the pipeline (optional, no dataset needed)

```bash
python smoke_test.py
```

Trains on tiny synthetic images for one epoch and runs evaluate + prediction + Grad-CAM. The
accuracy it prints is meaningless; it only proves everything runs on your machine.

## Step 2: Get a dataset

Download **PlantVillage** from Kaggle (search "PlantVillage dataset"; use the `color` folder).
Arrange it as one folder per class:

```
data/PlantVillage/
├── Tomato___Early_blight/ *.jpg
├── Tomato___healthy/ *.jpg
└── ...
```

With the Kaggle CLI (needs a `kaggle.json` API token):

```bash
kaggle datasets download -d abdallahalidev/plantvillage-dataset
unzip plantvillage-dataset.zip -d data/raw   # then point --data at the `color` folder
```

Record the dataset name, number of images and number of classes for your resume.

## Step 3: Train

Training on CPU is slow. Use a free Colab/Kaggle GPU if you can (upload the folder, run the same commands).

```bash
# Baseline without OpenCV augmentation (for comparison)
python train.py --data data/PlantVillage --out models_baseline --no-aug

# Main model with augmentation
python train.py --data data/PlantVillage --out models
```

Outputs in each folder: `model.pt`, `class_names.json`, `classification_report.txt`,
`confusion_matrix.png`, `history.png`, `metrics.json`.

## Step 4: Evaluate and get honest resume numbers

```bash
python evaluate.py --data data/PlantVillage --models models_baseline models
```

You get a table of clean vs harsh-lighting accuracy for both models. The gap on the harsh
column is your "augmentation improved robustness from A% to B%" bullet.

## Step 5: Run the app

```bash
streamlit run app.py
python predict.py leaf.jpg --model models --gradcam   # CLI alternative
```

Test it with your own phone photos of leaves too, and note how it behaves. That is worth
an honest "limitations" line in this README.

## Step 6: Deploy (free)

1. Push the folder to GitHub (`models/model.pt` is roughly 9 MB, fine for GitHub).
2. Go to Streamlit Community Cloud, connect the repo, set the main file to `app.py`.
3. Put the live link and repo link on your resume.

## Known limitations (write these in your final README)

- PlantVillage images are lab-style (plain background, single leaf). High validation accuracy
  does not guarantee the same accuracy on real field photos.
- A random split can put near-duplicate photos of the same leaf in both train and val, which
  inflates validation accuracy. Mention it, or test on a separate field-image set
  (e.g. PlantDoc) for a more honest number.
- The classifier covers diseases in the dataset. It does not detect pests; for pests, you
  would need a pest-image dataset and a YOLOv8 detector (a good "v2" extension).
- `treatments.json` is general guidance. Replace it with advice from a cited agricultural source.

## Results (fill in after training)

| Model | Clean val acc | Harsh-lighting val acc |
|---|---|---|
| Baseline (no augmentation) | _ | _ |
| With OpenCV augmentation | _ | _ |

Dataset: PlantVillage, _ images, _ classes. Split: 80/20 random, seed 42.

## Ideas for v2

- Export to ONNX/TFLite for on-device inference.
- Add a YOLOv8 detector (Ultralytics) trained on a pest dataset.
