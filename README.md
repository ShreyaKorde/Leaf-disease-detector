# Leaf Disease Detector

A plant leaf disease classifier built with PyTorch (MobileNetV2 transfer learning), an OpenCV augmentation pipeline, and a Streamlit app that returns the predicted disease, treatment suggestions and a Grad-CAM heatmap.

I built this to explore how much a hand-written augmentation pipeline can improve a model's robustness to difficult lighting, and to make the model's decisions easier to inspect.

## Highlights

- Classifies **38 leaf conditions** across 14 crops (PlantVillage, 54,305 images)
- Two-phase transfer learning: train the classifier head, then fine-tune the whole network
- Custom **OpenCV augmentation** (random rotation, brightness scaling, HSV background filtering)
- Harsh-lighting robustness test comparing a baseline model against the augmented model
- **Grad-CAM** heatmaps to show which part of the leaf drove each prediction
- Streamlit app with image upload, camera input, confidence warnings and treatment advice

## Results

Both models use the same architecture, split (80/20, seed 42) and training schedule. The only difference is the augmentation.

| Model | Clean val accuracy | Harsh-lighting val accuracy |
|---|---|---|
| Baseline (no augmentation) | 99.73% | 96.50% |
| With OpenCV augmentation | 99.70% | **99.46%** |

Clean accuracy is effectively identical. Under simulated harsh lighting (strong brightness swings and rotation up to 40°), the baseline loses about 3.2 points while the augmented model loses about 0.2.

## How it works

1. **Model:** MobileNetV2 pretrained on ImageNet with a new dropout + linear classification head.
2. **Training:** 3 epochs with the backbone frozen (lr 1e-3), then 7 epochs fine-tuning everything (lr 1e-4). Adam optimizer, label smoothing 0.05, best checkpoint kept by validation accuracy.
3. **Augmentation (`augment.py`):** random rotation, brightness scaling with a small shift, and a heuristic HSV mask that flattens non-leaf background pixels. It skips the mask when too little of the image looks like leaf.
4. **Evaluation (`evaluate.py`):** scores each model on the clean validation set and on a harsh-lighting version built with the same perturbations for every model (fixed seed).
5. **Explainability (`gradcam.py`):** Grad-CAM on the last convolutional block.

## Project structure

```
leaf-disease-detector/
├── common.py          # model builder, constants, deterministic split
├── augment.py         # OpenCV rotation / brightness / background filtering
├── train.py           # two-phase transfer learning + reports
├── evaluate.py        # clean vs harsh-lighting comparison
├── gradcam.py         # Grad-CAM heatmaps
├── predict.py         # command-line prediction
├── app.py             # Streamlit app
├── smoke_test.py      # quick end-to-end check on synthetic data
├── treatments.json    # disease summaries and suggested actions
├── models/            # trained model with augmentation
└── models_baseline/   # baseline model without augmentation
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

**Run the app**

```bash
streamlit run app.py
```

**Predict from the command line**

```bash
python predict.py leaf.jpg --model models --gradcam
```

**Retrain**

Download the PlantVillage `color` folder from Kaggle (one sub-folder per class), then:

```bash
python train.py --data path/to/color --out models_baseline --no-aug
python train.py --data path/to/color --out models
python evaluate.py --data path/to/color --models models_baseline models
```

I trained on a Kaggle GPU; on a laptop CPU each run takes many hours.

**Quick check without the dataset**

```bash
python smoke_test.py
```

## Limitations

- PlantVillage images are lab-style (single leaf, plain background), so high validation accuracy does not guarantee the same accuracy on real field photos.
- The split is random, so near-duplicate photos of the same leaf can land in both train and validation, which inflates the numbers.
- The "harsh lighting" test is simulated with the same kind of transformations used in augmentation. It measures robustness to those changes, not performance on real outdoor images.
- Results come from a single training run per model.
- The model only covers the diseases in the dataset. It does not detect pests, and it will still return a prediction for images that are not leaves (the app shows a low-confidence warning in many such cases).
- `treatments.json` contains general guidance, not agronomic advice. Confirm with a local agriculture expert before applying any treatment.

## Future work

- Evaluate on real field images (for example PlantDoc) for a more honest accuracy estimate
- Split by plant or leaf to remove near-duplicate leakage
- Add a pest detector (YOLOv8) trained on a pest dataset
- Export to ONNX/TFLite for on-device inference
- Deploy the app publicly

## Output Result

<img width="988" height="817" alt="image" src="https://github.com/user-attachments/assets/194e3f87-70b9-45bf-92a2-6706680f2be2" />

<img width="470" height="730" alt="image" src="https://github.com/user-attachments/assets/eda06b13-fff8-4048-92aa-928ee0ebfc8b" />



