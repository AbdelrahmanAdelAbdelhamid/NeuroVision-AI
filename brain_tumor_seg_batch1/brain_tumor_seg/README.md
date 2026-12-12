# Brain Tumour Segmentation (BraTS 2020)

## Setup (Windows, VS Code terminal)
    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt

## Step 1 - splits (patient level, stratified by grade)
    python splits.py --mapping "<TRAIN_FOLDER>\name_mapping.csv" --out outputs\splits.json

## Step 2 - EDA over all cases (about 5-10 min, CPU only)
    python eda.py --root "<TRAIN_FOLDER>" --mapping "<TRAIN_FOLDER>\name_mapping.csv" --survival "<TRAIN_FOLDER>\survival_info.csv" --out outputs\eda

## Step 3 - preprocessing (about 10-20 min; ~3 GB output)
    python preprocessing.py --root "<TRAIN_FOLDER>" --out outputs\preprocessed

<TRAIN_FOLDER> = ...\BraTS2020_TrainingData\MICCAI_BraTS2020_TrainingData
(the folder that directly contains BraTS20_Training_001, 002, ...)
