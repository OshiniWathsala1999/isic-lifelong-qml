# Lifelong learning on ISIC 2018 with classical and hybrid quantum-classical classifiers

Seed: **18** (last four digits of applicant reference 0018).

## Setup

```bash
pip install -r requirements.txt
```

Download the ISIC 2018 **Task 3 training** data from https://challenge.isic-archive.com/data/#2018:

```bash
mkdir -p data/raw && cd data/raw
wget https://isic-challenge-data.s3.amazonaws.com/2018/ISIC2018_Task3_Training_Input.zip
wget https://isic-challenge-data.s3.amazonaws.com/2018/ISIC2018_Task3_Training_GroundTruth.zip
unzip -q ISIC2018_Task3_Training_Input.zip && unzip -q ISIC2018_Task3_Training_GroundTruth.zip
cd ../..
```

## Steps

1. Build the task sequence and the stratified 80/20 split:

   ```bash
   python src/prepare_data.py --csv data/raw/ISIC2018_Task3_Training_GroundTruth/ISIC2018_Task3_Training_GroundTruth.csv
   ```

2. Cache frozen ResNet-18 features (GPU recommended, about 5 minutes):

   ```bash
   python src/extract_features.py --images data/raw/ISIC2018_Task3_Training_Input
   ```

Logs are written to `logs/`.
