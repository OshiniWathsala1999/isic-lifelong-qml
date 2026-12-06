# Lifelong learning on ISIC 2018 with classical and hybrid quantum-classical classifiers

Seed: **18** (last four digits of applicant reference 0018).

## Setup

```bash
pip install -r requirements.txt
```

Download the ISIC 2018 **Task 3 training** data from https://challenge.isic-archive.com/data/#2018:

```bash
mkdir -p data/raw && cd data/raw
wget https://isic-archive.s3.amazonaws.com/challenges/2018/ISIC2018_Task3_Training_Input.zip
wget https://isic-archive.s3.amazonaws.com/challenges/2018/ISIC2018_Task3_Training_GroundTruth.zip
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

## Lifelong learning experiments

Each run trains the three tasks in order and saves `results/<run>.json` and `logs/<run>.log`.

| Model flag | What it is |
|---|---|
| `quantum` | frozen ResNet-18 features -> Linear(512->8) -> 8-qubit variational circuit -> 6 outputs |
| `matched` | frozen ResNet-18 features -> classical head with the same number of trainable parameters |
| `resnet`  | ResNet-18 fine-tuned end to end on the images |

`--rehearsal 0` is the Naive strategy; `0.05`, `0.10`, `0.20`, `1.0` replay that share of earlier data.

```bash
# Naive
python src/lifelong.py --model quantum --rehearsal 0
python src/lifelong.py --model resnet  --rehearsal 0 --images data/raw/ISIC2018_Task3_Training_Input

# Rehearsal (repeat for 0.05, 0.10, 0.20, 1.0)
python src/lifelong.py --model quantum --rehearsal 0.05
python src/lifelong.py --model matched --rehearsal 0.05
python src/lifelong.py --model resnet  --rehearsal 0.05

# Finite shots (best quantum setting)
python src/lifelong.py --model quantum --rehearsal <best> --shots 1024

# Tables and figures
python src/summarize.py
```
