# NKU Thesis

Network traffic classification with semi-supervised learning.

## Dataset

This project uses the **CICIDS2017** dataset. Due to GitHub file size restrictions, the dataset files are not included in this repository.

Download the dataset from: https://www.unb.ca/cic/datasets/ids-2017.html

After downloading, place the following CSV files in the `cic2017/` directory:
- `cic2017_train.csv`
- `cic2017_test.csv`
- `cic2017_test1.csv`

## Requirements

```bash
pip install -r requirements.txt
```

## Usage

```bash
python train.py
```
