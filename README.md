# Iris Classifier (Decision Tree)

## Overview
End-to-end ML example from the Digital Marketing Mastery module.
Builds a decision-tree classifier on the classic Iris dataset using scikit-learn.

## Quick start

```bash
git clone https://github.com/<YOUR_USERNAME>/iris-classifier.git
cd iris-classifier
python -m venv venv

```
Activate virtual environment

Windows (PowerShell) 
```bash
venv\Scripts\Activate.ps1
```
macOS / Linux: 
```bash
source venv/bin/activate
```

Install dependencies and run training:
```bash
pip install -r requirements.txt
python src/train.py
```
Optional training arguments:
```bash
python src/train.py --test_size 0.2 --random_state 42
```