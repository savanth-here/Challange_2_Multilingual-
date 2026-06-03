# Dataset Folder

Place the dataset file here as `train.csv`.

## Download Source

**Kaggle**: <https://www.kaggle.com/datasets/thedevastator/multi-language-dialogue-dataset-for-gpt-4>

## Steps

1. Visit the Kaggle URL above (create a free account if needed)
2. Click **Download** button
3. Extract the downloaded `archive.zip`
4. Copy `train.csv` into this folder

## Expected Structure

```
dataset/
├── README.md     ← this file
└── train.csv     ← place here (~440 MB, 103,415 conversations)
```

## CSV Format

Single column `conversations` containing multi-turn dialogues in this format:

```python
[{'from': 'human', 'value': 'question text'},
 {'from': 'gpt', 'value': 'response text'}]
```

## Minimum Working Sample

If you want to test the pipeline without the full Kaggle dataset, you can create a minimal `train.csv` with at least 100 conversations following the above format. However, results will be limited.
