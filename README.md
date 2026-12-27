# Cardiokin: heart disease prediction with nearest neighbours

Predicts whether a patient has heart disease by comparing them with the most similar patients on record.

![Accuracy for different numbers of similar patients](results/choosing-k.png)

## What it found

- On 60 patients it had never seen, it was right **87% of the time**. Always guessing "healthy" would score 53%.
- It caught 22 of the 28 patients with heart disease and **missed 6**.
- It works best comparing each patient with 23 others. Anything from about 13 to 45 does almost as well.
- Putting measurements on the same scale matters most. Without it, accuracy falls from 84% to 61%, because cholesterol outweighs everything else.

The number of similar patients was chosen on the training patients only, so the 60 test patients stay a fair check. With so few, the real accuracy could be several points higher or lower.

## Run it

```bash
pip install -r requirements.txt
```

```bash
python cardiokin.py
```

It downloads the data the first time, then writes `results/results.json` and the chart.

## Test it

```bash
python -m unittest
```

The three tests use made-up patients, so they need no download.

## Limits

- 60 test patients from one hospital is a small check. Other hospitals may differ.
- It misses about one in five patients with heart disease.
- This is a learning project, not a medical tool.

## Data

297 complete records from the [UCI Heart Disease dataset](https://archive.ics.uci.edu/dataset/45/heart+disease) (Cleveland), by Janosi, Steinbrunn, Pfisterer and Detrano, licensed CC BY 4.0. Six incomplete records are left out.
