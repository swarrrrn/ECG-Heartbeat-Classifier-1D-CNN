# ECG Heartbeat Classifier (1D CNN)
 
A small, self-contained pipeline that classifies individual heartbeats from the
MIT-BIH Arrhythmia Database into the five AAMI classes (N, S, V, F, Q) using a
one-dimensional convolutional neural network built with TensorFlow/Keras.
 
## Repository contents
 
| Path | Purpose |
|------|---------|
| `ecg_cnn.py` | The whole pipeline: data loading, beat extraction, model, training, evaluation and feature export |
| `requirements.txt` | Python dependencies (`numpy`, `wfdb`, `tensorflow`) |
| `data/mitdb/` | Place the MIT-BIH Arrhythmia Database files here (see below) |
 
## Data
 
The script needs the MIT-BIH Arrhythmia Database from PhysioNet. For each record
it reads three files, which must sit together in the data folder:
 
- `<record>.dat` (signal)
- `<record>.hea` (header)
- `<record>.atr` (beat annotations)
 
Download them from https://physionet.org/content/mitdb/ (or with `wfdb.dl_database('mitdb', 'data/mitdb')`).
The script uses records 100 to 234. Any record whose files are missing is skipped
with a message, so the run still completes.
 
## Installation
 
```bash
pip install -r requirements.txt
```
 
## Usage
 
```bash
python ecg_cnn.py --data data/mitdb --epochs 100 --patience 10
```
 
| Argument | Default | Meaning |
|----------|---------|---------|
| `--data` | `data/mitdb` | Folder containing the MIT-BIH files |
| `--epochs` | `100` | Maximum number of training epochs |
| `--patience` | `10` | Epochs without a drop in validation loss before training stops |
 
## What the pipeline does
 
1. **Record selection.** Records are split by patient, not by beat. The 22 records
   in `DS1` are used for training. The first 15% of them (sorted by record number)
   are held out for validation. The 22 records in `DS2` are used only for testing.
2. **Beat extraction.** For every annotated beat whose symbol maps to an AAMI class,
   a window of 200 samples is taken: 100 before and 100 after the annotated R-peak.
   Beats too close to the start or end of a record are skipped. The MLII lead is
   used where present; otherwise the first channel is used.
3. **Normalisation.** Each window is z-scored (its own mean and standard deviation
   are removed and divided out).
4. **Model.** Input `(200, 1)` → Conv1D(32, k=7) → MaxPool(2) → Conv1D(64, k=5) →
   MaxPool(2) → Conv1D(128, k=3) → Global average pooling → Dropout(0.3) →
   Dense(5, softmax). 35,909 trainable parameters.
5. **Training.** Adam (learning rate 0.001), sparse categorical cross-entropy,
   batch size 128, random seed 42. Early stopping monitors validation loss and
   restores the weights from the best epoch.
6. **Evaluation.** Overall accuracy, a majority-class baseline, and per-class
   precision, recall and F1-score on the DS2 test beats.
7. **Outputs.**
   - `ecg_cnn.keras`: the trained model.
   - `features.csv`: one row per test beat, containing the record, sample index,
     MIT-BIH symbol, true class, predicted class, softmax confidence, RR intervals
     before and after the beat (seconds), R-peak amplitude, peak absolute amplitude,
     QRS width estimate (milliseconds), and mean energy of the window.
 
## Results from the reported run
 
These are the numbers printed by the script in the run used for the project report.
 
| Item | Value |
|------|-------|
| Training beats / validation beats / test beats | 45,353 / 5,653 / 49,697 |
| Best validation loss | 0.1323 at epoch 3 (training stopped at epoch 13) |
| Test accuracy | 92.80% |
| Majority-class baseline | 89.03% |
| Macro-averaged F1 (five classes) | 0.346 |
 
| Class | Precision | Recall | F1 | Support |
|-------|-----------|--------|----|---------|
| N | 0.935 | 0.990 | 0.961 | 44,245 |
| S | 0.000 | 0.000 | 0.000 | 1,837 |
| V | 0.819 | 0.721 | 0.767 | 3,220 |
| F | 0.000 | 0.000 | 0.000 | 388 |
| Q | 0.000 | 0.000 | 0.000 | 7 |
 
## Interpreting the results
 
- **Accuracy is close to the baseline.** A model that always predicts N scores
  89.03%. The 3.77-point gain comes mostly from the N class.
- **S, F and Q are not detected.** None of their test beats is classified correctly.
  These classes are small, and the current loss and training setup do not compensate
  for that.
- **Overfitting after epoch 3.** Validation loss rises from epoch 4 onward and
  validation accuracy falls to about 66% by epoch 12, while training accuracy keeps
  improving. Early stopping restores the epoch-3 weights.
- **Use the per-class table, not only accuracy,** when judging the model.
 
## Limitations
 
- Only one model architecture is implemented. No class weighting, oversampling,
  augmentation or cross-validation is used.
- The validation set is three records, so validation estimates are uncertain.
- The QRS width in `features.csv` is a simple estimate (the time spent above half
  the peak amplitude), not a clinical QRS duration measurement.
- The data are a research benchmark. The model has not been tested on other devices,
  electrode setups, real-time signals or clinical populations, and it is not a
  medical device.
 
## Reproducing a run
 
Use the default seed (42), the same record lists and the same arguments. TensorFlow
results can still differ slightly across hardware and library versions.
 
