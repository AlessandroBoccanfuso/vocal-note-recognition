# Vocal Note Recognition: transcribing sung note names with deep learning

MGSC 673 individual deep learning project (McGill MMA, Fall 2026).

A model that listens to a singing voice and outputs the note being sung (C, C#, D, ... B, or silence) every 10 milliseconds. The notes can be turned into a practice sheet (note letters above the lyrics) to check pitch on a piano.

## Results (test set: 1,912 phrases from song titles never used in training)

| Model | Overall frames | Sung frames | Silence | Note F1 |
|---|---|---|---|---|
| CREPE pitch tracker + rounding (baseline) | 66.2% | 61.1% | 95.2% | not measured |
| CNN | 78.5% | 75.2% | 97.6% | 43.6% |
| CNN + LSTM (one direction) | 80.2% | 77.5% | 95.6% | 43.4% |
| **CNN + BiLSTM (128 units)** | **85.0%** | **83.0%** | 96.2% | **66.2%** |
| CNN + BiLSTM (256 units, 8,000 steps) | 85.1% | 83.1% | 96.0% | not measured |
| CNN + BiLSTM (128), trained with echo + background augmentation | not measured | 81.7% | not measured | 64.8% |

Robustness (sung-frame accuracy, clean test audio vs. test audio with synthetic echo and a quiet background singer): CNN 75.2% to 65.1%; BiLSTM 83.0% to 71.1%; BiLSTM trained with augmentation 81.7% to 79.7%.

Real-song check (one film song, vocals separated with Demucs, compared with a handwritten note sheet): 67% of the sheet's notes appeared in order in the model's output in the correct key, versus 42 to 44% for the wrong transpositions. The result comes from one song and is only an illustration. The full details, error analysis and limitations are in the report.

Numbers come from single training runs; GPU nondeterminism means a re-run can differ by a few tenths of a point.

## How it works

1. Audio is converted to a mel-spectrogram (one column per 10 ms).
2. Labels come from the dataset's per-phoneme MIDI notes, reduced to 12 note letters plus silence (octave ignored).
3. Models predict one of 13 classes for every frame: a CNN, a CNN + LSTM, and a CNN + bidirectional LSTM.
4. Frames are grouped into notes (very short runs removed, repeated notes merged).

## How to run

1. Open `MGSC673_Individual_Project.ipynb` in Google Colab (File > Upload notebook, or open it from GitHub).
2. Runtime > Change runtime type > **T4 GPU**.
3. Runtime > **Run all**. A full run takes roughly 75 minutes. Switches in the "Settings" cell (`RUN_BASELINE`, `BASELINE_PHRASES`, `RUN_LONG_MODEL`, `RUN_AUGMENTATION`) shorten it.
4. The dataset (about 8.8 GB) is downloaded automatically. Trained weights are saved to your Google Drive in `MyDrive/mgsc673_project`.
5. The real-song section is off by default (`RUN_REAL_SONG = False`) because it needs an audio file of your own.

## Data

[M4Singer](https://github.com/M4Singer/M4Singer): about 29.8 hours of Mandarin pop singing from 20 professional singers, with note and phoneme annotations.

> Zhang, R., Li, Z., Wang, Z., Deng, C., Liu, J., Ren, Y., He, J., Huang, R., Zhu, J., Chen, X., Zhao, Z. *M4Singer: a Multi-Style, Multi-Singer and Musical Score Provided Mandarin Singing Corpus.* NeurIPS 2022, Datasets and Benchmarks Track.

The dataset is **not** included in this repository. Check the dataset's page for its license terms before reusing it. No commercial recordings or separated vocals are included here either.

The project originally planned to use Opencpop, but its download links were broken, so M4Singer was used instead.

## Repository contents

- `MGSC673_Individual_Project.ipynb`: the full pipeline (data, baseline, models, evaluation, experiments, real-song demo).
- `README.md`: this file.

## Libraries and pretrained components

PyTorch and torchaudio (models and spectrograms), `torchcrepe` (CREPE pitch tracker, used only as the baseline), `mir_eval` (note-level scoring), Demucs `htdemucs` (vocal separation, used only as preprocessing for the real-song demo), `gdown`, pandas, matplotlib. The note-recognition models themselves are trained from scratch.

## AI-use disclosure

This project was completed with the assistance of Claude (Anthropic's AI assistant), as permitted by the course policy on AI use with disclosure. Claude was used as a tutor and pair-programmer throughout. It helped with brainstorming the topic, choosing the dataset, explaining concepts, writing and debugging code step by step (data labeling, spectrogram pipeline, the models, evaluation and the Colab setup), suggesting experiments, and drafting and editing this README, the notebook text and the report. I ran all code and experiments myself in Google Colab, chose which experiments to run, listened to the separated vocals, produced the handwritten note sheet used for the real-song check, and I reviewed all results and written content and take responsibility for them.
