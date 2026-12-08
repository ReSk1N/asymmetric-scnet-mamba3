# Asymmetric SCNet + Mamba-3 (6-Stem Music Source Separation)

6-stem stereo music source separation (`vocals`, `drums`, `bass`, `guitar`, `piano`, `other`) at 44.1 kHz using a harmonic-preserving 3-band sparse encoder/decoder and an asymmetric dual-path bottleneck (1D RoPE Self-Attention across frequency, Bidirectional Mamba-3 across time).

## Project Structure

```text
├── src/
│   ├── constants.py          # Shared canonical STEM_NAMES & SAMPLE_RATE
│   ├── layers.py             # RMSNorm, SwiGLU, RoPE Attention, BiMamba3, BiLSTM, Sparse stages
│   ├── model.py              # AsymmetricSCNet6 + build_model presets (default / small / tiny)
│   ├── loss.py               # SixStemLoss (waveform L1 + compressed multi-res STFT + mix consistency)
│   ├── metrics.py            # Silent-stem-safe per-stem SDR (dB)
│   └── dataset.py            # PrepackedSixStemDataset & SyntheticSixStemDataset
├── scripts/
│   ├── pack_moisesdb.py      # One-time MoisesDB -> compact 6-stem FLAC + manifest packer
│   └── smoke_test.py         # End-to-end GPU/CPU forward, backward, VRAM & checkpoint check
├── train.py                  # Colab-ready trainer (AMP BF16/FP16, Drive checkpoints, resume)
├── asymmetric_scnet_mamba3.py # Backward-compatible re-export shim
├── moisesdb_preprocess.py    # Raw MoisesDB adapter with donor remix & pitch shift
└── requirements.txt
```

## Quick Start on Google Colab

```bash
# 1. Clone repo & install lightweight deps
git clone https://github.com/ReSk1N/asymmetric-scnet-mamba3.git
cd asymmetric-scnet-mamba3
pip install -q soundfile librosa

# 2. Run GPU smoke test (no dataset required)
python scripts/smoke_test.py --preset default --batch-size 2 --seconds 2.0

# 3. Run synthetic smoke training (verifies full train/val/checkpoint loop)
python train.py --synthetic --preset tiny --epochs 2 --batch-size 2 --segment-seconds 2.0 --checkpoint-dir checkpoints_smoke
```

## Fast MoisesDB Training Workflow on Colab

1. **One-time pack:** Download `moisesdb.zip` inside Colab (`aria2c`/`wget`), extract, and pack into compact 6-stem FLAC + tar archive on Google Drive:
   ```bash
   pip install -q git+https://github.com/moises-ai/moises-db.git
   python scripts/pack_moisesdb.py \
       --moisesdb-path /content/moisesdb_raw \
       --output-dir /content/moisesdb_6stem \
       --tar-out /content/drive/MyDrive/moisesdb_6stem.tar
   ```
2. **Every training session:** Extract the tar archive from Drive onto Colab's local `/content/` SSD and train with `--resume`:
   ```bash
   mkdir -p /content/moisesdb_6stem
   tar -xf /content/drive/MyDrive/moisesdb_6stem.tar -C /content/moisesdb_6stem
   python train.py \
       --data-dir /content/moisesdb_6stem \
       --checkpoint-dir /content/drive/MyDrive/scnet_runs/run1 \
       --preset default --epochs 100 --batch-size 4 --grad-accum 2 --segment-seconds 4.0 --resume
   ```
