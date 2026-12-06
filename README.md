# Acoustic Physical Neural Network (Acoustic PNN)

This repository contains the experimental pipeline, scripts, and research report for an acoustic Physical Neural Network (PNN) trained with **Physical Local Learning (PhyLL)**, demonstrating a hardware-in-the-loop wave-based computing setup.

## Overview

Instead of simulating every neural network layer digitally, this project uses acoustic wave propagation inside a physical cavity as the forward pass and trains a digital readout layer with **PhyLL** rather than standard backpropagation.

**Hardware Setup:**
- **Acoustic Cavity:** A custom-built 10 mm thick sealed acrylic cavity with configurable internal scatterers, turning discrete numerical inputs into a continuous sound field.
- **Transducer Array:** 4 loudspeakers (102 mm aperture) driven by a multi-channel audio interface (UMC404HD) as inputs, and 4 microphones recording the cavity response.
- **Acoustic Isolation:** The entire cavity, speaker, and microphone setup is housed inside a custom soundproof enclosure to reduce ambient room noise.

**Signal Processing & System Tuning:**
- **Pre-Experiment Frequency Sweep:** Scans 200–1200 Hz before each run to avoid sharp cavity resonances and standing-wave nodes, automatically selecting five carrier frequencies within relatively flat and stable response bands.
- **Steady-State Segmentation:** Computes a smoothed energy envelope, skips the initial 150 ms transient, and extracts a 200 ms steady-state window for each pulse.
- **Precision Amplitude Extraction:** Applies a flat-top window with **parabolic sub-bin interpolation** to reduce FFT picket-fence error and recover accurate peak amplitudes.
- **94th-Percentile Clipping Normalization:** Replaces global max normalization with 94th-percentile clipping so occasional spikes do not compress the rest of the signal into a narrow range.

**Results:**
On a 7-class vowel recognition task (Vowel Dataset), the system reaches **96.15% accuracy** (train and test) in the soundproof enclosure, and up to **98.08%** when the updated signal-processing pipeline is applied to earlier recordings.

---

## Repository Structure

- **`Docs/`**: Contains the full research report (`Acoustic_PNN.pdf`) covering the experimental setup, signal-processing pipeline, baseline and input-mixing results, and discussion.
- **`Experiment_Pipeline/`**: Code and workspace for an example experimental run. Scripts and data (including `Vowel_dataset.xlsx`) are kept in a flat directory so relative paths work out of the box.

---

## Pipeline Workflow

The scripts in `Experiment_Pipeline/` implement the full digital–physical–digital loop:

1. **Data Encoding & Audio Generation (`1input_generator.py`, `2audio_generator.py`)**
   - Concatenates the 12-dimensional acoustic features, 7-dimensional one-hot label, and 1 placeholder into a 20-dimensional input vector.
   - Maps the vector onto 5 carrier frequencies and synthesizes 4-channel audio (48 kHz) with sinusoidal fade-in/fade-out windows to suppress step transients.
2. **Physical Forward Pass (`3audio_player.py`)**
   - Plays the synthesized audio into the acrylic cavity and records the 4-channel microphone output.
3. **Signal Extraction & Normalization (`4audio_analyzer.py`, `7phys_normalizer.py`)**
   - Extracts the 20-dimensional physical-layer output using steady-state windowing, flat-top FFT, and parabolic sub-bin interpolation.
   - Applies 94th-percentile clipping normalization to the extracted amplitudes.
4. **Training (`5phyll_trainer.py`)**
   - Scores positive and negative physical outputs against a fixed reference vector using cosine similarity (goodness) and updates the digital readout layer with PhyLL.
5. **Diagnostics & Visualization (`6visualizer.py`, `data_diagnostics.py`, `data_inspector.py`)**
   - Plots training curves, confusion matrices, goodness distributions, and feature histograms.

---

## Dataset & Raw Acoustic Recordings

Because the complete set of raw acoustic recordings exceeds GitHub's file size limits, these recordings are hosted externally on Google Drive:

**[Download the Complete Experimental Data](https://drive.google.com/file/d/16aGko-q0xxtIWQK3i7W1ZaE04hw0dGia/view?usp=drive_link)**

**Setup:**
Download the `.zip` archive from the link above and extract its contents (e.g., `Sweep_1/`, `train_pos.../`, `train_neg.../`) directly into `Experiment_Pipeline/` so the scripts can find the files without changing any paths.
