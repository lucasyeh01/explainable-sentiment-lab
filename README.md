# Explaining Sentiment Predictions

## Project Overview

An interactive lab for asking how small wording changes affect an English sentiment classifier.

## Features

- Compare predictions with and without explanatory cues.
- Inspect LIME weights and attention rankings.
- Edit four related sentences and compare predictions.

## Tech Stack

Streamlit, PyTorch, Hugging Face Transformers, NumPy and LIME.

## Project Structure

app.py contains the cached model loader, prediction adapter, explanation functions and Streamlit controls.

## Installation and Usage

    python -m pip install -r requirements.txt
    python -m streamlit run app.py

The first run downloads the DistilBERT SST-2 checkpoint. Enter a short English sentence and compare it with a negation or synonym substitution. LIME can be slow on CPU.

## Methodology and Architecture

The classifier applies softmax to two logits. LIME estimates local effects from perturbed text. The attention view averages final-layer CLS attention across heads and ranks ten tokens. Attention does not establish causal importance.

## Results

The interface reports per-input confidence. No benchmark accuracy is claimed. No training corpus, model weights or participant records are bundled.

All five Streamlit actions ran offline with the cached model on the default inputs. Both prediction views labelled the default negative movie review as Negative. This is a smoke test, not an accuracy estimate.

## Portfolio changes

The revised LIME adapter batches eight texts at a time and targets the predicted class. It uses 256 samples and a fixed seed for a repeatable demonstration. The attention view requests eager attention from Transformers.
