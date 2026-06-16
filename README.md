# Lab 7: Stock Price Forecasting with an Encoder-Decoder LSTM

**Course:** PHYS 427 — Neural Network Methods for Signals in Engineering and Physical Sciences  
**Institution:** University of Washington

---

## Overview

This lab introduces the encoder-decoder sequence-to-sequence architecture for time series forecasting, applied to stock price prediction. The model ingests a window of historical closing prices (encoder input) and predicts a future window of prices (decoder output) — a multi-step ahead forecasting problem.

Three stock datasets are provided: Google (GOOGL), Tesla (TSLA), and Dow Jones Industrial Average (DJI). The lab uses Google's closing price history, withholding the last 100 days as a test set and generating overlapping input/output sequence pairs from the remainder for training.

---

## What Was Built

**Sequence generator** — `generate_input_output_seqs(y, encoder_inputseq_len, decoder_outputseq_len, stride)` creates sliding-window training pairs from the time series: each encoder input is a 10-day price window, and the corresponding decoder output is the next 5 days.

**Encoder** — `Encoder(torch.nn.Module)` using `nn.LSTM(batch_first=True)` that processes the input sequence and returns a hidden state summarizing the historical context.

**Decoder** — `Decoder(torch.nn.Module)` using a second LSTM that receives the encoder's final hidden state and generates the predicted future sequence step-by-step.

**Forecasting pipeline** — standard scaling on closing prices, encoder/decoder inference on the 25-day test sequence, inverse-transform of predictions to recover actual price scale, and visualization comparing predicted vs. actual closing prices.

---

## Concepts

- Encoder-decoder (seq2seq) architecture: encoding history into a fixed-size context vector, decoding into a future prediction
- LSTMs vs. vanilla RNNs: cell state for longer-term memory
- Multi-step ahead forecasting vs. single-step
- Sliding window sequence generation with configurable stride
- Standard scaling for financial time series

---

## Repository Structure

```
Lab 7/
└── src/
    ├── Lab_7_ShivamHingorani.ipynb     ← full lab implementation
    ├── lab7_exercise.png               ← exercise prompt image
    ├── GOOGL.csv                       ← Google historical closing prices
    ├── TSLA.csv                        ← Tesla historical closing prices
    └── DJI.csv                         ← Dow Jones Industrial Average data
```
