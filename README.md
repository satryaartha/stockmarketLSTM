# Stock Market Price Prediction using RNN and LSTM

**Notebook:** [Open in Google Colab](https://colab.research.google.com/drive/1MslNce_g9SlBTLJydoBzy859CJlLr9AU?hl=id)

## 1. Introduction

Stock markets are a classic sequence problem. Today's price depends on what happened in the previous days, such as trends and periods of high volatility. Investors and analysts want to forecast the next move, but daily prices are noisy and hard to predict.

This project builds a model that predicts the next trading day of the NASDAQ Composite index from its recent history. It compares three methods:

1. A naive baseline ("tomorrow's price = today's price")
2. A SimpleRNN
3. A Long Short-Term Memory (LSTM) network

Market data is an ordered sequence, so recurrent networks are a suitable choice. A SimpleRNN keeps a hidden state from step to step, but it can forget early steps in a long sequence. An LSTM adds a cell state with forget, input and output gates to keep useful information longer.

## 2. Case Description

**Problem:** predict where the market closes tomorrow. Prices move only about 1% per day, so almost any model looks accurate on a price chart. A useful model must be compared with the naive baseline to show that it learned something real.

**Task:** regression (next-day return, converted back to price).

| | Description |
|---|---|
| Input | The previous 60 trading days (60 time steps, 2 features) |
| Output | Next trading day's log-return, converted to a close price |
| Goal | Lower price error than the naive baseline and better-than-chance direction (up or down) |

**Design decisions**

| Decision | Reason |
|---|---|
| Predict **daily log-returns**, then convert back to price (`price_t = close_(t-1) x exp(return_t)`) | The index rose from about 55 to about 14,000. A network trained on raw scaled prices cannot output values outside its training range, so it fails on the test period. Returns are stationary and on a stable scale. |
| **Chronological** 70 / 15 / 15 split | Shuffling would leak future information into training. |
| Scaler fitted on the **training data only** | Prevents data leakage. |
| Naive baseline | Shows whether the networks add any value. |

## 3. Data Description

This project uses a daily stock market dataset of 14 world indices (`Market.csv`, Yahoo Finance style columns). Only the **NASDAQ Composite (IXIC)** is used. It is the longest series with no missing values.

| Item | Value |
|---|---|
| Rows in file | 112,457 (14 indices) |
| Index used | IXIC (NASDAQ Composite) |
| Trading days used | 12,690 |
| Period | 1971-02-05 to 2021-05-28 |
| Frequency | Daily |
| Columns | Index, Date, Open, High, Low, Close, Adj Close, Volume |
| Close price range | 54.87 to 14,138.78 |

Other indices in the file: NYA, N225, GSPTSE, HSI, GDAXI, SSMI, KS11, TWII, 000001.SS, 399001.SZ, N100, NSEI, J203.JO. Most of them have 30 to 600 missing rows. Change `INDEX = "IXIC"` in the notebook to try another one.

### Preprocessing

1. Parsed dates, sorted by date, selected IXIC and dropped missing rows (none for IXIC).
2. Built 2 features:
   - Log-return of Close
   - Intraday range `(High - Low) / Close`, a volatility measure
3. `Volume` was not used because it is 0 for 3,457 early IXIC rows.
4. Cut the series into sliding windows of 60 days. The target is the next day's log-return.
5. Split the windows **in time order**, so the test period is never seen in training.
6. Standardised the features and the target using the training data only.

Daily log-return: mean about 0.04%, standard deviation about 1.25%, minimum -13.1%, maximum +13.3%.

| Split | Number of windows | Period (target dates) |
|---|---|---|
| Training | 8,840 | 1971-05-05 to 2006-05-10 |
| Validation | 1,894 | 2006-05-11 to 2013-11-15 |
| Test | 1,895 | 2013-11-18 to 2021-05-28 |

## 4. Performance Analysis

### Model settings

Both networks use the same settings. Only the recurrent layers are different.

- Two stacked recurrent layers with 64 and 32 units (SimpleRNN or LSTM)
- Dropout 0.2 after each recurrent layer
- Output layer with 1 unit (the next-day scaled return)
- Adam optimizer (learning rate 0.001), mean squared error loss
- Batch size 64, up to 40 epochs, early stopping (patience 8) and learning rate reduction on plateau (patience 3)
- Random seed 42

### Results on test windows

Metrics are computed on the unseen test period, one day ahead. Price metrics use the reconstructed close price. Direction accuracy is the share of days where up or down was predicted correctly.

| Method | RMSE | MAE | MAPE % | Direction accuracy % |
|---|---|---|---|---|
| Naive (yesterday's close) | 99.935 | 60.475 | 0.832 | 56.464 (always predict up) |
| LSTM | 100.248 | 60.810 | 0.837 | 51.451 |
| SimpleRNN | 101.935 | 62.007 | 0.850 | 49.499 |

![Loss curves](<img width="1077" height="354" alt="image" src="https://github.com/user-attachments/assets/b02ed5df-e016-4636-b232-dc67f1aa0ca1" />
)

![Actual vs predicted close](<img width="957" height="639" alt="image" src="https://github.com/user-attachments/assets/dda484d0-469d-4240-a7c7-3e50278c919f" />
)

### Analysis

- **Training behaviour:** the LSTM reached its best validation loss at epoch 9 and early stopping ended training at epoch 17. The SimpleRNN reached its best at epoch 12 and stopped at epoch 20. The learning rate was reduced several times for both models, but the validation loss did not improve.
- **Both networks learned very little.** Losses are on the standardised target, so a constant guess of the average training return scores 1.000 on the training data. The final training loss is about 0.96 to 0.97, which is only slightly better than this. On the validation data, the constant guess scores 1.605, while the best validation loss was 1.613 for the LSTM and 1.642 for the SimpleRNN. Neither model was better than the constant guess.
- **The gap between training and validation loss is not mainly overfitting.** The validation period (2006 to 2013) includes the 2008 financial crisis, so its returns are about 1.6 times more variable than in the training period. Even the constant guess scores 1.605 there. The test period is calmer (constant guess 1.108).
- **Neither model beat the naive baseline.** The naive forecast has the lowest error on all three price metrics (RMSE 99.935). The LSTM is very slightly worse (RMSE 100.248, 0.3% higher) and the SimpleRNN is worse (101.935, 2.0% higher).
- **LSTM vs SimpleRNN:** the LSTM is better on every metric, with an RMSE 1.7% lower (100.248 against 101.935). The difference is small. The LSTM also took about twice as long per epoch (about 9 to 12 seconds against 4 to 6 seconds in one Colab run; absolute times vary between runs). Its gates did not give a clear benefit here, which is plausible because the model effectively predicts near-zero returns.
- **The LSTM predicts almost no movement.** In the prediction plot, the predicted daily returns stay close to zero while actual returns move by 2% to 5%. As a result, the LSTM price line is almost the same as the naive "tomorrow = today" line. Both look very close to the actual price because the index moves only about 1% per day, so the price plot alone is not evidence of skill.
- **Direction accuracy is no better than chance.** The LSTM scored 51.5% and the SimpleRNN 49.5%. Both are below the 56.5% from always predicting "up", which works because the market rose in the test period. With 1,895 test days, one standard error is about 1.1 percentage points, so neither value is clearly different from 50%.
- **Why it is hard:** daily returns are mostly noise (efficient-market hypothesis), so a model that only uses past prices has little signal to learn. This result is expected and is not a coding error.
- **Next-day forecast:** the LSTM predicts a return of +0.020% for the day after 2021-05-28, giving a close of 13,751.51 against the last close of 13,748.74. This is essentially "no change" and should not be used for trading.

### Limitations

- Only one index (IXIC), one data split and one random seed were used.
- Only 2 features were used. Volume, news and other markets were not included.
- Only one-day-ahead prediction was tested.
- The validation period is much more volatile than the training and test periods, which makes validation loss hard to compare with training loss.
- This is a coursework prototype and not financial advice.

### Future work

- Test several data splits with walk-forward validation.
- Add features such as moving averages, RSI and other indices.
- Try GRU or bidirectional layers and different window lengths.
- Compare against a constant "average return" baseline in the evaluation table.
- Predict several days ahead.
## 5. Coding

The full code and outputs are in the notebook. It uses Python, TensorFlow/Keras, NumPy, pandas, Matplotlib and scikit-learn.

**How to run:** open the notebook in Google Colab and select **Runtime > Run all**. Upload `Market.csv` when the notebook asks for it, or put it in the Colab Files panel first.

| Step | What the code does |
|---|---|
| 1 | Loads `Market.csv` and selects one index |
| 2 | Plots the price and the daily return |
| 3 | Builds features and 60-day windows, splits in time order |
| 4 | Builds and trains the LSTM and the SimpleRNN |
| 5 | Shows loss curves, metrics and the prediction plot |
| 6 | Forecasts the next trading day |

Main model code:

```python
model = keras.Sequential([
    layers.Input(shape=(WINDOW, n_feat)),
    layers.LSTM(64, return_sequences=True),
    layers.Dropout(0.2),
    layers.LSTM(32),
    layers.Dropout(0.2),
    layers.Dense(1),
])
model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")
```

## References

- Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation, 9*(8), 1735-1780. https://doi.org/10.1162/neco.1997.9.8.1735
- Keras documentation. *LSTM layer*. https://keras.io/api/layers/recurrent_layers/lstm/
