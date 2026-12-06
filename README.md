# xauml

Riset machine learning untuk trading XAUUSD (gold). Model LightGBM membaca candle D1 dan memutuskan kapan entry buy, dengan trend filter MA200 dan position sizing berbasis risk 1% per trade.

Ini project riset, bukan trading signal. Belum ada bukti profit di real account.

## How it works

1. Features dari price saja: return beberapa periode, ATR, RSI, jarak ke moving average, posisi price dalam range 1 hari sampai 1 tahun.
2. Triple barrier labeling: take profit dan stop loss di 2 ATR, posisi ditutup paksa setelah 20 candle.
3. Walk-forward validation per tahun (2010 sampai 2023) dengan purge, holdout 2024 sampai 2025, lalu forward test di data baru 2026.
4. Backtest satu posisi dalam satu waktu, sudah termasuk biaya spread.

## Results

| Period | Return | Max drawdown |
|---|---|---|
| CV 2010 sampai 2023 | +35% | 6% |
| Forward Feb sampai Nov 2026 (gold turun 32%) | -2.2% | 3.4% |

Angka dalam persen account dengan risk 1% per trade, return dijumlahkan tanpa compounding. Yang sudah dicoba dan tidak berhasil: model H1 untuk day trading, sell signal tanpa trend filter, macro features harian (DXY, US10Y yield).

## Setup

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Dataset tidak ikut di repo. Taruh di folder `data/`:

- `XAU_1d_data.csv` dan timeframe lain dari Kaggle dataset `novandraanugrah/xauusd-gold-price-historical-data-2004-2024`
- `XAUUSD_D1_mt5.csv`, hasil Export Bars D1 dari MT5 (demo account MetaQuotes) untuk data terbaru
- `macro_daily.csv` dari `fetch_macro.py` (opsional)

## How to run

```
.venv\Scripts\python check.py       # cek data leakage dan logic backtest
.venv\Scripts\python train.py       # walk-forward CV dan final model
.venv\Scripts\python evaluate.py    # backtest CV, pilih threshold
.venv\Scripts\python test.py        # holdout, jarang dijalankan
.venv\Scripts\python forward.py     # forward test di data MT5 baru
```

Semua parameter ada di `config.py`. Output tersimpan di `results/`, history setiap run ada di `results/history.csv`.

## Files

| File | Description |
|---|---|
| `config.py` | Semua parameter |
| `data.py` | CSV loader, features, labels |
| `cv.py` | Walk-forward folds |
| `train.py` | Training CV dan final model |
| `evaluate.py` | Backtest, metrics, pemilihan threshold |
| `test.py` | Holdout test |
| `forward.py` | Forward test di data baru |
| `experiment.py` | Grid search setup di CV |
| `experiment_filters.py` | Perbandingan trend filter dan position sizing |
| `fetch_macro.py` | Download DXY dan US10Y harian |
| `check.py` | Sanity check |

## Roadmap

- [x] Data pipeline, features, triple barrier labels
- [x] Walk-forward CV dengan purge dan data leakage check
- [x] Model H1 untuk day trading (tidak lolos holdout)
- [x] Higher timeframe features dan macro features DXY, US10Y (macro tidak membantu)
- [x] Grid experiment H4 dan D1, mode buy only, buy dan sell, sell dengan threshold ketat
- [x] Holdout test 2024 sampai 2025
- [x] Forward test data MT5 Feb sampai Nov 2026
- [x] Trend filter MA200 dan position sizing risk 1% per trade
- [ ] Paper trading semi otomatis di MT5 demo account
- [ ] Entry di M15 untuk hari dengan buy signal dari D1
- [ ] Sell signal hanya di bawah MA200
- [ ] News features
