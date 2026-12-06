# xauml

Riset machine learning untuk trading XAUUSD (emas). Model LightGBM membaca candle D1 dan memutuskan kapan masuk posisi buy, dengan filter tren MA200 dan ukuran lot berbasis risiko 1% per trade.

Ini proyek riset, bukan sinyal trading. Belum ada bukti profit di akun real.

## Cara kerja

1. Fitur dari harga saja: return beberapa periode, ATR, RSI, jarak ke moving average, posisi harga dalam range 1 hari sampai 1 tahun.
2. Label triple barrier: TP dan SL di 2 ATR, posisi ditutup paksa setelah 20 candle.
3. Validasi walk-forward per tahun (2010 sampai 2023) dengan purge, holdout 2024 sampai 2025, lalu forward test di data baru 2026.
4. Backtest satu posisi dalam satu waktu, termasuk biaya spread.

## Hasil sejauh ini

| Periode | Return | Max drawdown |
|---|---|---|
| CV 2010 sampai 2023 | +35% | 6% |
| Forward Feb sampai Nov 2026 (emas turun 32%) | -2.2% | 3.4% |

Angka dalam persen akun dengan risiko 1% per trade, return dijumlahkan tanpa compounding. Yang sudah dicoba dan tidak berhasil: model H1 untuk day trading, sinyal sell tanpa filter tren, fitur makro harian (DXY, yield US10Y).

## Setup

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Data tidak ikut di repo. Taruh di folder `data/`:

- `XAU_1d_data.csv` dan timeframe lain dari Kaggle dataset `novandraanugrah/xauusd-gold-price-historical-data-2004-2024`
- `XAUUSD_D1_mt5.csv`, export Bars D1 dari MT5 (akun demo MetaQuotes) untuk data terbaru
- `macro_daily.csv` dari `fetch_macro.py` (opsional)

## Menjalankan

```
.venv\Scripts\python check.py       # cek kebocoran data dan logika backtest
.venv\Scripts\python train.py       # walk-forward CV dan model final
.venv\Scripts\python evaluate.py    # backtest CV, pilih threshold
.venv\Scripts\python test.py        # holdout, jarang dijalankan
.venv\Scripts\python forward.py     # forward test di data MT5 baru
```

Semua pengaturan ada di `config.py`. Hasil tersimpan di `results/`, riwayat setiap run di `results/history.csv`.

## File

| File | Isi |
|---|---|
| `config.py` | Semua parameter |
| `data.py` | Loader CSV, fitur, label |
| `cv.py` | Fold walk-forward |
| `train.py` | Training CV dan model final |
| `evaluate.py` | Backtest, metrik, pemilihan threshold |
| `test.py` | Uji holdout |
| `forward.py` | Uji data baru |
| `experiment.py` | Grid setup di CV |
| `experiment_filters.py` | Perbandingan filter tren dan sizing |
| `fetch_macro.py` | Download DXY dan US10Y harian |
| `check.py` | Sanity check |

## Rencana

- [x] Pipeline data, fitur, label triple barrier
- [x] Walk-forward CV dengan purge dan sanity check kebocoran data
- [x] Model H1 untuk day trading (tidak lolos holdout)
- [x] Fitur timeframe besar dan fitur makro harian DXY, US10Y (makro tidak membantu)
- [x] Grid eksperimen H4 dan D1, mode buy only, buy dan sell, sell dengan threshold ketat
- [x] Holdout 2024 sampai 2025
- [x] Forward test data MT5 Feb sampai Nov 2026
- [x] Filter tren MA200 dan sizing risiko 1% per trade
- [ ] Paper trading semi otomatis di akun demo MT5
- [ ] Entry di M15 untuk hari dengan sinyal buy dari D1
- [ ] Sinyal sell hanya di bawah MA200
- [ ] Fitur berita
