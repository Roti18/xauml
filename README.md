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

### Paper trading (MT5 demo)

MT5 harus terbuka, login ke demo account, dan tombol Algo Trading menyala. Script menolak jalan di real account. Jalankan sekali sehari setelah candle D1 close (sekitar jam 05.00 sampai 06.00 WIB).

```
.venv\Scripts\python paper.py --smoke      # sekali saja: test order benar-benar ter-fill
.venv\Scripts\python paper.py              # harian: tutup posisi expired, cek signal, entry BUY kalau ada
.venv\Scripts\python paper.py --dry-run    # sama tapi order tidak dikirim
.venv\Scripts\python paper.py --report     # evaluasi trade yang sudah close vs hasil backtest
.venv\Scripts\python paper.py --fallback   # BUY LIMIT yang belum ter-fill diganti market BUY
.venv\Scripts\python paper.py --no-filter  # side test tanpa trend filter MA200, magic dan log terpisah
.venv\Scripts\python paper_scalp.py        # semi scalper M5, jalan terus sampai Ctrl+C
```

Entry pakai BUY LIMIT 0.25 ATR di bawah harga (`ENTRY_LIMIT_ATR` di `config.py`). Kalau sampai sebelum candle D1 close belum ter-fill, `--fallback` cancel limit lalu buy di market dengan SL/TP yang sama.

Otomatis lewat Windows Task Scheduler dengan `run_daily.bat`: task `xauml daily` Senin sampai Jumat 06:30 WIB, task `xauml fallback` Selasa sampai Sabtu 03:30 WIB. Task dijalankan tersembunyi (`conhost.exe --headless`), jadi tidak muncul jendela cmd. Output di `results/daily.log`. Laptop harus menyala, MT5 terbuka, dan Algo Trading aktif.

Dengan risk 1% dan SL 2 ATR D1, lot minimum 0.01 butuh equity sekitar $24.000 (ATR Desember 2026). Account lebih kecil tidak bisa entry dengan aturan ini.

Untuk simulasi saldo tertentu, salin `.env.example` ke `.env` lalu isi `BALANCE` (dalam mata uang account). Kalau kosong, lot dihitung dari equity asli di MT5.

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
| `experiment_entry.py` | Perbandingan cara entry di M15 |
| `intraday.py` | Model day trading (M15) dan scalping (M5), CV saja |
| `ea_backtest.py` | Tiruan EA dari Facebook (EMA, liquidity sweep S/R, 2 layer, hedge, exit 3 jam), tanpa ML |
| `fetch_macro.py` | Download DXY dan US10Y harian |
| `paper.py` | Paper trading di MT5 demo |
| `paper_scalp.py` | Paper trading semi scalper M5 di MT5 demo, loop setiap candle M5 |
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
- [x] Script paper trading semi otomatis (`paper.py`), dry-run dan order_check lolos
- [ ] Paper trading live di MT5 demo account, minimal 20 trade
- [x] Entry di M15 untuk hari dengan buy signal dari D1 (limit 0.25 ATR atau buy di close: return/drawdown 5.4 vs 4.4 market open, dipakai di `paper.py`)
- [x] Sell signal hanya di bawah MA200 (tidak membantu: win rate sell 51%, drawdown 2x lipat, tetap buy only)
- [x] Model intraday `intraday.py`: day trading M15 dan scalping M5 (banyak entry per hari rugi karena spread, hanya threshold tinggi dengan D1 filter yang positif, sekitar 1 trade per minggu)
- [x] Tiruan EA Facebook `ea_backtest.py`: win rate 66% tapi rugi setelah spread (M15 profit factor 0.87, M5 0.67), hedge sama saja dengan stop loss plus spread ekstra
- [ ] News features
