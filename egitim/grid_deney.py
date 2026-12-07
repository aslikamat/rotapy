"""
Hiperparametre Grid Deneyi — Beşiktaş LSTM
===========================================
GRID'deki değerlerin TÜM kombinasyonlarını eğitir ve her eğitimin
VALIDATION sonucunu CSV'ye yazar. Test kümesine DOKUNMAZ — kazanan ayar
seçildikten sonra test sonucu lstm_egitim.py ile bir kez alınır.

Mimari (64-32 LSTM, Dropout 0.2, BatchNorm, Dense 16) ve veri hazırlığı
lstm_egitim.py'den import edilir; deney ile son eğitim aynı veriyi görür.

Aşamalar:
  Aşama 1 — tüm grid, tek seed:
      python grid_deney.py
  Aşama 2 — en iyi K ayar, birden fazla seed (CSV'deki sonuçlara göre):
      python grid_deney.py --top 5 --seeds 0 1 2 3 4
      (seed 0 aşama 1'de eğitildiği için tekrar eğitilmez, CSV'den alınır)

Kaldığı yerden devam:
  Her eğitim bitince CSV'ye bir satır eklenir. Script yarıda kesilirse
  aynı komutla tekrar çalıştırın; CSV'de olan (ayar, seed) atlanır.

Paralel çalıştırma (CPU'da her süreç ~1 çekirdek kullanıyor):
  python grid_deney.py --parca 0/3 &
  python grid_deney.py --parca 1/3 &
  python grid_deney.py --parca 2/3 &
  Her süreç kombinasyonların farklı üçte birini alır, hepsi aynı CSV'ye yazar.

Kuru deneme (uçtan uca çalışıyor mu?):
  python grid_deney.py --epochs 2 --limit 2 --csv /tmp/deneme.csv

Mac'in uyumasını engellemek için:
  caffeinate -i python grid_deney.py
"""

import argparse
import fcntl
import itertools
import os
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

BURASI = Path(__file__).resolve().parent

# =============================================================================
# DENEY AYARLARI
# =============================================================================

# Denenecek değerler — kombinasyon sayısı = değer sayılarının çarpımı
GRID = {
    "optimizer": ["adam", "adamw", "rmsprop"],
    "lr":        [0.0001, 0.0003, 0.001],
    "clipnorm":  [None, 1.0, 5.0],      # None → gradyan kırpma yok
    "batch":     [32, 64, 128],
}

MAX_EPOCHS = 30     # EarlyStopping genelde daha önce durdurur
PATIENCE   = 5      # lstm_egitim.py ile aynı

CSV_SUTUNLARI = ["optimizer", "lr", "clipnorm", "batch", "seed",
                 "val_mae", "val_rmse", "en_iyi_epoch", "epochs_run",
                 "sure_sn", "zaman"]


# =============================================================================
# CSV — kaldığı yerden devam ve paralel süreçlerden güvenli yazma
# =============================================================================

def anahtar(optimizer, lr, clipnorm, batch, seed) -> tuple:
    """(ayar, seed) için karşılaştırılabilir anahtar. CSV'den okunan boş
    clipnorm (NaN) ile None aynı kabul edilir."""
    if clipnorm is None or (isinstance(clipnorm, float) and np.isnan(clipnorm)):
        clipnorm = None
    else:
        clipnorm = float(clipnorm)
    return (str(optimizer), float(lr), clipnorm, int(batch), int(seed))


def csv_oku(csv_yolu: Path) -> pd.DataFrame:
    if csv_yolu.exists() and csv_yolu.stat().st_size > 0:
        return pd.read_csv(csv_yolu)
    return pd.DataFrame(columns=CSV_SUTUNLARI)


def yapilanlar(csv_yolu: Path) -> set:
    df = csv_oku(csv_yolu)
    return {anahtar(r.optimizer, r.lr, r.clipnorm, r.batch, r.seed)
            for r in df.itertuples()}


def csv_satir_ekle(csv_yolu: Path, satir: dict):
    """Kilitleyerek ekler — paralel süreçler aynı anda yazsa da satırlar
    karışmaz. Başlık sadece dosya boşsa yazılır."""
    csv_yolu.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_yolu, "a", encoding="utf-8") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            bos = f.tell() == 0
            pd.DataFrame([satir], columns=CSV_SUTUNLARI).to_csv(
                f, header=bos, index=False)
            f.flush()
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


# =============================================================================
# DENENECEK İŞLER
# =============================================================================

def tum_ayarlar() -> list[dict]:
    anahtarlar = list(GRID)
    return [dict(zip(anahtarlar, d)) for d in itertools.product(*GRID.values())]


def en_iyi_ayarlar(csv_yolu: Path, k: int) -> list[dict]:
    """CSV'deki sonuçlardan, seed'ler üzerinden ortalama val_mae'si en düşük
    k ayarı döndürür (aşama 2 için)."""
    df = csv_oku(csv_yolu)
    if df.empty:
        raise SystemExit(f"[HATA] {csv_yolu} boş — önce aşama 1'i çalıştırın.")
    df["clipnorm"] = df["clipnorm"].fillna(-1.0)      # -1 → "kırpma yok"
    ozet = (df.groupby(list(GRID))["val_mae"].mean()
              .sort_values().head(k).reset_index())
    return [{"optimizer": str(r.optimizer), "lr": float(r.lr),
             "clipnorm": None if r.clipnorm == -1.0 else float(r.clipnorm),
             "batch": int(r.batch)}
            for r in ozet.itertuples()]


# =============================================================================
# TEK EĞİTİM
# =============================================================================

def bir_egitim(ayar: dict, seed: int, veri: dict, epochs: int) -> dict:
    import tensorflow as tf
    from lstm_egitim import build_model, SEQUENCE_LEN, FEATURE_COLS

    tf.keras.backend.clear_session()        # önceki modeli bellekten at
    tf.keras.utils.set_random_seed(seed)    # ağırlıklar, Dropout, karıştırma

    model = build_model(
        input_shape=(SEQUENCE_LEN, len(FEATURE_COLS)),
        optimizer=ayar["optimizer"], lr=ayar["lr"], clipnorm=ayar["clipnorm"],
    )

    # Sadece EarlyStopping: ReduceLROnPlateau aranan lr'nin etkisini
    # bulanıklaştırır, ModelCheckpoint her denemede aynı dosyaya yazar.
    es = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=PATIENCE, restore_best_weights=True)

    t0 = time.time()
    h = model.fit(
        veri["X_train"], veri["y_train"],
        validation_data=(veri["X_val"], veri["y_val"]),
        epochs=epochs, batch_size=int(ayar["batch"]),
        callbacks=[es], verbose=0,
    )
    sure = time.time() - t0

    # Val hatası ORİJİNAL birimde (congestion_ratio, 0-1)
    sy = veri["scaler_y"]
    y_pred = sy.inverse_transform(model.predict(veri["X_val"], verbose=0,
                                                batch_size=1024))
    y_true = sy.inverse_transform(veri["y_val"])
    hata = y_pred - y_true

    val_loss = h.history["val_loss"]
    return {
        **ayar,
        "seed":         seed,
        "val_mae":      round(float(np.mean(np.abs(hata))), 6),
        "val_rmse":     round(float(np.sqrt(np.mean(hata ** 2))), 6),
        "en_iyi_epoch": int(np.argmin(val_loss)) + 1,
        "epochs_run":   len(val_loss),
        "sure_sn":      round(sure),
        "zaman":        datetime.now().isoformat(timespec="seconds"),
    }


# =============================================================================
# ANA FONKSİYON
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Beşiktaş LSTM — hiperparametre grid deneyi")
    parser.add_argument("--data",   default=str(BURASI / "lstm_egitim_verisi.parquet"))
    parser.add_argument("--csv",    default=str(BURASI / "grid_sonuclari.csv"),
                        help="sonuçların yazılacağı CSV (varsa kaldığı yerden devam)")
    parser.add_argument("--seeds",  type=int, nargs="+", default=[0],
                        help="her ayarın eğitileceği seed'ler (varsayılan: 0)")
    parser.add_argument("--top",    type=int, default=None,
                        help="aşama 2: tüm grid yerine CSV'deki en iyi K ayarı çalıştır")
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--parca",  default="0/1",
                        help="paralel çalıştırma: i/n → işlerin i. parçası (0'dan başlar)")
    parser.add_argument("--limit",  type=int, default=None,
                        help="en fazla bu kadar eğitim yap (kuru deneme için)")
    args = parser.parse_args()

    csv_yolu = Path(args.csv)
    parca_i, parca_n = (int(x) for x in args.parca.split("/"))
    if not 0 <= parca_i < parca_n:
        raise SystemExit(f"[HATA] --parca {args.parca} geçersiz (ör. 0/3, 1/3, 2/3)")

    # --- İş listesi: (ayar, seed) çiftleri ---
    ayarlar = en_iyi_ayarlar(csv_yolu, args.top) if args.top else tum_ayarlar()
    isler   = [(a, s) for a in ayarlar for s in args.seeds]
    isler   = [is_ for j, is_ in enumerate(isler) if j % parca_n == parca_i]
    bitmis  = yapilanlar(csv_yolu)
    kalan   = [(a, s) for a, s in isler if anahtar(**a, seed=s) not in bitmis]
    bitmis_sayisi = len(isler) - len(kalan)
    if args.limit is not None:
        kalan = kalan[:args.limit]

    print(f"\n  Mod        : {'aşama 2 — en iyi ' + str(args.top) if args.top else 'aşama 1 — tüm grid'}")
    print(f"  Ayar       : {len(ayarlar)}   Seed: {args.seeds}   Parça: {args.parca}")
    print(f"  İş         : {len(isler)} (bu parça)  →  bitmiş {bitmis_sayisi}, "
          f"çalışacak {len(kalan)}")
    print(f"  Max epoch  : {args.epochs} (EarlyStopping patience {PATIENCE})")
    print(f"  CSV        : {csv_yolu}")
    if args.top:
        print(f"\n  Seçilen ayarlar:")
        for a in ayarlar:
            print(f"    {a}")
    if not kalan:
        print("\n  Çalışacak iş yok.")
        ozet_yazdir(csv_yolu)
        return

    # --- TensorFlow: GPU kapalı (Metal'de LSTM bozuk), deterministik ---
    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")
    tf.config.experimental.enable_op_determinism()
    print(f"  Cihaz      : {[d.device_type for d in tf.config.get_visible_devices()]}")

    # --- Veri BİR KEZ hazırlanır (lstm_egitim.py ile aynı adımlar) ---
    from sklearn.preprocessing import MinMaxScaler
    from lstm_egitim import load_and_prepare, create_sequences, split_data, scale_sets

    df = load_and_prepare(args.data)
    X, y, t = create_sequences(df)
    del df
    X_tr, y_tr, X_va, y_va, X_te, y_te = split_data(X, y, t)
    del X, y, t
    sx, sy = MinMaxScaler(), MinMaxScaler()
    X_tr, y_tr, X_va, y_va, X_te, y_te = scale_sets(X_tr, y_tr, X_va, y_va, X_te, y_te, sx, sy)
    del X_te, y_te                         # test kümesi bu deneyde KULLANILMAZ
    veri = {"X_train": X_tr, "y_train": y_tr, "X_val": X_va, "y_val": y_va,
            "scaler_y": sy}

    # --- Eğitim döngüsü ---
    print(f"\n  Deney başlıyor — {len(kalan)} eğitim\n")
    baslangic = time.time()
    for n, (ayar, seed) in enumerate(kalan, 1):
        etiket = (f"{ayar['optimizer']:<7} lr={ayar['lr']:<7g} "
                  f"clip={str(ayar['clipnorm']):<4} batch={ayar['batch']:<4} seed={seed}")
        print(f"  [{n:>3}/{len(kalan)}] {etiket} ...", end="", flush=True)
        try:
            satir = bir_egitim(ayar, seed, veri, args.epochs)
        except Exception as e:                 # bir ayar patlarsa deney sürsün
            print(f"  HATA: {e}")
            continue
        csv_satir_ekle(csv_yolu, satir)

        gecen = time.time() - baslangic
        kalan_sn = gecen / n * (len(kalan) - n)
        print(f"  val_mae={satir['val_mae']:.4f}  epoch={satir['epochs_run']:>2}  "
              f"{satir['sure_sn'] / 60:4.1f} dk  (kalan ~{kalan_sn / 3600:.1f} sa)")

    print(f"\n  Bitti — toplam {(time.time() - baslangic) / 3600:.2f} saat")
    ozet_yazdir(csv_yolu)


def ozet_yazdir(csv_yolu: Path, n: int = 10):
    """Seed'ler üzerinden ortalama val_mae'ye göre en iyi n ayar."""
    df = csv_oku(csv_yolu)
    if df.empty:
        return
    df["clipnorm"] = df["clipnorm"].fillna("yok")
    ozet = (df.groupby(list(GRID))["val_mae"]
              .agg(ortalama="mean", std="std", seed_sayisi="count")
              .sort_values("ortalama").head(n))
    print(f"\n  En iyi {n} ayar (val MAE, seed ortalaması) — {csv_yolu.name}:")
    print(ozet.round(4).to_string())


if __name__ == "__main__":
    main()
