"""
Hiperparametre Grid Deneyi — Beşiktaş LSTM
===========================================
GRID'deki değerlerin TÜM kombinasyonlarıyla modeli eğitir ve her eğitimin
VALIDATION (doğrulama) sonucunu CSV'ye yazar. Test kümesine DOKUNMAZ;
kazanan ayar seçildikten sonra test sonucu lstm_egitim.py ile bir kez alınır.

Model mimarisi ve veri hazırlığı lstm_egitim.py'den alınır, yani deney ile
son eğitim aynı modeli ve aynı veriyi kullanır.

Kullanım:
  Aşama 1 — tüm grid, tek seed (varsayılan seed 5):
      python grid_deney.py
  Aşama 2 — aşama 1'in en iyi 5 ayarı, 3 farklı seed ile:
      python grid_deney.py --top 5 --seeds 5 17 42
      (İLK seed aşama 1'in seed'i olmalı: en iyi 5 ayar onun sonuçlarına göre
      seçilir ve o seed tekrar eğitilmez. 17 ve 42 örnektir; aşama 2'den önce
      belirleyip sonra değiştirmeyin.)

  Paralel (4 süreç; her biri işlerin farklı dörtte birini alır):
      python grid_deney.py --parca 0/4 &
      python grid_deney.py --parca 1/4 &
      python grid_deney.py --parca 2/4 &
      python grid_deney.py --parca 3/4 &

  Kuru deneme (uçtan uca çalışıyor mu?):
      python grid_deney.py --epochs 2 --limit 2 --csv /tmp/deneme.csv

  Mac'in uyumasını engellemek için komutun başına: caffeinate -i

Çıktı: grid_sonuclari.csv → her eğitim için bir satır (ayar + val hataları)

Yarıda kalırsa: aynı komutu tekrar çalıştırın. CSV'de sonucu olan
eğitimler atlanır, kalanlardan devam edilir.
"""

import argparse
import fcntl
import itertools
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

BURASI = Path(__file__).resolve().parent    # bu dosyanın klasörü (egitim/)


# =============================================================================
# DENEY AYARLARI
# =============================================================================

# Denenecek değerler. Kombinasyon sayısı = değer sayılarının çarpımı.
GRID = {
    "optimizer": ["adam", "rmsprop"],
    "lr":        [0.0001, 0.0003, 0.001],
    "clipnorm":  [None, 1.0, 2.0],      # None → gradyan kırpma yok
    "batch":     [16, 32, 64],
}

MAX_EPOCHS = 30     # EarlyStopping genelde daha önce durdurur
PATIENCE   = 5      # lstm_egitim.py ile aynı

# Sonuç CSV'si — her eğitim için bir satır. Hatalar val kümesinde, orijinal
# birimde (congestion_ratio). Etkinlik / kötü hava: hedef saatte o durum
# varken yapılan tahminlerin MAE'si (proje önerisi: kriz anlarında da %20 altı).
SUTUNLAR = ["optimizer", "lr", "clipnorm", "batch", "seed",
            "val_mae", "val_rmse", "val_mae_etkinlik", "val_mae_kotu_hava",
            "en_iyi_epoch", "epochs_run", "sure_sn"]


# =============================================================================
# SONUÇ CSV'Sİ
# =============================================================================

def is_kimligi(ayar: dict, seed) -> tuple:
    """Bir eğitimi tanımlayan değerler. Sonucu CSV'de olan eğitimleri
    bulmak için kullanılır. CSV'de boş clipnorm NaN okunur → None yapılır."""
    clipnorm = None if pd.isna(ayar["clipnorm"]) else float(ayar["clipnorm"])
    return (ayar["optimizer"], float(ayar["lr"]), clipnorm,
            int(ayar["batch"]), int(seed))


def sonuclari_oku(csv_yolu: Path) -> pd.DataFrame:
    if not csv_yolu.exists() or csv_yolu.stat().st_size == 0:
        return pd.DataFrame(columns=SUTUNLAR)
    return pd.read_csv(csv_yolu)


def sonuc_ekle(csv_yolu: Path, satir: dict):
    """CSV'ye bir satır ekler. Paralel süreçler aynı anda yazıp satırları
    karıştırmasın diye dosya kilitlenir (dosya kapanınca kilit kalkar)."""
    with open(csv_yolu, "a", encoding="utf-8") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        baslik_yaz = f.tell() == 0          # dosya boşsa sütun adlarını da yaz
        pd.DataFrame([satir], columns=SUTUNLAR).to_csv(
            f, header=baslik_yaz, index=False)


def ayar_ortalamalari(df: pd.DataFrame) -> pd.DataFrame:
    """Her ayarın seed'ler üzerinden ortalama val_mae'si, en iyiden kötüye."""
    df = df.copy()
    df["clipnorm"] = df["clipnorm"].fillna("yok")   # groupby boşları atmasın
    return (df.groupby(list(GRID))["val_mae"]
              .agg(ortalama="mean", std="std", seed_sayisi="count")
              .sort_values("ortalama"))


def ozet_yazdir(csv_yolu: Path, n: int = 10):
    df = sonuclari_oku(csv_yolu)
    if df.empty:
        return
    print(f"\n  En iyi {n} ayar (val MAE, seed ortalaması) — {csv_yolu.name}:")
    print(ayar_ortalamalari(df).head(n).round(4).to_string())


# =============================================================================
# İŞ LİSTESİ — hangi (ayar, seed) eğitilecek?
# =============================================================================

def ayarlari_sec_tum() -> list[dict]:
    """GRID'in tüm kombinasyonları."""
    return [dict(zip(GRID, degerler))
            for degerler in itertools.product(*GRID.values())]


def ayarlari_sec(args, csv_yolu: Path) -> list[dict]:
    # Aşama 1: GRID'in tüm kombinasyonları
    if not args.top:
        return ayarlari_sec_tum()

    # Aşama 2: aşama 1'in en iyi K ayarı. Seçim SADECE --seeds'deki ilk seed'in
    # (aşama 1 seed'i) sonuçlarına göre yapılır; böylece aşama 2 yarıda kalıp
    # yeniden başlatılsa da, eklenen yeni seed'ler sıralamayı değiştirmez ve
    # hep aynı K ayar seçilir.
    df = sonuclari_oku(csv_yolu)
    asama1_seed = args.seeds[0]
    df = df[df["seed"] == asama1_seed]
    if df.empty:
        raise SystemExit(f"[HATA] {csv_yolu} içinde seed {asama1_seed} sonucu yok — "
                         f"--seeds'in ilk değeri aşama 1'in seed'i olmalı.")
    en_iyiler = ayar_ortalamalari(df).head(args.top).reset_index()
    return [{"optimizer": r.optimizer,
             "lr":        r.lr,
             "clipnorm":  None if r.clipnorm == "yok" else r.clipnorm,
             "batch":     r.batch}
            for r in en_iyiler.itertuples()]


# =============================================================================
# VERİ VE TEK EĞİTİM
# =============================================================================

def veriyi_hazirla(veri_yolu: str) -> dict:
    """lstm_egitim.py ile aynı adımlar. Test kümesi kullanılmaz."""
    from sklearn.preprocessing import MinMaxScaler
    from lstm_egitim import (load_and_prepare, create_sequences, split_data,
                             scale_sets, kume_maskeleri, SENARYO_COLS)

    df = load_and_prepare(veri_yolu)
    # + hedef saatteki etkinlik / kötü hava bayrakları (senaryo MAE'leri için)
    X, y, t, senaryo = create_sequences(df, ek_cols=list(SENARYO_COLS.values()))
    X_tr, y_tr, X_va, y_va, X_te, y_te = split_data(X, y, t)
    sx, sy = MinMaxScaler(), MinMaxScaler()
    X_tr, y_tr, X_va, y_va, _, _ = scale_sets(X_tr, y_tr, X_va, y_va, X_te, y_te, sx, sy)

    # Val örneklerinin senaryo bayrakları (val ile aynı sırada)
    _, val_maskesi, _ = kume_maskeleri(t)
    senaryo_val = senaryo[val_maskesi].reset_index(drop=True)
    assert len(senaryo_val) == len(y_va)

    return {"X_train": X_tr, "y_train": y_tr, "X_val": X_va, "y_val": y_va,
            "scaler_y": sy, "senaryo_val": senaryo_val}


def bir_egitim(ayar: dict, seed: int, veri: dict, epochs: int) -> dict:
    import tensorflow as tf
    from lstm_egitim import build_model, senaryo_mae, SEQUENCE_LEN, FEATURE_COLS

    tf.keras.backend.clear_session()        # önceki modeli bellekten at
    tf.keras.utils.set_random_seed(seed)    # ağırlıklar, Dropout, karıştırma

    model = build_model(
        input_shape=(SEQUENCE_LEN, len(FEATURE_COLS)),
        optimizer=ayar["optimizer"], lr=ayar["lr"], clipnorm=ayar["clipnorm"],
    )

    # Sadece EarlyStopping. ReduceLROnPlateau, aranan lr'nin etkisini
    # bulanıklaştırırdı; ModelCheckpoint her denemede aynı dosyaya yazardı.
    erken_durdur = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=PATIENCE, restore_best_weights=True)

    baslangic = time.time()
    gecmis = model.fit(
        veri["X_train"], veri["y_train"],
        validation_data=(veri["X_val"], veri["y_val"]),
        epochs=epochs, batch_size=int(ayar["batch"]),
        callbacks=[erken_durdur], verbose=0,
    )
    sure = time.time() - baslangic

    # Hatalar orijinal birimde (congestion_ratio, 0-1). Model burada en iyi
    # epoch'un ağırlıklarında (restore_best_weights).
    sy = veri["scaler_y"]
    tahmin = sy.inverse_transform(model.predict(veri["X_val"], verbose=0, batch_size=4096))
    gercek = sy.inverse_transform(veri["y_val"])
    hata = (tahmin - gercek).ravel()
    senaryolar = senaryo_mae(np.abs(hata), veri["senaryo_val"])

    val_loss = gecmis.history["val_loss"]
    return {
        **ayar,
        "seed":              seed,
        "val_mae":           round(float(np.mean(np.abs(hata))), 6),
        "val_rmse":          round(float(np.sqrt(np.mean(hata ** 2))), 6),
        "val_mae_etkinlik":  senaryolar["mae_etkinlik"],
        "val_mae_kotu_hava": senaryolar["mae_kotu_hava"],
        "en_iyi_epoch":      int(np.argmin(val_loss)) + 1,
        "epochs_run":        len(val_loss),
        "sure_sn":           round(sure),
    }


# =============================================================================
# ANA AKIŞ
# =============================================================================

def argumanlari_oku():
    p = argparse.ArgumentParser(description="Beşiktaş LSTM — hiperparametre grid deneyi")
    p.add_argument("--data",   default=str(BURASI / "lstm_egitim_verisi.parquet"))
    p.add_argument("--csv",    default=str(BURASI / "grid_sonuclari.csv"),
                   help="sonuçların yazılacağı CSV (varsa kaldığı yerden devam)")
    p.add_argument("--seeds",  type=int, nargs="+", default=[5],
                   help="her ayarın eğitileceği seed'ler (varsayılan: 5)")
    p.add_argument("--top",    type=int, default=None,
                   help="aşama 2: tüm grid yerine CSV'deki en iyi K ayarı çalıştır")
    p.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    p.add_argument("--parca",  default="0/1",
                   help="paralel çalıştırma: i/n → işlerin i. parçası (0'dan başlar)")
    p.add_argument("--limit",  type=int, default=None,
                   help="en fazla bu kadar eğitim yap (kuru deneme için)")
    return p.parse_args()


def main():
    args = argumanlari_oku()
    csv_yolu = Path(args.csv)
    csv_yolu.parent.mkdir(parents=True, exist_ok=True)

    parca_i, parca_n = (int(x) for x in args.parca.split("/"))
    if not 0 <= parca_i < parca_n:
        raise SystemExit(f"[HATA] --parca {args.parca} geçersiz (ör. 0/4, 1/4, 2/4, 3/4)")

    # 1) İş listesi: her ayar × her seed
    ayarlar = ayarlari_sec(args, csv_yolu)
    isler = [(ayar, seed) for ayar in ayarlar for seed in args.seeds]

    # 2) Paralel çalışmada bu süreç sadece kendi payını alır:
    #    parça i/n → i., i+n., i+2n. ... işler
    isler = isler[parca_i::parca_n]

    # 3) Sonucu CSV'de olanları atla (kaldığı yerden devam)
    bitmisler = {is_kimligi(satir, satir["seed"])
                 for satir in sonuclari_oku(csv_yolu).to_dict("records")}
    kalan = [(ayar, seed) for ayar, seed in isler
             if is_kimligi(ayar, seed) not in bitmisler]
    bitmis_sayisi = len(isler) - len(kalan)
    if args.limit is not None:
        kalan = kalan[:args.limit]

    mod = f"aşama 2 — en iyi {args.top}" if args.top else "aşama 1 — tüm grid"
    print(f"\n  Mod        : {mod}")
    print(f"  Ayar       : {len(ayarlar)}   Seed: {args.seeds}   Parça: {args.parca}")
    print(f"  İş         : {len(isler)} (bu parça)  →  bitmiş {bitmis_sayisi}, "
          f"çalışacak {len(kalan)}"
          + (f" (--limit {args.limit})" if args.limit is not None else ""))
    print(f"  Max epoch  : {args.epochs} (EarlyStopping patience {PATIENCE})")
    print(f"  CSV        : {csv_yolu}")
    if args.top:
        n_asama1 = (sonuclari_oku(csv_yolu)["seed"] == args.seeds[0]).sum()
        print(f"\n  Seçim ölçütü: seed {args.seeds[0]}'in {n_asama1} sonucu "
              f"(aşama 1'de {len(ayarlari_sec_tum())} olmalı)")
        print("  Seçilen ayarlar:")
        for ayar in ayarlar:
            print(f"    {ayar}")
    if not kalan:
        print("\n  Çalışacak iş yok.")
        ozet_yazdir(csv_yolu)
        return

    # 4) TensorFlow: GPU kapalı (Metal'de LSTM bozuk), sonuçlar tekrarlanabilir
    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")
    tf.config.experimental.enable_op_determinism()
    print(f"  Cihaz      : {[d.device_type for d in tf.config.get_visible_devices()]}")

    # 5) Veri bir kez hazırlanır, tüm eğitimler aynı veriyi kullanır
    veri = veriyi_hazirla(args.data)

    # 6) Eğitimler
    print(f"\n  Deney başlıyor — {len(kalan)} eğitim\n")
    baslangic = time.time()
    for n, (ayar, seed) in enumerate(kalan, 1):
        etiket = (f"{ayar['optimizer']:<7} lr={ayar['lr']:<7g} "
                  f"clip={str(ayar['clipnorm']):<4} batch={ayar['batch']:<4} seed={seed}")
        print(f"  [{n:>3}/{len(kalan)}] {etiket} ...", end="", flush=True)
        try:
            satir = bir_egitim(ayar, seed, veri, args.epochs)
        except Exception as e:                 # bir ayar hata verirse deney sürsün
            print(f"  HATA: {e}")
            continue
        sonuc_ekle(csv_yolu, satir)

        gecen = time.time() - baslangic
        kalan_sn = gecen / n * (len(kalan) - n)
        print(f"  val_mae={satir['val_mae']:.4f}  epoch={satir['epochs_run']:>2}  "
              f"{satir['sure_sn'] / 60:4.1f} dk  (kalan ~{kalan_sn / 3600:.1f} sa)")

    print(f"\n  Bitti — toplam {(time.time() - baslangic) / 3600:.2f} saat")
    ozet_yazdir(csv_yolu)


if __name__ == "__main__":
    main()
