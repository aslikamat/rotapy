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
  Aşama 2 — aşama 1'in en iyi 5 ayarı, 5 farklı seed ile:
      python grid_deney.py --top 5 --seeds 5 17 42 123 2027
      (seed 5 aşama 1'de zaten eğitildi, tekrar eğitilmez. Diğer seed'ler
      örnektir; sonuçları görmeden önce belirleyip değiştirmeyin.)

  Paralel (4 süreç; her biri işlerin farklı dörtte birini alır):
      python grid_deney.py --parca 0/4 &
      python grid_deney.py --parca 1/4 &
      python grid_deney.py --parca 2/4 &
      python grid_deney.py --parca 3/4 &

  Kuru deneme (uçtan uca çalışıyor mu?):
      python grid_deney.py --epochs 2 --limit 2 --csv /tmp/deneme.csv

  Mac'in uyumasını engellemek için komutun başına: caffeinate -i

Çıktılar:
  grid_sonuclari.csv          → her eğitim için bir satır (val hataları, ortam)
  grid_sonuclari_egriler.csv  → her eğitimin epoch epoch öğrenme eğrisi

Yarıda kalırsa: aynı komutu tekrar çalıştırın. CSV'de sonucu olan
eğitimler atlanır, kalanlardan devam edilir.
"""

import argparse
import fcntl
import itertools
import time
import warnings
from datetime import datetime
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

# İstanbul trafiğinin zirve saatleri (hedef saatin saati): 07–10 ve 17–20
ZIRVE_SAATLER = [7, 8, 9, 17, 18, 19]

# Sonuç CSV'si — her eğitim için bir satır
SUTUNLAR = ["optimizer", "lr", "clipnorm", "batch", "seed",
            "val_mae", "val_rmse", "val_r2", "val_mae_zirve", "val_p95_hata",
            "train_mae", "en_iyi_epoch", "epochs_run", "sure_sn",
            "git_commit", "veri_satir", "tf_surumu", "zaman"]

# Öğrenme eğrileri CSV'si — her eğitimin her epoch'u için bir satır.
# loss: ölçeklenmiş değerler üzerinde MSE (modelin optimize ettiği değer).
# mae : orijinal birimde (congestion_ratio). train_* değerleri epoch boyunca
#       Dropout açıkken toplanan ortalamadır, bu yüzden gerçek train hatasından
#       biraz yüksek görünür; gerçek değer sonuç CSV'sindeki train_mae'dir.
EGRI_SUTUNLARI = ["optimizer", "lr", "clipnorm", "batch", "seed", "epoch",
                  "train_loss", "val_loss", "train_mae", "val_mae"]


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


def csv_ekle(csv_yolu: Path, satirlar: list[dict], sutunlar: list[str]):
    """CSV'ye satır(lar) ekler. Paralel süreçler aynı anda yazıp satırları
    karıştırmasın diye dosya kilitlenir (dosya kapanınca kilit kalkar)."""
    with open(csv_yolu, "a", encoding="utf-8") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        baslik_yaz = f.tell() == 0          # dosya boşsa sütun adlarını da yaz
        pd.DataFrame(satirlar, columns=sutunlar).to_csv(
            f, header=baslik_yaz, index=False)


def git_surumu() -> str:
    """Kodun git commit'i; commit edilmemiş değişiklik varsa '+degisik' eklenir."""
    import subprocess
    try:
        commit = subprocess.run(["git", "-C", str(BURASI), "rev-parse", "--short", "HEAD"],
                                capture_output=True, text=True, check=True).stdout.strip()
        degisik = subprocess.run(["git", "-C", str(BURASI), "status", "--porcelain",
                                  "--untracked-files=no"],
                                 capture_output=True, text=True, check=True).stdout.strip()
        return commit + ("+degisik" if degisik else "")
    except Exception:
        return "bilinmiyor"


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

def ayarlari_sec(args, csv_yolu: Path) -> list[dict]:
    # Aşama 1: GRID'in tüm kombinasyonları
    if not args.top:
        return [dict(zip(GRID, degerler))
                for degerler in itertools.product(*GRID.values())]

    # Aşama 2: CSV'deki en iyi K ayar
    df = sonuclari_oku(csv_yolu)
    if df.empty:
        raise SystemExit(f"[HATA] {csv_yolu} boş — önce aşama 1'i çalıştırın.")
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
                             scale_sets, TRAIN_END, VAL_END)

    df = load_and_prepare(veri_yolu)
    veri_satir = len(df)
    X, y, t = create_sequences(df)
    X_tr, y_tr, X_va, y_va, X_te, y_te = split_data(X, y, t)
    sx, sy = MinMaxScaler(), MinMaxScaler()
    X_tr, y_tr, X_va, y_va, _, _ = scale_sets(X_tr, y_tr, X_va, y_va, X_te, y_te, sx, sy)

    # Val örneklerinin hedef saatleri (split_data'daki val koşuluyla aynı) →
    # zirve saat MAE'si için
    val_maskesi = (t >= np.datetime64(TRAIN_END)) & (t < np.datetime64(VAL_END))
    val_saat = pd.DatetimeIndex(t[val_maskesi]).hour.to_numpy()
    assert len(val_saat) == len(y_va)

    return {"X_train": X_tr, "y_train": y_tr, "X_val": X_va, "y_val": y_va,
            "scaler_y": sy, "val_zirve": np.isin(val_saat, ZIRVE_SAATLER),
            "veri_satir": veri_satir}


def bir_egitim(ayar: dict, seed: int, veri: dict, epochs: int) -> tuple[dict, list[dict]]:
    """Bir ayarı eğitir. Döndürür: (sonuç satırı, öğrenme eğrisi satırları)."""
    import tensorflow as tf
    from lstm_egitim import build_model, SEQUENCE_LEN, FEATURE_COLS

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

    def tahmin_hatasi(X, y):
        tahmin = sy.inverse_transform(model.predict(X, verbose=0, batch_size=4096))
        gercek = sy.inverse_transform(y)
        return (tahmin - gercek).ravel(), gercek.ravel()

    hata, gercek = tahmin_hatasi(veri["X_val"], veri["y_val"])
    train_hata, _ = tahmin_hatasi(veri["X_train"], veri["y_train"])
    mutlak = np.abs(hata)
    r2 = 1 - np.sum(hata ** 2) / np.sum((gercek - gercek.mean()) ** 2)

    gecmis = gecmis.history
    val_loss = gecmis["val_loss"]
    sonuc = {
        **ayar,
        "seed":          seed,
        "val_mae":       round(float(mutlak.mean()), 6),
        "val_rmse":      round(float(np.sqrt(np.mean(hata ** 2))), 6),
        "val_r2":        round(float(r2), 6),
        "val_mae_zirve": round(float(mutlak[veri["val_zirve"]].mean()), 6),
        "val_p95_hata":  round(float(np.percentile(mutlak, 95)), 6),
        "train_mae":     round(float(np.mean(np.abs(train_hata))), 6),
        "en_iyi_epoch":  int(np.argmin(val_loss)) + 1,
        "epochs_run":    len(val_loss),
        "sure_sn":       round(sure),
        "zaman":         datetime.now().isoformat(timespec="seconds"),
    }

    # Öğrenme eğrisi: Keras'ın MAE'si ölçeklenmiş birimde → orijinale çevir
    # (MinMaxScaler doğrusal: orijinal = ölçekli / scale_)
    olcek = float(sy.scale_[0])
    egri = [{**ayar, "seed": seed, "epoch": e + 1,
             "train_loss": round(gecmis["loss"][e], 8),
             "val_loss":   round(gecmis["val_loss"][e], 8),
             "train_mae":  round(gecmis["mae"][e] / olcek, 6),
             "val_mae":    round(gecmis["val_mae"][e] / olcek, 6)}
            for e in range(len(val_loss))]
    return sonuc, egri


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
    if args.limit is not None:
        kalan = kalan[:args.limit]

    mod = f"aşama 2 — en iyi {args.top}" if args.top else "aşama 1 — tüm grid"
    print(f"\n  Mod        : {mod}")
    print(f"  Ayar       : {len(ayarlar)}   Seed: {args.seeds}   Parça: {args.parca}")
    print(f"  İş         : {len(isler)} (bu parça)  →  bitmiş {len(isler) - len(kalan)}, "
          f"çalışacak {len(kalan)}")
    print(f"  Max epoch  : {args.epochs} (EarlyStopping patience {PATIENCE})")
    print(f"  CSV        : {csv_yolu}")
    if args.top:
        print("\n  Seçilen ayarlar:")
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

    # Her satıra yazılacak ortam bilgisi (tekrarlanabilirlik için)
    ortam = {"git_commit": git_surumu(), "veri_satir": veri["veri_satir"],
             "tf_surumu": tf.__version__}
    egri_yolu = csv_yolu.with_name(csv_yolu.stem + "_egriler.csv")
    print(f"  Ortam      : {ortam}")
    print(f"  Eğriler    : {egri_yolu}")

    # 6) Eğitimler
    print(f"\n  Deney başlıyor — {len(kalan)} eğitim\n")
    baslangic = time.time()
    for n, (ayar, seed) in enumerate(kalan, 1):
        etiket = (f"{ayar['optimizer']:<7} lr={ayar['lr']:<7g} "
                  f"clip={str(ayar['clipnorm']):<4} batch={ayar['batch']:<4} seed={seed}")
        print(f"  [{n:>3}/{len(kalan)}] {etiket} ...", end="", flush=True)
        try:
            satir, egri = bir_egitim(ayar, seed, veri, args.epochs)
        except Exception as e:                 # bir ayar hata verirse deney sürsün
            print(f"  HATA: {e}")
            continue
        csv_ekle(csv_yolu, [{**satir, **ortam}], SUTUNLAR)
        csv_ekle(egri_yolu, egri, EGRI_SUTUNLARI)

        gecen = time.time() - baslangic
        kalan_sn = gecen / n * (len(kalan) - n)
        print(f"  val_mae={satir['val_mae']:.4f}  epoch={satir['epochs_run']:>2}  "
              f"{satir['sure_sn'] / 60:4.1f} dk  (kalan ~{kalan_sn / 3600:.1f} sa)")

    print(f"\n  Bitti — toplam {(time.time() - baslangic) / 3600:.2f} saat")
    ozet_yazdir(csv_yolu)


if __name__ == "__main__":
    main()
