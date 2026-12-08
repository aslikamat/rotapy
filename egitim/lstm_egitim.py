"""
LSTM Model Eğitimi — Beşiktaş Trafik Yoğunluğu Tahmini
=========================================================
DB şemasıyla uyumlu versiyon:
  Hedef   : congestion_ratio (LSTM_DESTEKLİ_İBB_BEŞİKTAŞ_VERİSİ tablosu)
  Gruplama: geohash (lokasyon bazlı sequence)
  Feature : birlestirme.py LSTM_COLS ile örtüşür

Kurulum:
    pip install pandas pyarrow numpy scikit-learn tensorflow matplotlib

Kullanım:
    python lstm_egitim.py                              # varsayılan
    python lstm_egitim.py --data lstm_egitim_verisi.parquet
    python lstm_egitim.py --epochs 20 --batch 64
    python lstm_egitim.py --test                       # 3 epoch hızlı test
    python lstm_egitim.py --seed 7                     # farklı seed ile tekrar
    python lstm_egitim.py --optimizer rmsprop --lr 3e-4 --clipnorm 1.0 --batch 64

Çıktı:
    besiktas_lstm_model/besiktas_lstm.keras  → eğitilmiş model
    besiktas_lstm_model/scaler_X.pkl         → feature scaler (inference için)
    besiktas_lstm_model/scaler_y.pkl         → hedef scaler (inference için)
    besiktas_lstm_model/egitim_grafigi.png   → loss + tahmin grafiği
    besiktas_lstm_model/model_sonuclari.json → MAE, RMSE, etkinlik / kötü hava
                                               MAE'si, naif karşılaştırma
"""

import pandas as pd
import numpy as np
import argparse
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

# =============================================================================
# AYARLAR — birlestirme.py LSTM_COLS ile uyumlu
# =============================================================================

# LSTM_DESTEKLİ_İBB_BEŞİKTAŞ_VERİSİ + HavaDurumuVerisi sütunları
FEATURE_COLS = [
    # Döngüsel zaman
    "hour_sin", "hour_cos", "day_sin", "day_cos", "is_weekend",
    # Trafik geçmişi — DB şeması sütun isimleri
    "lag_1h", "lag_24h", "lag_7d", "ma_3h",
    "current_speed",           # DB: current_speed (eski: speed)
    # Etkinlik — DB şeması sütun isimleri
    "is_event_time",           # DB: is_event_time boolean (eski: is_event)
    "event_attendance",
    "event_radius_km",         # yeni eklendi
    "hours_to_event",
    # Hava — HavaDurumuVerisi sütunları
    "temperature_c",
    "precipitation_mm",
    "wind_speed_kmh",
    "is_rainy",
    "is_snowy",
    "is_foggy",                # sis — nem/rüzgârdan türetilir (gecmis_hava_durumu.sis_tespit)
    "is_bad_weather",
]

# Hedef değişken — DB şeması: congestion_ratio (eski: density)
TARGET_COL = "congestion_ratio"

# Senaryo MAE'leri — proje önerisi: hata "kriz senaryolarında dahi" %20 altı.
# Hedef saatte bu bayrak True olan örneklerde MAE ayrıca hesaplanır.
SENARYO_COLS = {"etkinlik": "is_event_time", "kotu_hava": "is_bad_weather"}

# Naif karşılaştırma — model yerine hedef saatin lag değeri tahmin olarak
# kullanılır (lag_1h: 1 saat önce, lag_24h: dün aynı saat, lag_7d: geçen hafta
# aynı gün ve saat). LSTM bu basit kurallardan iyi olmalı.
NAIF_COLS = ["lag_1h", "lag_24h", "lag_7d"]

# Gruplama anahtarı — DB şeması: geohash (eski: location)
GROUP_COL = "geohash"

# Kaç önceki saate bakarak tahmin yapılsın
# 6 saat: rota önerisi için yeterli, 24 gereksiz uzun
SEQUENCE_LEN = 6

# Train / Validation / Test — HEDEF SAATİN TARİHİNE GÖRE (rastgele değil)
# Her kümede tüm hücreler bulunur; test gerçekten "gelecek" olur.
# 2023-07-01 aynı zamanda trafik verisinde serbest akış hızının hesaplandığı
# referans döneminin sonu (trafik_kalite.json → freeflow_referans_sonu), yani
# hedef değişkenin tanımı da val/test dönemini görmemiş olur.
TRAIN_END = "2023-07-01"   # t <  TRAIN_END            → train  (~%70)
VAL_END   = "2024-04-01"   # TRAIN_END <= t < VAL_END  → val    (~%14)
                           # VAL_END <= t              → test   (~%16)

# Rastgelelik — başlangıç ağırlıkları, Dropout maskeleri ve batch karıştırma
# bu seed'e bağlanır; aynı seed + aynı veri → aynı model (--seed ile değişir)
SEED = 42


# =============================================================================
# 1. VERİ YÜKLE ve HAZIRLA
# =============================================================================

def load_and_prepare(path: str) -> pd.DataFrame:
    print(f"\n[1/5] Veri yükleniyor: {path}")
    df = pd.read_parquet(path)
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.sort_values(
        ["datetime", GROUP_COL] if GROUP_COL in df.columns else "datetime"
    ).reset_index(drop=True)
    print(f"  {len(df):,} satır, {len(df.columns)} sütun")

    # Boolean sütunları float'a çevir (LSTM sayısal girdi ister)
    bool_cols = ["is_event_time", "is_weekend", "road_closure",
                 "is_rainy", "is_snowy", "is_stormy", "is_foggy", "is_bad_weather"]
    for col in bool_cols:
        if col in df.columns:
            df[col] = df[col].astype(float)

    # Eksik feature sütunları varsa 0 ile doldur
    missing = [c for c in FEATURE_COLS if c not in df.columns]
    for col in missing:
        print(f"  [UYARI] '{col}' sütunu yok → 0 ile dolduruldu")
        df[col] = 0.0

    # Hedef sütun kontrolü
    if TARGET_COL not in df.columns:
        # Fallback: density'den congestion_ratio türet
        if "density" in df.columns:
            print(f"  [BİLGİ] '{TARGET_COL}' yok, 'density'den türetiliyor...")
            max_d = df["density"].quantile(0.95)
            df[TARGET_COL] = (df["density"] / max_d).clip(0, 1).round(4)
        else:
            raise ValueError(
                f"Hedef sütun '{TARGET_COL}' bulunamadı!\n"
                f"birlestirme.py'yi yeni DB şemasıyla çalıştırın."
            )

    print(f"  Hedef   : {TARGET_COL} — "
          f"ort: {df[TARGET_COL].mean():.3f}, "
          f"max: {df[TARGET_COL].max():.3f}")
    if GROUP_COL in df.columns:
        print(f"  Geohash : {df[GROUP_COL].nunique()} benzersiz lokasyon")

    return df


# =============================================================================
# 2. SEQUENCE OLUŞTUR
# =============================================================================

def create_sequences(df: pd.DataFrame, ek_cols: list[str] = ()) -> tuple:
    """
    LSTM için (X, y, t) üçlüleri oluşturur. Ölçekleme YAPMAZ — ölçekleyiciler
    bölmeden sonra sadece train kümesine uydurulur (scale_sets).

    Gruplama: geohash — farklı lokasyonların sequence'ları karışmaz.
    Her X : son SEQUENCE_LEN saatin feature'ları  (6 saat, 21 feature)
    Her y : bir sonraki saatin congestion_ratio    (0-1 arası)
    Her t : y'nin saati — train/val/test bölmesi bu tarihe göre yapılır

    Veride saat boşlukları var (eksik saatler/aylar). Pencere + hedef
    ARDIŞIK saatler değilse (hedef saat − ilk saat ≠ SEQUENCE_LEN saat)
    o örnek atlanır; böylece her pencere gerçekten kesintisiz 6 saattir.

    ek_cols verilirse (ör. SENARYO_COLS) 4. değer olarak bu sütunların
    HEDEF SAATTEKİ değerleri de döner (DataFrame, y ile aynı sırada).
    Etkinlik / kötü hava saatlerindeki MAE bunlarla hesaplanır.
    """
    print(f"\n[2/5] Sequence oluşturuluyor (pencere: {SEQUENCE_LEN} saat)...")

    X_all, y_all, t_all = [], [], []
    ek_all = {c: [] for c in ek_cols}
    atlanan = 0
    beklenen = np.timedelta64(SEQUENCE_LEN, "h")

    groups = df[GROUP_COL].unique() if GROUP_COL in df.columns else ["_all"]
# Group column = geohash olacak bu durumda
    for grp in groups:
        loc_df = df[df[GROUP_COL] == grp].copy() if GROUP_COL in df.columns else df.copy()

        if len(loc_df) < SEQUENCE_LEN + 1:
            continue

        loc_df   = loc_df.sort_values("datetime")
        features = loc_df[FEATURE_COLS].values.astype(np.float32)
        targets  = loc_df[TARGET_COL].values.astype(np.float32)
        times    = loc_df["datetime"].values
        ekler    = {c: loc_df[c].values for c in ek_cols}

        for i in range(SEQUENCE_LEN, len(loc_df)):
            # Saatler hücre içinde benzersiz ve sıralı → aralık tam 6 saatse
            # aradaki tüm saatler de ardışıktır
            if times[i] - times[i - SEQUENCE_LEN] != beklenen:
                atlanan += 1
                continue
            X_all.append(features[i - SEQUENCE_LEN:i])
            y_all.append(targets[i])
            t_all.append(times[i])
            for c in ek_cols:
                ek_all[c].append(ekler[c][i])

    if not X_all:
        raise ValueError(
            "Hiç sequence oluşturulamadı!\n"
            f"Veri çok az veya GROUP_COL='{GROUP_COL}' sütunu eksik olabilir."
        )

    X = np.array(X_all, dtype=np.float32)
    y = np.array(y_all, dtype=np.float32).reshape(-1, 1)
    t = np.array(t_all, dtype="datetime64[ns]")

    toplam = len(X) + atlanan
    print(f"  X shape : {X.shape}  (örnekler, zaman_adımı, feature)")
    print(f"  y shape : {y.shape}")
    print(f"  y aralık: {y.min():.3f} — {y.max():.3f}  (congestion_ratio)")
    print(f"  Boşluklu pencere atlandı: {atlanan:,} / {toplam:,} "
          f"(%{atlanan / max(toplam, 1) * 100:.1f})")

    if ek_cols:
        return X, y, t, pd.DataFrame(ek_all)
    return X, y, t


# =============================================================================
# 3. TRAIN / VAL / TEST AYIR — ZAMANA GÖRE SIRALI
# =============================================================================

def kume_maskeleri(t: np.ndarray) -> tuple:
    """Hedef saate göre train / val / test maskeleri (True/False dizileri)."""
    tr = t <  np.datetime64(TRAIN_END)
    va = (t >= np.datetime64(TRAIN_END)) & (t < np.datetime64(VAL_END))
    te = t >= np.datetime64(VAL_END)
    return tr, va, te


def split_data(X: np.ndarray, y: np.ndarray, t: np.ndarray) -> tuple:
    """
    Veriyi HEDEF SAATİN TARİHİNE göre üçe böler — rastgele DEĞİL.

    Neden tarihe göre?
      Model geçmişten geleceği tahmin ediyor. Örnekler hücre hücre dizildiği
      için liste sırasıyla kesmek hücreleri bölerdi (test = son hücreler);
      tarih sınırıyla kesince her kümede tüm hücreler, test'te sadece gelecek olur.

    Train  t <  TRAIN_END            → model bunlardan öğrenir
    Val    TRAIN_END <= t < VAL_END  → her epoch sonunda kontrol, EarlyStopping
    Test   VAL_END <= t              → model hiç görmedi, gerçek MAE buradan
    """
    tr, va, te = kume_maskeleri(t)

    X_train, y_train = X[tr], y[tr]
    X_val,   y_val   = X[va], y[va]
    X_test,  y_test  = X[te], y[te]

    n = len(X)
    print(f"\n[3/5] Veri bölündü (hedef saatin tarihine göre):")
    for ad, m in [("Train", tr), ("Val", va), ("Test", te)]:
        if m.any():
            aralik = f"{str(t[m].min())[:10]} → {str(t[m].max())[:10]}"
        else:
            aralik = "BOŞ"
        print(f"  {ad:<5} : {int(m.sum()):>9,} örnek  (%{m.mean()*100:4.1f})  {aralik}")
    if not (tr.any() and va.any() and te.any()):
        raise ValueError(f"Boş küme var — TRAIN_END={TRAIN_END}, VAL_END={VAL_END} "
                         f"veri aralığına uymuyor.")

    return X_train, y_train, X_val, y_val, X_test, y_test


def scale_sets(X_train, y_train, X_val, y_val, X_test, y_test,
               scaler_X: MinMaxScaler, scaler_y: MinMaxScaler) -> tuple:
    """
    Ölçekleyicileri SADECE train kümesine uydurur, üç kümeyi de dönüştürür.
    Val/test'te train aralığı dışındaki değerler 0'ın altına / 1'in üstüne
    düşebilir — canlı sistemde de böyle olacağı için doğru davranış budur.
    """
    n_f = X_train.shape[-1]
    scaler_X.fit(X_train.reshape(-1, n_f))
    scaler_y.fit(y_train)

    def sx(X):
        return scaler_X.transform(X.reshape(-1, n_f)).reshape(X.shape).astype(np.float32)

    def sy(y):
        return scaler_y.transform(y).astype(np.float32)

    print(f"  Ölçekleyiciler sadece train kümesine uyduruldu")
    return sx(X_train), sy(y_train), sx(X_val), sy(y_val), sx(X_test), sy(y_test)


# =============================================================================
# 4. MODEL OLUŞTUR
# =============================================================================

OPTIMIZERS = ("adam", "adamw", "rmsprop")


def build_model(input_shape: tuple, optimizer: str = "adam",
                lr: float = 0.001, clipnorm: float | None = None):
    """
    İki katmanlı LSTM + Dropout + Dense çıkış.
    input_shape = (SEQUENCE_LEN, n_features) = (6, 21)

    Projenizin yöntem bölümüyle birebir:
      - LSTM katman 1: 64 nöron (genel örüntüler)
      - LSTM katman 2: 32 nöron (ince örüntüler)
      - Dropout %20: ezber önler
      - BatchNormalization: eğitimi stabilize eder
      - Dense çıkış: tek sayı (congestion_ratio tahmini)

    Optimizer ayarları (hiperparametre deneyi için; varsayılanlar = eski sabit
    Adam(learning_rate=0.001), yani parametresiz çağrı davranışı değiştirmez):
      optimizer : "adam" | "adamw" | "rmsprop"
      lr        : başlangıç learning rate'i (ReduceLROnPlateau sonra düşürebilir)
      clipnorm  : gradyan normu bu değeri aşarsa kırpılır; None → kırpma yok
    """
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
    from tensorflow.keras.optimizers import Adam, AdamW, RMSprop

    opt_siniflari = {"adam": Adam, "adamw": AdamW, "rmsprop": RMSprop}
    if optimizer not in opt_siniflari:
        raise ValueError(f"Bilinmeyen optimizer: '{optimizer}' "
                         f"(seçenekler: {', '.join(OPTIMIZERS)})")

    model = Sequential([
        LSTM(units=64, return_sequences=True, input_shape=input_shape),
        Dropout(0.2),
        LSTM(units=32, return_sequences=False),
        Dropout(0.2),
        BatchNormalization(),
        Dense(16, activation="relu"),
        Dense(1),
    ])

    model.compile(
        optimizer=opt_siniflari[optimizer](learning_rate=lr, clipnorm=clipnorm),
        loss="mse",
        metrics=["mae"],
    )

    return model


# =============================================================================
# 5. EĞİT
# =============================================================================

def train(model, X_train, y_train, X_val, y_val,
          epochs: int = 30, batch_size: int = 32):
    from tensorflow.keras.callbacks import (
        EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
    )

    print(f"\n[4/5] Model eğitiliyor...")
    print(f"  Epochs    : {epochs}")
    print(f"  Batch     : {batch_size}")
    print(f"  Parametre : {model.count_params():,}")

    callbacks = [
        EarlyStopping(
            monitor="val_loss", patience=5,
            restore_best_weights=True, verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, verbose=1,
        ),
        ModelCheckpoint(
            "en_iyi_model.keras", monitor="val_loss",
            save_best_only=True, verbose=0,
        ),
    ]

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    return history


# =============================================================================
# 6. DEĞERLENDİR
# =============================================================================

def senaryo_mae(mutlak_hata: np.ndarray, senaryo: pd.DataFrame) -> dict:
    """Etkinlik / kötü hava saatlerindeki MAE ve örnek sayısı.
    mutlak_hata ve senaryo aynı örnekler, aynı sırada olmalı."""
    mutlak_hata = np.asarray(mutlak_hata).ravel()
    sonuc = {}
    for ad, sutun in SENARYO_COLS.items():
        maske = senaryo[sutun].to_numpy(dtype=bool)
        sonuc[f"mae_{ad}"] = (round(float(mutlak_hata[maske].mean()), 4)
                              if maske.any() else None)
        sonuc[f"n_{ad}"] = int(maske.sum())
    return sonuc


def evaluate(model, X_test, y_test, scaler_y, ek: pd.DataFrame):
    """ek: test örneklerinin hedef saatteki SENARYO_COLS ve NAIF_COLS değerleri
    (X_test ile aynı sırada)."""
    print(f"\n[5/5] Model değerlendiriliyor (test seti)...")

    y_pred_scaled = model.predict(X_test, verbose=0)
    y_pred = scaler_y.inverse_transform(y_pred_scaled)
    y_true = scaler_y.inverse_transform(y_test)

    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    senaryolar = senaryo_mae(np.abs(y_pred - y_true), ek)

    # Naif tahminler: aynı test örneklerinde, aynı üç MAE
    naif = {}
    for sutun in NAIF_COLS:
        tahmin = ek[sutun].to_numpy(dtype=float)
        if np.isnan(tahmin).any():
            raise ValueError(f"Naif karşılaştırma: test örneklerinde boş {sutun} var")
        mutlak = np.abs(tahmin - y_true.ravel())
        s = senaryo_mae(mutlak, ek)
        naif[sutun] = {"mae": round(float(mutlak.mean()), 4),
                       "mae_etkinlik": s["mae_etkinlik"],
                       "mae_kotu_hava": s["mae_kotu_hava"]}

    # congestion_ratio 0-1 arası → MAE doğrudan yüzde olarak yorumlanır
    # (0.05 MAE → %5 hata). Hedef: genel, etkinlik ve kötü hava MAE'lerinin
    # hepsi %20'nin altında.
    hata_orani   = mae * 100
    kontrol      = [mae] + [senaryolar[f"mae_{ad}"] for ad in SENARYO_COLS]
    hedefe_ulasi = all(m < 0.20 for m in kontrol if m is not None)

    results = {
        "mae":           round(float(mae), 4),
        "rmse":          round(float(rmse), 4),
        **senaryolar,
        "naif":          naif,
        "hata_orani_pct": round(float(hata_orani), 2),
        "hedef_mae20":   hedefe_ulasi,
        "test_ornekler": int(len(y_test)),
        "target_col":    TARGET_COL,
        "group_col":     GROUP_COL,
        "sequence_len":  SEQUENCE_LEN,
        "feature_cols":  FEATURE_COLS,
    }

    print(f"\n  {'='*50}")
    print(f"  SONUÇLAR (hedef: {TARGET_COL})")
    print(f"  {'='*50}")
    print(f"  MAE              : {mae:.4f}  (congestion birim)")
    print(f"  RMSE             : {rmse:.4f}")
    for ad, etiket in [("etkinlik", "MAE (etkinlik)"), ("kotu_hava", "MAE (kötü hava)")]:
        m = senaryolar[f"mae_{ad}"]
        deger = f"{m:.4f}" if m is not None else "—"
        print(f"  {etiket:<17}: {deger}  ({senaryolar[f'n_{ad}']:,} örnek)")
    print(f"  Hata oranı       : %{hata_orani:.2f}")
    print(f"  Hedef (%20 altı) : {'✅ BAŞARILI' if hedefe_ulasi else '❌ Henüz değil'}"
          f"  (genel + etkinlik + kötü hava)")
    print(f"  {'='*50}")

    # Karşılaştırma tablosu (test MAE)
    def yaz(etiket, genel, etkinlik, kotu_hava):
        hucre = lambda m: f"{m:>10.4f}" if m is not None else f"{'—':>10}"
        print(f"  {etiket:<14}{hucre(genel)}{hucre(etkinlik)}{hucre(kotu_hava)}")

    print(f"\n  NAİF KARŞILAŞTIRMA (test MAE — düşük daha iyi)")
    print(f"  {'':<14}{'Genel':>10}{'Etkinlik':>10}{'Kötü hava':>10}")
    for sutun in reversed(NAIF_COLS):
        n = naif[sutun]
        yaz(f"Naif {sutun}", n["mae"], n["mae_etkinlik"], n["mae_kotu_hava"])
    yaz("LSTM", results["mae"], senaryolar["mae_etkinlik"], senaryolar["mae_kotu_hava"])

    en_iyi = min(NAIF_COLS, key=lambda c: naif[c]["mae"])
    iyilesme = (1 - results["mae"] / naif[en_iyi]["mae"]) * 100
    print(f"\n  En iyi naif tahmin: {en_iyi} — LSTM genel MAE'yi %{iyilesme:.1f} "
          f"{'azaltıyor' if iyilesme >= 0 else 'ARTIRIYOR (naiften kötü)'}")
    print(f"  {'='*50}")

    return results, y_pred, y_true


# =============================================================================
# KAYDET
# =============================================================================

def save_results(model, scaler_X, scaler_y, results,
                 history, y_pred, y_true, output_dir: str):
    import pickle
    import json

    Path(output_dir).mkdir(exist_ok=True)

    # Model
    model_path = f"{output_dir}/besiktas_lstm.keras"
    model.save(model_path)
    print(f"\n  Model         : {model_path}")

    # Scaler'lar — inference sırasında AYNI ölçeklendirme gerekli
    with open(f"{output_dir}/scaler_X.pkl", "wb") as f:
        pickle.dump(scaler_X, f)
    with open(f"{output_dir}/scaler_y.pkl", "wb") as f:
        pickle.dump(scaler_y, f)
    print(f"  Scaler'lar    : {output_dir}/scaler_X.pkl, scaler_y.pkl")

    # Sonuç raporu
    def to_json(obj):
        if isinstance(obj, (np.bool_, bool)):  return bool(obj)
        if isinstance(obj, np.integer):         return int(obj)
        if isinstance(obj, np.floating):        return float(obj)
        return obj

    results_clean = {k: to_json(v) for k, v in results.items()}
    with open(f"{output_dir}/model_sonuclari.json", "w", encoding="utf-8") as f:
        json.dump(results_clean, f, ensure_ascii=False, indent=2)
    print(f"  Rapor         : {output_dir}/model_sonuclari.json")

    # Eğitim grafiği
    try:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        axes[0].plot(history.history["loss"],     label="Train Loss")
        axes[0].plot(history.history["val_loss"], label="Val Loss")
        axes[0].set_title("Eğitim Loss (MSE)")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("MSE")
        axes[0].legend(); axes[0].grid(True)

        n_show = min(500, len(y_true))
        axes[1].plot(y_true[:n_show], label="Gerçek",  alpha=0.7)
        axes[1].plot(y_pred[:n_show], label="Tahmin",  alpha=0.7)
        axes[1].set_title(f"Tahmin vs Gerçek — congestion_ratio (ilk {n_show} örnek)")
        axes[1].set_xlabel("Zaman adımı")
        axes[1].set_ylabel("congestion_ratio (0-1)")
        axes[1].legend(); axes[1].grid(True)

        plt.tight_layout()
        plt.savefig(f"{output_dir}/egitim_grafigi.png", dpi=150)
        plt.close()
        print(f"  Grafik        : {output_dir}/egitim_grafigi.png")
    except Exception as e:
        print(f"  [UYARI] Grafik oluşturulamadı: {e}")

    print(f"\n  Tüm çıktılar  : {output_dir}/")


# =============================================================================
# ANA FONKSİYON
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Beşiktaş LSTM — congestion_ratio tahmini (DB şeması uyumlu)"
    )
    parser.add_argument("--data",   default="lstm_egitim_verisi.parquet")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch",  type=int, default=32)
    parser.add_argument("--out",    default="besiktas_lstm_model")
    parser.add_argument("--test",   action="store_true",help="3 epoch ile hızlı test")
    parser.add_argument("--seed",   type=int, default=SEED,
                        help=f"rastgelelik seed'i (varsayılan: {SEED})")
    parser.add_argument("--optimizer", choices=OPTIMIZERS, default="adam",
                        help="optimizer (varsayılan: adam)")
    parser.add_argument("--lr",     type=float, default=0.001,
                        help="başlangıç learning rate'i (varsayılan: 0.001)")
    parser.add_argument("--clipnorm", type=float, default=None,
                        help="gradyan kırpma normu (varsayılan: yok)")
    args = parser.parse_args()

    if args.test:
        args.epochs = 3
        print("[TEST MODU] 3 epoch — hızlı kontrol")

    try:
        import tensorflow as tf
        # GPU kapalı — Apple M2'de tensorflow-metal ile LSTM eğitimi bozuluyor
        # (loss ~3.5 ve artıyor, test MAE 0.33) ve CPU'dan ~7.5x yavaş;
        # CPU'da aynı eğitim doğru sonuç veriyor (ölçüm: 2026-12-06).
        # TF cihazları başlatmadan ÖNCE çağrılmalı.
        tf.config.set_visible_devices([], "GPU")
        # Python random + NumPy + TensorFlow seed'lerini birlikte sabitler:
        # başlangıç ağırlıkları, Dropout maskeleri, fit() içindeki karıştırma
        tf.keras.utils.set_random_seed(args.seed)
        # Aynı seed'de işlemlerin de birebir aynı sonucu vermesi için
        tf.config.experimental.enable_op_determinism()
        print(f"\n  TensorFlow : {tf.__version__}")
        print(f"  Seed       : {args.seed}")
        print(f"  Optimizer  : {args.optimizer} (lr={args.lr}, "
              f"clipnorm={args.clipnorm}, batch={args.batch})")
        print(f"  Cihaz      : {[d.device_type for d in tf.config.get_visible_devices()]}")
        print(f"  Hedef      : {TARGET_COL}")
        print(f"  Gruplama   : {GROUP_COL}")
        print(f"  Sequence   : {SEQUENCE_LEN} saat")
        print(f"  Feature    : {len(FEATURE_COLS)} sütun")
    except ImportError:
        print("\n[HATA] TensorFlow kurulu değil: pip install tensorflow")
        return

    # 1. Veri
    df = load_and_prepare(args.data)

    # 2. Scaler
    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()

    # 3. Sequence (ölçeklenmemiş) + her örneğin hedef saati
    #    + hedef saatteki etkinlik / kötü hava bayrakları ve lag değerleri
    #      (senaryo MAE'leri ve naif karşılaştırma için)
    X, y, t, ek = create_sequences(df, ek_cols=list(SENARYO_COLS.values()) + NAIF_COLS)

    # 4. Tarihe göre böl, SONRA ölçekle (ölçekleyiciler sadece train'i görür)
    X_train, y_train, X_val, y_val, X_test, y_test = split_data(X, y, t)
    _, _, test_maskesi = kume_maskeleri(t)
    ek_test = ek[test_maskesi].reset_index(drop=True)
    X_train, y_train, X_val, y_val, X_test, y_test = scale_sets(
        X_train, y_train, X_val, y_val, X_test, y_test, scaler_X, scaler_y)

    # 5. Model
    model = build_model(input_shape=(SEQUENCE_LEN, len(FEATURE_COLS)),
                        optimizer=args.optimizer, lr=args.lr,
                        clipnorm=args.clipnorm)
    print(f"\n  Model özeti:")
    model.summary()

    # 6. Eğit
    history = train(model, X_train, y_train, X_val, y_val,
                    epochs=args.epochs, batch_size=args.batch)

    # 7. Değerlendir
    results, y_pred, y_true = evaluate(model, X_test, y_test, scaler_y, ek_test)
    results["seed"] = args.seed
    results["optimizer"] = args.optimizer
    results["lr"] = args.lr
    results["clipnorm"] = args.clipnorm
    results["batch_size"] = args.batch
    results["epochs_run"] = len(history.history["loss"])

    # 8. Kaydet
    save_results(model, scaler_X, scaler_y,
                 results, history, y_pred, y_true, output_dir=args.out)

    print(f"\n[TAMAMLANDI]")
    print(f"  Sonraki adım: python ../sistem/tahmin.py --model {args.out}/besiktas_lstm.keras")


if __name__ == "__main__":
    main()
