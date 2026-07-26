"""
main.py
-------
UGV/USV Sensör Füzyonu ve Genişletilmiş Kalman Filtresi (EKF) Ana Çalıştırıcı Scripti.

Bu script; simülasyonu başlatır, veri kaynağını (Sanal Üreteç, Pixhawk CSV veya KITTI OXTS)
seçer, EKF döngüsünü (Predict & Update) koşturur, hata istatistiklerini hesaplar ve
profesyonel grafikler üreterek 'results/' klasörüne kaydeder.

Yazar: Otonom Sistemler Mühendisliği & Robotik Algoritma Ekibi
Standartlar: Endüstriyel Otonom Navigasyon Boru Hattı (Pipeline)
"""

import os
import argparse
import numpy as np
from typing import Dict, Any

from ekf import ExtendedKalmanFilter
from data_loader import SyntheticDataGenerator, DataLoader
from visualization import EKFVisualizer


def run_ekf_pipeline(data: Dict[str, np.ndarray], 
                     Q: np.ndarray, 
                     R: np.ndarray, 
                     P0: np.ndarray,
                     mode_name: str = "Synthetic") -> Dict[str, Any]:
    """
    Belirtilen veri seti üzerinde Genişletilmiş Kalman Filtresi (EKF) döngüsünü çalıştırır.

    Parametreler:
        data (Dict[str, np.ndarray]): Zaman, kontrol, GPS ve Ground Truth dizilerini içeren sözlük
        Q  (np.ndarray): Süreç gürültü kovaryans matrisi (4x4)
        R  (np.ndarray): Ölçüm gürültü kovaryans matrisi (2x2)
        P0 (np.ndarray): Başlangıç kovaryans matrisi (4x4)
        mode_name (str): Çalıştırma modu adı (raporlama için)

    Döndürür:
        Dict[str, Any]: Kestirilen durumlar, kovaryans geçmişi ve RMSE sonuçları
    """
    time_steps = data["time"]
    noisy_gps = data["noisy_gps"]
    noisy_controls = data["noisy_controls"]
    true_states = data.get("true_states", None)

    num_steps = len(time_steps)

    # 1. Başlangıç Durum Vektörünün Ayarlanması (x0)
    # İlk GPS ölçümünü X ve Y olarak al, yönelim ve hızı sıfır veya ilk adımlardan tahmin et
    x0 = np.zeros((4, 1))
    x0[0, 0] = noisy_gps[0, 0]
    x0[1, 0] = noisy_gps[0, 1]
    if true_states is not None:
        x0[2, 0] = true_states[0, 2]
        x0[3, 0] = true_states[0, 3]
    else:
        x0[2, 0] = 0.0
        x0[3, 0] = noisy_controls[0, 0]

    # EKF Nesnesini Başlat
    ekf = ExtendedKalmanFilter(x0=x0, P0=P0, Q=Q, R=R)

    # Geçmişi saklamak için listeler
    estimated_states = np.zeros((num_steps, 4))
    covariances = []

    # İlk adımı kaydet
    estimated_states[0, :] = ekf.get_state().flatten()
    covariances.append(ekf.get_covariance())

    print(f"\n======================================================================")
    print(f" [EKF BAŞLATILDI] Çalışma Modu: {mode_name}")
    print(f" Toplam Adım Sayısı: {num_steps} | Ortalama Frekans: ~{1.0/(time_steps[1]-time_steps[0]):.1f} Hz")
    print(f"======================================================================")

    # 2. Ana Navigasyon Döngüsü (Predict -> Update)
    for k in range(1, num_steps):
        # Zaman adım büyüklüğü (dt)
        dt = max(time_steps[k] - time_steps[k-1], 1e-4)

        # Kontrol Girdisi: u_k = [v_meas, omega]
        u_k = noisy_controls[k, :]

        # GPS Ölçümü: z_k = [px_meas, py_meas]
        z_k = noisy_gps[k, :]

        # -- EKF TAHMİN (PREDICT) ADIMI --
        ekf.predict(u=u_k, dt=dt)

        # -- EKF GÜNCELLEME (UPDATE) ADIMI --
        ekf.update(z=z_k)

        # Durumu ve Kovaryansı Kaydet
        estimated_states[k, :] = ekf.get_state().flatten()
        covariances.append(ekf.get_covariance())

    print(" [EKF DÖNGÜSÜ TAMAMLANDI] Sensör füzyonu başarıyla hesaplandı.\n")

    # 3. Görselleştirme ve Analiz Raporlaması
    visualizer = EKFVisualizer(save_dir="results")
    
    # Rota ve Elipsler Grafiği
    visualizer.plot_trajectory_with_ellipses(
        true_states=true_states if true_states is not None else estimated_states,
        noisy_gps=noisy_gps,
        estimated_states=estimated_states,
        covariances=covariances,
        step=max(1, num_steps // 35),  # Haritada yaklaşık 35 adet elips göster
        title=f"UGV/USV Sensör Füzyonu - EKF Rota Takibi ({mode_name})",
        filename=f"ekf_trajectory_{mode_name.lower()}.png"
    )

    # Durum Evrimi Grafiği
    if true_states is not None:
        visualizer.plot_state_evolution(
            time_steps=time_steps,
            true_states=true_states,
            estimated_states=estimated_states,
            filename=f"ekf_state_evolution_{mode_name.lower()}.png"
        )

        # RMSE Analiz Grafiği ve İstatistikleri
        rmse_x, rmse_y, rmse_theta, rmse_v = visualizer.plot_rmse_analysis(
            time_steps=time_steps,
            true_states=true_states,
            estimated_states=estimated_states,
            noisy_gps=noisy_gps,
            filename=f"ekf_rmse_{mode_name.lower()}.png"
        )

        # Terminal Çıktısı (Performans Özet Tablosu)
        print(f"+--------------------------------------------------------------------+")
        print(f"|            EKF NAVİGASYON PERFORMANS VE HATA ANALİZİ               |")
        print(f"+--------------------------------------------------------------------+")
        print(f"|  Parametre                  |  Ortalama RMSE Hatası              |")
        print(f"+--------------------------------------------------------------------+")
        print(f"|  X Konum Hatası (Doğu)      |  {rmse_x:8.4f} metre                 |")
        print(f"|  Y Konum Hatası (Kuzey)     |  {rmse_y:8.4f} metre                 |")
        print(f"|  Top. Konum (Öklid) Hatası  |  {np.sqrt(rmse_x**2 + rmse_y**2):8.4f} metre                 |")
        print(f"|  Yönelim (Heading/Yaw)      |  {rmse_theta:8.4f} derece                |")
        print(f"|  Çizgisel Hız               |  {rmse_v:8.4f} m/s                   |")
        print(f"+--------------------------------------------------------------------+")
        print(f" [*] Tüm grafikler 'results/' klasörüne yüksek çözünürlükle kaydedildi.\n")
    else:
        print(" [BİLGİ] Ground Truth verisi olmadığından RMSE analizi atlandı.")

    return {
        "estimated_states": estimated_states,
        "covariances": covariances
    }


def parse_arguments():
    parser = argparse.ArgumentParser(description="UGV/USV EKF Sensör Füzyonu Simülasyonu")
    parser.add_argument("--mode", type=str, default="synthetic", choices=["synthetic", "csv", "kitti"],
                        help="Veri kaynağı modu: 'synthetic' (8 çizen rota), 'csv' (Pixhawk/ArduPilot), 'kitti' (KITTI OXTS)")
    parser.add_argument("--filepath", type=str, default=None,
                        help="CSV dosyası veya KITTI klasörü yolu (belirtilmezse sample log otomatik üretilir)")
    return parser.parse_args()


def main():
    args = parse_arguments()

    # -------------------------------------------------------------------------
    # EKF Gürültü Kovaryans Matrislerinin Tanımlanması (Tuning Parameters)
    # -------------------------------------------------------------------------
    # Q: Süreç Gürültü Kovaryans Matrisi (Kinematik modele ne kadar güveniyoruz?)
    # [p_x, p_y, theta, v] için gürültü varyansları
    Q = np.diag([0.05, 0.05, np.radians(1.0), 0.1]) ** 2

    # R: Ölçüm Gürültü Kovaryans Matrisi (GPS sensörüne ne kadar güveniyoruz?)
    # GPS yatay konum hassasiyeti standart sapması (örneğin ~1.5 metre)
    R = np.diag([1.5, 1.5]) ** 2

    # P0: Başlangıç Hata Kovaryans Matrisi
    P0 = np.eye(4) * 1.0

    # -------------------------------------------------------------------------
    # Veri Kaynağı Seçimi ve Yükleme
    # -------------------------------------------------------------------------
    if args.mode == "synthetic":
        print("[VERİ YÜKLEME] Sanal Veri Üreteci ile 8-Çizen UGV Yörüngesi Oluşturuluyor...")
        generator = SyntheticDataGenerator(dt=0.1, total_time=60.0)
        data = generator.generate_figure_eight(radius=50.0, speed=5.0, gps_noise_std=1.5, speed_noise_std=0.2)
        run_ekf_pipeline(data, Q, R, P0, mode_name="Synthetic_Figure8")

    elif args.mode == "csv":
        filepath = args.filepath
        if not filepath or not os.path.exists(filepath):
            print("[VERİ YÜKLEME] Belirtilen CSV bulunamadı veya girilmedi. Sample ArduPilot logu üretiliyor...")
            filepath = DataLoader.generate_sample_pixhawk_csv("sample_pixhawk_log.csv")
        print(f"[VERİ YÜKLEME] ArduPilot/Pixhawk CSV log dosyası okunuor: {filepath}")
        data = DataLoader.load_pixhawk_csv(filepath)
        run_ekf_pipeline(data, Q, R, P0, mode_name="ArduPilot_CSV")

    elif args.mode == "kitti":
        filepath = args.filepath
        if not filepath or not os.path.exists(filepath):
            print("[HATA] KITTI verisi için geçerli bir oxts klasör veya dosya yolu (--filepath) belirtilmelidir!")
            return
        print(f"[VERİ YÜKLEME] KITTI OXTS verisi okunuor: {filepath}")
        data = DataLoader.load_kitti_oxts(filepath)
        run_ekf_pipeline(data, Q, R, P0, mode_name="KITTI_Dataset")


if __name__ == "__main__":
    main()
