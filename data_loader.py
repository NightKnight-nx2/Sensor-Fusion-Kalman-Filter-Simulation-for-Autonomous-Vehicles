"""
data_loader.py
--------------
Veri Besleme ve Test Gereksinimleri Modülü.

Bu modül iki temel bileşenden oluşur:
1. SyntheticDataGenerator: UGV/USV için sanal (örneğin 8 çizen veya S-rotası) kusursuz veriler
   üreten ve üzerine Gauss gürültüsü (Gaussian Noise) ekleyerek sahte sensör verileri oluşturan sınıf.
2. DataLoader: KITTI veri seti (oxts formatı) veya ArduPilot/Pixhawk CSV loglarını parse eden,
   enlem/boylam koordinatlarını yerel Kartezyen X-Y metre düzlemine çeviren endüstriyel veri okuyucu.

Yazar: Otonom Sistemler Mühendisliği & Robotik Algoritma Ekibi
Standartlar: OOP, KITTI & ArduPilot Log Uyumluluğu
"""

import os
import numpy as np
import pandas as pd
from typing import Dict, Tuple, List, Optional


class SyntheticDataGenerator:
    """
    Sanal Veri Üreticisi (Synthetic Data Generator) Sınıfı.
    
    UGV/USV navigasyon algoritmalarını doğrulamak için tasarlanmış,
    bilinen matematiksel rotalar (8-çizen, S-çizen vb.) üzerinde kusursuz
    (Ground Truth) kinematik veriler ile bu veriler üzerine Gauss gürültüsü
    eklenmiş gerçekçi sensör ölçümleri (Noisy GPS & IMU) üretir.
    """

    def __init__(self, dt: float = 0.1, total_time: float = 60.0):
        """
        Yapıcı Metod (Constructor).

        Parametreler:
            dt (float): Örnekleme zaman adımı (saniye). Örn: 0.1s -> 10 Hz
            total_time (float): Toplam simülasyon süresi (saniye)
        """
        self.dt = dt
        self.total_time = total_time
        self.num_steps = int(total_time / dt) + 1
        self.time_steps = np.linspace(0, total_time, self.num_steps)

    def generate_figure_eight(self, 
                              radius: float = 50.0, 
                              speed: float = 5.0, 
                              gps_noise_std: float = 2.0, 
                              speed_noise_std: float = 0.2, 
                              yaw_rate_noise_std: float = 0.05, 
                              seed: Optional[int] = 42) -> Dict[str, np.ndarray]:
        """
        Sekiz (8) çizen bir otonom araç yörüngesi üretir.
        Lemniscate (veya parametrik 8 rotası) kinematik denklemleri kullanılır.

        Parametreler:
            radius (float): Rota yarıçap ölçeği (metre)
            speed (float): Hedef ortalama hız (m/s)
            gps_noise_std (float): GPS X/Y pozisyon ölçüm gürültüsü standart sapması (metre)
            speed_noise_std (float): IMU/Odometri hız gürültüsü standart sapması (m/s)
            yaw_rate_noise_std (float): Jiroskop dönüş hızı gürültüsü standart sapması (rad/s)
            seed (Optional[int]): Rastgele sayı üreteci için tohum değeri (tekrarlanabilirlik için)

        Döndürür:
            Dict[str, np.ndarray]: İçeriğinde 'time', 'true_state', 'noisy_gps', 'noisy_control' 
                                   ve 'true_control' dizileri bulunan sözlük.
        """
        if seed is not None:
            np.random.seed(seed)

        # 1. Kusursuz Kinematik Rotanın (Ground Truth) Oluşturulması
        # Parametrik 8 çizen eğri: x(t) = R * sin(w*t), y(t) = R * sin(w*t) * cos(w*t)
        omega_circ = speed / radius  # Yörünge açısal frekansı
        t = self.time_steps

        # Konum türevlerinden gerçek yönelim ve hızların hesaplanması
        x_true = radius * np.sin(omega_circ * t)
        y_true = radius * np.sin(omega_circ * t) * np.cos(omega_circ * t)
        
        # Konumun zamana göre türevi (vx, vy)
        vx_true = radius * omega_circ * np.cos(omega_circ * t)
        vy_true = radius * omega_circ * (np.cos(omega_circ * t)**2 - np.sin(omega_circ * t)**2)
        
        # Çizgisel Hız: v = sqrt(vx^2 + vy^2)
        v_true = np.sqrt(vx_true**2 + vy_true**2)
        
        # Yönelim Açısı (Yaw): theta = arctan2(vy, vx)
        theta_true = np.arctan2(vy_true, vx_true)
        
        # Dönüş Hızı (Yaw Rate - omega): d(theta)/dt
        # Sayısal türev ile hesaplanır (merkezi farklar ya da basit türev)
        omega_true = np.zeros(self.num_steps)
        for i in range(self.num_steps - 1):
            diff = theta_true[i+1] - theta_true[i]
            # Açı sıçramalarını normalize et [-pi, pi]
            while diff > np.pi: diff -= 2 * np.pi
            while diff < -np.pi: diff += 2 * np.pi
            omega_true[i] = diff / self.dt
        omega_true[-1] = omega_true[-2]  # Son adımı eşitle

        # Ground Truth matrisi oluştur: [N, 4] -> her satır [px, py, theta, v]
        true_states = np.column_stack((x_true, y_true, theta_true, v_true))
        true_controls = np.column_stack((v_true, omega_true))

        # 2. Sensör Gürültüsü Ekleyerek Sahte Ölçümler (Noisy Measurements) Üretme
        # GPS gürültüsü (X ve Y için Gauss dağılımı N(0, sigma^2))
        gps_noise = np.random.normal(0.0, gps_noise_std, size=(self.num_steps, 2))
        noisy_gps = np.column_stack((x_true, y_true)) + gps_noise

        # IMU / Odometri kontrol girdisi gürültüsü
        speed_noise = np.random.normal(0.0, speed_noise_std, size=self.num_steps)
        yaw_rate_noise = np.random.normal(0.0, yaw_rate_noise_std, size=self.num_steps)
        noisy_controls = np.column_stack((v_true + speed_noise, omega_true + yaw_rate_noise))

        return {
            "time": self.time_steps,
            "true_states": true_states,
            "true_controls": true_controls,
            "noisy_gps": noisy_gps,
            "noisy_controls": noisy_controls
        }


class DataLoader:
    """
    Gerçek Sensör ve Log Verisi Okuyucu (Data Loader) Sınıfı.
    
    Açık kaynaklı KITTI veri seti (oxts formatı) veya ArduPilot/Pixhawk uçuş kontrolcü
    loglarından elde edilen CSV dosyalarını okuyarak EKF simülasyonuna uygun formata getirir.
    Enlem ve Boylam (Geodetic) koordinatlarını yerel Kartezyen (X-Y metre) düzlemine çevirir.
    """

    @staticmethod
    def latlon_to_xy(lat: np.ndarray, lon: np.ndarray, 
                     lat0: Optional[float] = None, 
                     lon0: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray, float, float]:
        """
        Enlem (Latitude) ve Boylam (Longitude) koordinatlarını yerel Kartezyen X-Y metre
        koordinatlarına dönüştürür (Equirectangular Projection / Düzlem Yaklaşımı).
        
        Parametreler:
            lat  (np.ndarray): Enlem değerleri dizisi (derece)
            lon  (np.ndarray): Boylam değerleri dizisi (derece)
            lat0 (Optional[float]): Referans başlangıç enlemi (None ise ilk veri alınır)
            lon0 (Optional[float]): Referans başlangıç boylamı (None ise ilk veri alınır)
            
        Döndürür:
            x (np.ndarray): Doğu yönündeki mesafe (metre)
            y (np.ndarray): Kuzey yönündeki mesafe (metre)
            lat0, lon0 : Kullanılan referans başlangıç noktası
        """
        if lat0 is None:
            lat0 = lat[0]
        if lon0 is None:
            lon0 = lon[0]

        # Dünya yarıçapı (WGS-84 ortalama ekvatoral yarıçap ~ metre)
        R_EARTH = 6378137.0

        # Dereceyi radyana çevirme
        lat_rad = np.radians(lat)
        lon_rad = np.radians(lon)
        lat0_rad = np.radians(lat0)
        lon0_rad = np.radians(lon0)

        # Equirectangular dönüşüm denklemleri:
        # X (East)  = R * (lon - lon0) * cos(lat0)
        # Y (North) = R * (lat - lat0)
        x = R_EARTH * (lon_rad - lon0_rad) * np.cos(lat0_rad)
        y = R_EARTH * (lat_rad - lat0_rad)

        return x, y, lat0, lon0

    @classmethod
    def load_pixhawk_csv(cls, filepath: str) -> Dict[str, np.ndarray]:
        """
        Pixhawk / ArduPilot / PX4 standart log CSV dosyasını okur ve EKF için hazırlar.
        Beklenen sütunlar (veya benzeri): Timestamp, GPS_Lat, GPS_Lon, IMU_Acc, IMU_Gyr, Speed, Yaw

        Parametreler:
            filepath (str): CSV dosya yolu

        Döndürür:
            Dict[str, np.ndarray]: EKF simülasyonu için 'time', 'noisy_gps', 'noisy_controls' vs.
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Log dosyası bulunamadı: {filepath}")

        df = pd.read_csv(filepath)

        # Gerekli sütun kontrolleri ve esnek eşleme
        # Sütun adlarındaki baştaki/sondaki boşlukları temizle
        df.columns = df.columns.str.strip()

        # Zaman adımı (Timestamp - saniyeye çevir)
        time_col = next((col for col in df.columns if 'time' in col.lower() or 'timestamp' in col.lower()), None)
        if time_col:
            time_data = df[time_col].values.astype(float)
            # Eğer mikro/milisaniye ise saniyeye çevir
            if time_data[-1] - time_data[0] > 1e5:
                time_data /= 1e6  # mikrosaniye
            elif time_data[-1] - time_data[0] > 1000 and (time_data[-1] - time_data[0]) < 1e6:
                time_data /= 1e3  # milisaniye
        else:
            # Timestamp yoksa varsayılan 10Hz oluştur
            time_data = np.arange(len(df)) * 0.1

        # GPS Enlem / Boylam okuma ve X-Y dönüşümü
        lat_col = next((col for col in df.columns if 'lat' in col.lower()), 'GPS_Lat')
        lon_col = next((col for col in df.columns if 'lon' in col.lower()), 'GPS_Lon')
        
        lats = df[lat_col].values.astype(float)
        lons = df[lon_col].values.astype(float)
        x_gps, y_gps, _, _ = cls.latlon_to_xy(lats, lons)
        noisy_gps = np.column_stack((x_gps, y_gps))

        # Kontrol girdileri (Hız ve Dönüş Hızı)
        # Çizgisel hız (Speed / Odometry)
        speed_col = next((col for col in df.columns if 'speed' in col.lower() or 'vel' in col.lower()), None)
        if speed_col:
            speed_data = df[speed_col].values.astype(float)
        else:
            # Hız bilgisi yoksa ardışık GPS koordinatlarından türet
            speed_data = np.zeros(len(df))
            for i in range(1, len(df)):
                dt = max(time_data[i] - time_data[i-1], 1e-4)
                dist = np.sqrt((x_gps[i] - x_gps[i-1])**2 + (y_gps[i] - y_gps[i-1])**2)
                speed_data[i] = dist / dt
            speed_data[0] = speed_data[1]

        # Açısal dönüş hızı (IMU_Gyr Z ekseni / Yaw rate)
        gyr_col = next((col for col in df.columns if 'gyr_z' in col.lower() or 'yaw_rate' in col.lower() or 'omega' in col.lower()), None)
        if gyr_col:
            gyr_data = df[gyr_col].values.astype(float)
        else:
            # Dönüş hızı yoksa GPS rotasından yaklaşık açı türet
            gyr_data = np.zeros(len(df))
            yaw_est = np.arctan2(np.gradient(y_gps), np.gradient(x_gps))
            for i in range(1, len(df)):
                dt = max(time_data[i] - time_data[i-1], 1e-4)
                diff = yaw_est[i] - yaw_est[i-1]
                while diff > np.pi: diff -= 2 * np.pi
                while diff < -np.pi: diff += 2 * np.pi
                gyr_data[i] = diff / dt

        noisy_controls = np.column_stack((speed_data, gyr_data))

        # Gerçek verilerde Ground Truth (True_X, True_Y, True_Yaw, True_Speed) var mı kontrol et
        if "True_X" in df.columns and "True_Y" in df.columns and "True_Yaw" in df.columns and "True_Speed" in df.columns:
            true_states = np.column_stack((df["True_X"].values, df["True_Y"].values, df["True_Yaw"].values, df["True_Speed"].values))
        else:
            # Ground truth yoksa yaklaşık yörüngeyi referans al (görselleştirme için)
            yaw_approx = np.arctan2(np.gradient(y_gps), np.gradient(x_gps))
            true_states = np.column_stack((x_gps, y_gps, yaw_approx, speed_data))

        return {
            "time": time_data,
            "noisy_gps": noisy_gps,
            "noisy_controls": noisy_controls,
            "true_states": true_states,  # Ground Truth veya yaklaşık referans yörünge
            "true_controls": noisy_controls
        }

    @classmethod
    def load_kitti_oxts(cls, directory_path: str) -> Dict[str, np.ndarray]:
        """
        KITTI veri seti OXTS formatını (ASCII metin dosyaları) okur.
        KITTI oxts sütunları:
            0: lat (enlem), 1: lon (boylam), 2: alt (irtifa)
            3: roll, 4: pitch, 5: yaw (yönelim)
            8: vf (ileri yönlü hız - forward velocity)
            17: wz (Z ekseni etrafındaki dönüş hızı - yaw rate)

        Parametreler:
            directory_path (str): OXTS metin dosyalarının bulunduğu klasör veya tek bir oxts.txt dosyası

        Döndürür:
            Dict[str, np.ndarray]: EKF simülasyon formatına dönüştürülmüş veri dizileri.
        """
        if os.path.isfile(directory_path):
            files = [directory_path]
        elif os.path.isdir(directory_path):
            files = sorted([os.path.join(directory_path, f) for f in os.listdir(directory_path) if f.endswith('.txt')])
        else:
            raise FileNotFoundError(f"KITTI yolu bulunamadı: {directory_path}")

        data_rows = []
        for f in files:
            with open(f, 'r') as file:
                for line in file:
                    vals = [float(x) for x in line.strip().split()]
                    if len(vals) >= 18:
                        data_rows.append(vals)

        data_mat = np.array(data_rows)
        if len(data_mat) == 0:
            raise ValueError("KITTI verisi okunamadı veya dosya boş!")

        lats = data_mat[:, 0]
        lons = data_mat[:, 1]
        yaws = data_mat[:, 5]
        vf = data_mat[:, 8]    # İleri yönlü hız
        wz = data_mat[:, 17]   # Z ekseni açısal hızı

        # X-Y Dönüşümü
        x_gps, y_gps, _, _ = cls.latlon_to_xy(lats, lons)
        noisy_gps = np.column_stack((x_gps, y_gps))
        noisy_controls = np.column_stack((vf, wz))

        # KITTI loglarında 10 Hz (0.1s) varsayılan örnekleme frekansıdır
        time_data = np.arange(len(data_mat)) * 0.1

        # Ground Truth olarak KITTI'nin yüksek hassasiyetli GPS/IMU yörüngesi alınır
        true_states = np.column_stack((x_gps, y_gps, yaws, vf))

        return {
            "time": time_data,
            "noisy_gps": noisy_gps,
            "noisy_controls": noisy_controls,
            "true_states": true_states,
            "true_controls": noisy_controls
        }

    @staticmethod
    def generate_sample_pixhawk_csv(filepath: str = "sample_pixhawk_log.csv") -> str:
        """
        Test amacıyla gerçekçi bir Pixhawk / ArduPilot CSV log dosyası üretir ve kaydeder.
        Bu sayede harici veri indirimi yapılmadan sistem hemen test edilebilir.
        """
        gen = SyntheticDataGenerator(dt=0.1, total_time=40.0)
        data = gen.generate_figure_eight(radius=40.0, speed=4.0, gps_noise_std=1.5)

        # X-Y metre koordinatlarını geri Enlem-Boylam derecelerine dönüştürelim (Ters dönüşüm)
        lat0, lon0 = 39.925533, 32.866287  # Örnek başlangıç konumu (Ankara)
        R_EARTH = 6378137.0
        
        lats = lat0 + np.degrees(data["noisy_gps"][:, 1] / R_EARTH)
        lons = lon0 + np.degrees(data["noisy_gps"][:, 0] / (R_EARTH * np.cos(np.radians(lat0))))

        df = pd.DataFrame({
            "Timestamp": data["time"],
            "GPS_Lat": lats,
            "GPS_Lon": lons,
            "Speed": data["noisy_controls"][:, 0],
            "Yaw_Rate": data["noisy_controls"][:, 1],
            "IMU_Acc_X": np.random.normal(0, 0.1, len(lats)),
            "IMU_Gyr_Z": data["noisy_controls"][:, 1],
            "True_X": data["true_states"][:, 0],
            "True_Y": data["true_states"][:, 1],
            "True_Yaw": data["true_states"][:, 2],
            "True_Speed": data["true_states"][:, 3]
        })

        df.to_csv(filepath, index=False)
        return filepath
