"""
ekf.py
------
Genişletilmiş Kalman Filtresi (Extended Kalman Filter - EKF) Çekirdek Sınıfı.

Bu modül, Otonom Kara ve Su Araçları (UGV/USV) için doğrusal olmayan kinematik
hareket modeli (State Transition Model) ve doğrusal GPS gözlem modeli (Measurement Model)
üzerine kurulu EKF algoritmasını içerir.

Yazar: Otonom Sistemler Mühendisliği & Robotik Algoritma Ekibi
Standartlar: OOP, Endüstriyel & Akademik Robotik Navigasyon Standartları
"""

import numpy as np
from typing import Tuple, Optional


class ExtendedKalmanFilter:
    """
    Genişletilmiş Kalman Filtresi (EKF) Sınıfı.
    
    Durum Vektörü (State Vector - x):
        x = [p_x, p_y, theta, v]^T (4x1 matris)
        p_x   : X eksenindeki konum (metre)
        p_y   : Y eksenindeki konum (metre)
        theta : Yönelim / Yaw açısı (radyan, [-pi, pi] aralığında normalize)
        v     : Çizgisel hız (m/s)

    Kontrol Girdisi (Control Input - u):
        u = [v_meas, omega]^T (2x1 matris)
        v_meas : Odometri veya IMU tabanlı ölçülen çizgisel hız (m/s)
        omega  : IMU Jiroskop tabanlı ölçülen açısal dönüş hızı (radyan/s)

    Gözlem Vektörü (Measurement Vector - z):
        z = [p_x_meas, p_y_meas]^T (2x1 matris)
        GPS veya konumlandırma sisteminden gelen X ve Y koordinatları.
    """

    def __init__(self, x0: np.ndarray, P0: np.ndarray, Q: np.ndarray, R: np.ndarray):
        """
        EKF Sınıfı Yapıcı Metodu (Constructor).

        Parametreler:
            x0 (np.ndarray): Başlangıç durum vektörü (4x1 veya 4, shape)
            P0 (np.ndarray): Başlangıç durum kovaryans matrisi (4x4)
            Q  (np.ndarray): Süreç gürültüsü kovaryans matrisi (Process Noise Covariance) (4x4)
            R  (np.ndarray): Ölçüm gürültüsü kovaryans matrisi (Measurement Noise Covariance) (2x2)
        """
        # Durum vektörünü 4x1 sütun vektörü olarak başlat
        self.x = x0.reshape(4, 1).astype(float)
        
        # Kovaryans ve gürültü matrislerini ata ve boyutlarını doğrula
        assert P0.shape == (4, 4), "P0 matrisi 4x4 boyutunda olmalıdır."
        assert Q.shape == (4, 4), "Q matrisi 4x4 boyutunda olmalıdır."
        assert R.shape == (2, 2), "R matrisi 2x2 boyutunda olmalıdır."

        self.P = P0.astype(float)
        self.Q = Q.astype(float)
        self.R = R.astype(float)
        
        # Birim matris (4x4) - Güncelleme adımında Joseph formu veya standart form için kullanıyoruz
        self.I = np.eye(4)

    @staticmethod
    def normalize_angle(angle: float) -> float:
        """
        Açıyı [-pi, pi] aralığına normalize eder.
        Robotiğin temel kuralıdır: Açılar periyodik olduğu için 360 derece ile 0 derece
        arasındaki sıçramaların EKF kazancını patlatmasını önler.
        """
        while angle > np.pi:
            angle -= 2.0 * np.pi
        while angle < -np.pi:
            angle += 2.0 * np.pi
        return angle

    def _compute_F_jacobian(self, x: np.ndarray, u: np.ndarray, dt: float) -> np.ndarray:
        """
        Durum Geçiş Jacobian Matrisini (State Transition Jacobian Matrix - F_j) hesaplar.
        
        Matematiksel Model (f):
            f_1(x, u) = p_x + v * cos(theta) * dt
            f_2(x, u) = p_y + v * sin(theta) * dt
            f_3(x, u) = theta + omega * dt
            f_4(x, u) = v_meas
            
        Jacobian Türev Denklemleri (F_j = df / dx):
            F_j[i, j] = df_i / dx_j
            
            Satır 1 (df_1 / dx):
                df_1 / dp_x   = 1
                df_1 / dp_y   = 0
                df_1 / dtheta = -v * sin(theta) * dt
                df_1 / dv     = cos(theta) * dt
                
            Satır 2 (df_2 / dx):
                df_2 / dp_x   = 0
                df_2 / dp_y   = 1
                df_2 / dtheta = v * cos(theta) * dt
                df_2 / dv     = sin(theta) * dt
                
            Satır 3 (df_3 / dx):
                df_3 / dp_x   = 0, df_3 / dp_y = 0, df_3 / dtheta = 1, df_3 / dv = 0
                
            Satır 4 (df_4 / dx):
                v_{k+1} doğrudan v_meas (kontrol girdisi) olarak tanmlandığı için
                mevcut durum vektöründeki v_k'ya bağlı türevi 0'dır:
                df_4 / dp_x = 0, df_4 / dp_y = 0, df_4 / dtheta = 0, df_4 / dv = 0
                
        Döndürür:
            F_j (np.ndarray): 4x4 Jacobian matrisi
        """
        theta = x[2, 0]
        v = x[3, 0]
        
        F_j = np.eye(4)
        
        # 1. Satır türevleri
        F_j[0, 2] = -v * np.sin(theta) * dt
        F_j[0, 3] = np.cos(theta) * dt
        
        # 2. Satır türevleri
        F_j[1, 2] = v * np.cos(theta) * dt
        F_j[1, 3] = np.sin(theta) * dt
        
        # 3. Satır (zaten birim matristen dolayı F_j[2, 2] = 1, diğerleri 0)
        
        # 4. Satır (v_{k+1} = v_meas olduğundan v_k'ya göre türev 0)
        F_j[3, 3] = 0.0
        
        return F_j

    def _compute_H_jacobian(self) -> np.ndarray:
        """
        Gözlem Modeli Jacobian Matrisini (Measurement Jacobian Matrix - H_j) hesaplar.
        
        Matematiksel Model (h):
            GPS yalnızca konum koordinatlarını ölçer:
            h_1(x) = p_x
            h_2(x) = p_y
            
        Jacobian Türev Denklemleri (H_j = dh / dx):
            dh_1 / dp_x = 1, dh_1 / dp_y = 0, dh_1 / dtheta = 0, dh_1 / dv = 0
            dh_2 / dp_x = 0, dh_2 / dp_y = 1, dh_2 / dtheta = 0, dh_2 / dv = 0
            
        Döndürür:
            H_j (np.ndarray): 2x4 Gözlem Jacobian matrisi
        """
        H_j = np.zeros((2, 4))
        H_j[0, 0] = 1.0
        H_j[1, 1] = 1.0
        return H_j

    def predict(self, u: np.ndarray, dt: float) -> np.ndarray:
        """
        EKF Tahmin (Predict / Propagation) Adımı.
        Kontrol girdilerini kullanarak bir sonraki adımı tahmin eder.
        
        Parametreler:
            u  (np.ndarray): Kontrol vektörü [v_meas, omega]^T (2x1)
            dt (float): Zaman adım büyüklüğü (saniye)
            
        Döndürür:
            self.x (np.ndarray): Güncellenmiş tahmini durum vektörü (4x1)
        """
        u = u.reshape(2, 1)
        v_meas = u[0, 0]
        omega = u[1, 0]

        # Önceki durum değişkenlerini çıkar
        px = self.x[0, 0]
        py = self.x[1, 0]
        theta = self.x[2, 0]
        v = self.x[3, 0]

        # ---------------------------------------------------------------------
        # 1. Durum Vektörünün Tahmini (State Propagation via Non-linear Kinematic Model f)
        # ---------------------------------------------------------------------
        # x_{k|k-1} = f(x_{k-1|k-1}, u_k)
        px_pred = px + v * np.cos(theta) * dt
        py_pred = py + v * np.sin(theta) * dt
        theta_pred = self.normalize_angle(theta + omega * dt)
        v_pred = v_meas  # Doğrudan ölçülen hızı ata (veya kinetik modele göre)

        # Tahmin edilen yeni durumu kaydet
        self.x = np.array([[px_pred], [py_pred], [theta_pred], [v_pred]])

        # ---------------------------------------------------------------------
        # 2. Hata Kovaryansının Tahmini (Covariance Propagation)
        # ---------------------------------------------------------------------
        # P_{k|k-1} = F_k * P_{k-1|k-1} * F_k^T + Q
        # Doğrusal olmayan modelin Jacobian matrisi F_k hesaplanır:
        F_k = self._compute_F_jacobian(self.x, u, dt)
        
        self.P = np.dot(np.dot(F_k, self.P), F_k.T) + self.Q
        
        return self.x

    def update(self, z: np.ndarray) -> np.ndarray:
        """
        EKF Güncelleme (Update / Correction) Adımı.
        Sensörden (GPS) gelen yeni ölçümlerle tahmin edilen durumu düzeltir.

        Parametreler:
            z (np.ndarray): Gözlem / Ölçüm vektörü [p_x_meas, p_y_meas]^T (2x1)

        Döndürür:
            self.x (np.ndarray): Güncellenmiş kestirim durum vektörü (4x1)
        """
        z = z.reshape(2, 1)

        # ---------------------------------------------------------------------
        # 1. Gözlem Modeli ve Jacobian Hesaplaması
        # ---------------------------------------------------------------------
        H_k = self._compute_H_jacobian()

        # Tahmini durum üzerinden beklenen sensör ölçümü (h(x_{k|k-1}))
        z_pred = np.dot(H_k, self.x)  # Gözlem modelimiz doğrusal olduğu için H * x

        # ---------------------------------------------------------------------
        # 2. Yenilik (Innovation / Residual) Vektörü ve Kovaryansı
        # ---------------------------------------------------------------------
        # y = z_k - h(x_{k|k-1}) -> Gerçek ölçüm ile tahmini ölçüm arasındaki fark
        y = z - z_pred
        
        # S = H_k * P_{k|k-1} * H_k^T + R -> Yenilik kovaryansı (Innovation Covariance)
        S = np.dot(np.dot(H_k, self.P), H_k.T) + self.R

        # ---------------------------------------------------------------------
        # 3. Kalman Kazancı (Kalman Gain - K) Hesaplaması
        # ---------------------------------------------------------------------
        # K = P_{k|k-1} * H_k^T * S^{-1}
        # Hatanın ne kadarının modele, ne kadarının sensöre bağlanacağını belirler.
        S_inv = np.linalg.inv(S)
        K = np.dot(np.dot(self.P, H_k.T), S_inv)

        # ---------------------------------------------------------------------
        # 4. Durum Vektörünün ve Kovaryans Matrisinin Güncellenmesi (Correction)
        # ---------------------------------------------------------------------
        # Durum Güncellemesi: x_{k|k} = x_{k|k-1} + K * y
        self.x = self.x + np.dot(K, y)
        self.x[2, 0] = self.normalize_angle(self.x[2, 0])  # Açı yönelimini tekrar normalize et

        # Kovaryans Güncellemesi: Joseph Formülasyonu
        # P_{k|k} = (I - K * H) * P_{k|k-1} * (I - K * H)^T + K * R * K^T
        # Sayısal stabiliteyi artırır ve matrisin simetrik / pozitif tanımlı kalmasını garanti eder.
        I_KH = self.I - np.dot(K, H_k)
        self.P = np.dot(np.dot(I_KH, self.P), I_KH.T) + np.dot(np.dot(K, self.R), K.T)

        return self.x

    def get_state(self) -> np.ndarray:
        """Anlık durum vektörünü (4x1) döndürür."""
        return self.x.copy()

    def get_covariance(self) -> np.ndarray:
        """Anlık durum kovaryans matrisini (4x4) döndürür."""
        return self.P.copy()
