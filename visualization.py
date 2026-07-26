"""
visualization.py
----------------
Simülasyon Çıktıları Görselleştirme ve Analiz Modülü.

Bu modül; Ground Truth (Gerçek Yörünge), Noisy GPS (Gürültülü GPS Ölçümleri) ve
EKF Kestirim (Estimated) rotalarını harita üzerinde üst üste çizer. Ayrıca kovaryans
(varyans) elipsleri ile belirsizlik analizi yapar ve Hata Kareleri Ortalamasının
Karekökü (RMSE - Root Mean Square Error) grafiklerini oluşturur.

Yazar: Otonom Sistemler Mühendisliği & Robotik Algoritma Ekibi
Standartlar: OOP, Akademik Yayın ve Endüstriyel Raporlama Kalitesi
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from typing import List, Optional, Tuple


class EKFVisualizer:
    """
    EKF Simülasyon Görselleştirme ve Hata Analizi Sınıfı.
    
    Tüm grafikleri endüstriyel standartlarda, net açıklamalar,
    leyantlar (legend) ve eksen etiketleriyle oluşturur.
    """

    def __init__(self, save_dir: str = "results", figsize: Tuple[int, int] = (14, 10)):
        """
        Yapıcı Metod.

        Parametreler:
            save_dir (str): Üretilen grafiklerin kaydedileceği klasör
            figsize (Tuple[int, int]): Varsayılan figür boyutları (inç)
        """
        self.save_dir = save_dir
        self.figsize = figsize
        
        # Sonuç klasörünü oluştur
        if not os.path.exists(self.save_dir):
            os.makedirs(self.save_dir, exist_ok=True)

        # Matplotlib görsel ayarları
        plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
        plt.rcParams.update({
            'font.size': 11,
            'axes.labelsize': 12,
            'axes.titlesize': 14,
            'legend.fontsize': 11,
            'lines.linewidth': 2
        })

    def plot_trajectory_with_ellipses(self, 
                                      true_states: np.ndarray, 
                                      noisy_gps: np.ndarray, 
                                      estimated_states: np.ndarray, 
                                      covariances: List[np.ndarray], 
                                      step: int = 15, 
                                      confidence_scale: float = 2.447, 
                                      title: str = "UGV/USV Sensör Füzyonu - EKF Navigasyon Rota Analizi",
                                      filename: str = "ekf_trajectory_analysis.png") -> None:
        """
        2D Rota haritası üzerinde Gerçek Yörünge, GPS Ölçümleri, EKF Kestirimi ve 
        2D Hata Kovaryansı Elipslerini çizer.

        Parametreler:
            true_states (np.ndarray): [N, 4] boyutlu Ground Truth matrisi (px, py, theta, v)
            noisy_gps (np.ndarray): [N, 2] boyutlu gürültülü GPS ölçümleri (px_meas, py_meas)
            estimated_states (np.ndarray): [N, 4] boyutlu EKF kestirim matrisi
            covariances (List[np.ndarray]): Her adım için 4x4 boyutlu kovaryans matrisleri listesi
            step (int): Kaç adımda bir varyans elipsi çizileceği (görsel karmaşayı önlemek için)
            confidence_scale (float): %95 güven aralığı için chi-kare ölçek çarpanı (2 serbestlik derecesi için 2.447)
            title (str): Grafik başlığı
            filename (str): Kaydedilecek dosya adı
        """
        fig, ax = plt.subplots(figsize=self.figsize)

        # 1. Gürültülü GPS Ölçümlerini Çizdir (Arka plan noktaları)
        ax.scatter(noisy_gps[:, 0], noisy_gps[:, 1], 
                   color='red', alpha=0.35, s=15, label='Noisy GPS Ölçümleri ($z_k$)', zorder=2)

        # 2. Ground Truth (Gerçek Yörünge)
        ax.plot(true_states[:, 0], true_states[:, 1], 
                color='black', linestyle='--', linewidth=2.2, label='Ground Truth (Gerçek Rota)', zorder=3)

        # 3. EKF Kestirim Rota Çizgisi
        ax.plot(estimated_states[:, 0], estimated_states[:, 1], 
                color='#0052cc', linewidth=2.5, label='EKF Tahmin Rotası ($\hat{x}_{k|k}$)', zorder=4)

        # 4. Kovaryans / Varyans Elipslerinin Çizimi (%95 Güven Aralığı)
        ellipse_added_to_legend = False
        for i in range(0, len(estimated_states), step):
            # Sadece konum (X, Y) kovaryans alt matrisini al [0:2, 0:2]
            P_xy = covariances[i][0:2, 0:2]
            
            # Özdeğerler (eigenvalues) ve özvektörler (eigenvectors) hesaplanır
            eigenvals, eigenvecs = np.linalg.eigh(P_xy)
            
            # Elipsin yönelim açısı (rad -> derece)
            angle = np.degrees(np.arctan2(eigenvecs[1, 0], eigenvecs[0, 0]))
            
            # Elips eksen uzunlukları (%95 güven aralığı için chi-kare ile ölçeklendirilir)
            width, height = 2 * confidence_scale * np.sqrt(np.maximum(eigenvals, 1e-8))

            ell = Ellipse(xy=(estimated_states[i, 0], estimated_states[i, 1]),
                          width=width, height=height, angle=angle,
                          edgecolor='darkblue', facecolor='c', alpha=0.25,
                          label='Varyans Elipsi (%95 Güven Aralığı)' if not ellipse_added_to_legend else "")
            ax.add_patch(ell)
            ellipse_added_to_legend = True

        # Başlangıç ve Bitiş noktalarını işaretle
        ax.plot(true_states[0, 0], true_states[0, 1], 'go', markersize=10, label='Başlangıç Noktası', zorder=5)
        ax.plot(true_states[-1, 0], true_states[-1, 1], 'ms', markersize=10, label='Bitiş Noktası', zorder=5)

        ax.set_title(title, pad=15)
        ax.set_xlabel('Doğu / X Konumu (Metre)')
        ax.set_ylabel('Kuzey / Y Konumu (Metre)')
        ax.legend(loc='best', frameon=True, framealpha=0.9)
        ax.axis('equal')
        ax.grid(True, linestyle=':', alpha=0.7)

        save_path = os.path.join(self.save_dir, filename)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        plt.close(fig)
        print(f"[GÖRSELLEŞTİRME] Rota analizi grafiği kaydedildi: {save_path}")

    def plot_rmse_analysis(self, 
                           time_steps: np.ndarray, 
                           true_states: np.ndarray, 
                           estimated_states: np.ndarray, 
                           noisy_gps: Optional[np.ndarray] = None, 
                           filename: str = "ekf_rmse_analysis.png") -> Tuple[float, float, float, float]:
        """
        Zamana bağlı Hata Kareleri Ortalamasının Karekökü (RMSE - Root Mean Square Error)
        grafiklerini çizdirir ve ortalama hata istatistiklerini hesaplar.

        Parametreler:
            time_steps (np.ndarray): Zaman adımları dizisi
            true_states (np.ndarray): [N, 4] Ground Truth dizisi
            estimated_states (np.ndarray): [N, 4] EKF Tahmin dizisi
            noisy_gps (Optional[np.ndarray]): [N, 2] GPS verisi (karşılaştırma için)
            filename (str): Kaydedilecek dosya adı

        Döndürür:
            Tuple[float, float, float, float]: (Ortalama X RMSE, Ortalama Y RMSE, Ortalama Heading RMSE, Ortalama Hız RMSE)
        """
        # Konum hataları
        err_x = estimated_states[:, 0] - true_states[:, 0]
        err_y = estimated_states[:, 1] - true_states[:, 1]
        pos_error_ekf = np.sqrt(err_x**2 + err_y**2)

        if noisy_gps is not None:
            gps_err_x = noisy_gps[:, 0] - true_states[:, 0]
            gps_err_y = noisy_gps[:, 1] - true_states[:, 1]
            pos_error_gps = np.sqrt(gps_err_x**2 + gps_err_y**2)
        else:
            pos_error_gps = None

        # Yönelim (Heading) hatası [-pi, pi] aralığında normalize edilerek hesaplanmalı
        err_theta = estimated_states[:, 2] - true_states[:, 2]
        err_theta = np.arctan2(np.sin(err_theta), np.cos(err_theta))  # Açı normalize
        err_theta_deg = np.degrees(np.abs(err_theta))

        # Çizgisel Hız hatası
        err_v = np.abs(estimated_states[:, 3] - true_states[:, 3])

        # Ortalama (Kümülatif) RMSE Hesaplamaları
        rmse_x = np.sqrt(np.mean(err_x**2))
        rmse_y = np.sqrt(np.mean(err_y**2))
        rmse_pos = np.sqrt(np.mean(pos_error_ekf**2))
        rmse_theta = np.sqrt(np.mean(err_theta**2))
        rmse_v = np.sqrt(np.mean(err_v**2))

        # 3 Alt Grafik (Subplot) Şeklinde Çizdirme
        fig, axes = plt.subplots(3, 1, figsize=(12, 11), sharex=True)

        # 1. Konum Hatanın Zamana Göre Değişimi
        axes[0].plot(time_steps, pos_error_ekf, color='#0052cc', label=f'EKF Konum Hatası (Ort RMSE: {rmse_pos:.2f} m)', linewidth=2)
        if pos_error_gps is not None:
            rmse_gps_pos = np.sqrt(np.mean(pos_error_gps**2))
            axes[0].plot(time_steps, pos_error_gps, color='red', alpha=0.4, linestyle='--', label=f'Ham GPS Hatası (Ort RMSE: {rmse_gps_pos:.2f} m)', linewidth=1.2)
        axes[0].set_title('Zamana Bağlı Konum Kestirim Hatası (Öklid Mesafesi)', pad=10)
        axes[0].set_ylabel('Konum Hatası (m)')
        axes[0].legend(loc='upper right')
        axes[0].grid(True, linestyle=':', alpha=0.7)

        # 2. Yönelim (Heading) Hatanın Zamana Göre Değişimi
        axes[1].plot(time_steps, err_theta_deg, color='darkgreen', label=f'EKF Yönelim Hatası (Ort RMSE: {np.degrees(rmse_theta):.2f}°)', linewidth=2)
        axes[1].set_title('Zamana Bağlı Yönelim (Yaw/Heading) Hatası', pad=10)
        axes[1].set_ylabel('Açısal Hata (Derece)')
        axes[1].legend(loc='upper right')
        axes[1].grid(True, linestyle=':', alpha=0.7)

        # 3. Hız Hatanın Zamana Göre Değişimi
        axes[2].plot(time_steps, err_v, color='purple', label=f'EKF Çizgisel Hız Hatası (Ort RMSE: {rmse_v:.2f} m/s)', linewidth=2)
        axes[2].set_title('Zamana Bağlı Çizgisel Hız Kestirim Hatası', pad=10)
        axes[2].set_xlabel('Simülasyon Süresi (Saniye)')
        axes[2].set_ylabel('Hız Hatası (m/s)')
        axes[2].legend(loc='upper right')
        axes[2].grid(True, linestyle=':', alpha=0.7)

        save_path = os.path.join(self.save_dir, filename)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        plt.close(fig)
        print(f"[GÖRSELLEŞTİRME] RMSE analiz grafiği kaydedildi: {save_path}")

        return rmse_x, rmse_y, np.degrees(rmse_theta), rmse_v

    def plot_state_evolution(self, 
                             time_steps: np.ndarray, 
                             true_states: np.ndarray, 
                             estimated_states: np.ndarray, 
                             filename: str = "ekf_state_evolution.png") -> None:
        """
        Durum vektörü elemanlarının (X, Y, Theta, V) ayrı ayrı zaman içindeki
        gerçek ve kestirilmiş değerlerini gösterir.
        """
        fig, axes = plt.subplots(4, 1, figsize=(13, 12), sharex=True)
        labels = ['X Konumu (m)', 'Y Konumu (m)', 'Yönelim - Yaw (Derece)', 'Çizgisel Hız (m/s)']
        colors = ['#0052cc', '#cc0000', '#008000', '#800080']

        for i in range(4):
            val_true = true_states[:, i]
            val_est = estimated_states[:, i]
            
            # 2. indeks (theta) ise dereceye çevir
            if i == 2:
                val_true = np.degrees(val_true)
                val_est = np.degrees(val_est)

            axes[i].plot(time_steps, val_true, 'k--', label='Ground Truth', linewidth=1.8)
            axes[i].plot(time_steps, val_est, color=colors[i], label='EKF Kestirimi', linewidth=2)
            axes[i].set_ylabel(labels[i])
            axes[i].legend(loc='best')
            axes[i].grid(True, linestyle=':', alpha=0.7)

        axes[3].set_xlabel('Zaman (Saniye)')
        axes[0].set_title('Durum Vektörü Bileşenlerinin Zamansal Evrimi ve Takip Performansı', pad=12)
        
        save_path = os.path.join(self.save_dir, filename)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        plt.close(fig)
        print(f"[GÖRSELLEŞTİRME] Durum evrim grafiği kaydedildi: {save_path}")
