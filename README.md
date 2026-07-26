# 🚗🧭 UGV/USV Sensör Füzyonu & Genişletilmiş Kalman Filtresi (EKF) Navigasyon Aracı

![Python Version](https://img.shields.io/badge/Python-3.9%2B-blue.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Standards](https://img.shields.io/badge/Standards-Academic%20%26%20Industrial%20Robotics-purple.svg)
![Domain](https://img.shields.io/badge/Domain-Autonomous%20Vehicles%20(UGV%2FUSV)-orange.svg)

Bu proje; **İnsansız Kara Araçları (UGV - Unmanned Ground Vehicle)** ve **İnsansız Su Araçları (USV - Unmanned Surface Vehicle)** için endüstriyel ve akademik standartlarda tasarlanmış, **Genişletilmiş Kalman Filtresi (Extended Kalman Filter - EKF)** tabanlı bir sensör füzyonu, simülasyon ve analiz aracıdır.

Doğrusal olmayan araç kinemağini modelleyerek, gürültülü **GPS (Global Positioning System)** konum ölçümleri ile **IMU / Odometri (Inertial Measurement Unit / Odometry)** hız ve yönelim verilerini optimal bir şekilde birleştirir.

---

## 📑 İçindekiler
1. [Neden Standart KF Değil de EKF? (Temel Teorik Farklar)](#1-neden-standart-kf-değil-de-ekf-temel-teorik-farklar)
2. [Matematiksel Model ve Jacobian Türev Denklemleri](#2-matematiksel-model-ve-jacobian-türev-denklemleri)
3. [Proje Mimarisi ve Modüler Yapı](#3-proje-mimarisi-ve-modüler-yapı)
4. [Kurulum ve Gereksinimler](#4-kurulum-ve-gereksinimler)
5. [Kullanım ve Çalıştırma Modları](#5-kullanım-ve-çalıştırma-modları)
   - [Sanal Veri Modu (Synthetic Figure-8)](#a-sanal-veri-modu-synthetic-figure-8)
   - [ArduPilot / Pixhawk CSV Log Modu](#b-ardupilot--pixhawk-csv-log-modu)
   - [KITTI Veri Seti Entegrasyonu (OXTS Formatı)](#c-kitti-veri-seti-entegrasyonu-oxts-formatı)
6. [Çıktı Analizi, RMSE ve Varyans Elipsleri](#6-çıktı-analizi-rmse-ve-varyans-elipsleri)

---

## 1. Neden Standart KF Değil de EKF? (Temel Teorik Farklar)

Standart **Kalman Filtresi (KF)**, yalnızca sistem dinamiklerinin (hareket modeli) ve sensör gözlem modellerinin **tamamen doğrusal (linear)** olduğu durumlarda optimal çalışır. Standart KF model denklemleri şu şekildedir:

$$\mathbf{x}_{k+1} = \mathbf{F} \mathbf{x}_k + \mathbf{B} \mathbf{u}_k + \mathbf{w}_k$$

$$\mathbf{z}_k = \mathbf{H} \mathbf{x}_k + \mathbf{v}_k$$

Burada $\mathbf{F}$ ve $\mathbf{H}$ sabit katsayılı matrislerdir. Ancak, bir otonom kara veya su aracının (UGV/USV) 2D/3D düzlemdeki hareketi doğası gereği **doğrusal değildir (non-linear)**.

### EKF'nin Üstünlüğü ve Zorunluluğu:
1. **Trigonometrik Dönüşümler ($\sin$ ve $\cos$):**  
   Bir aracın çizgisel hızı ($v$) ile X ve Y eksenlerindeki konum değişimini hesaplarken yönelim açısına ($\theta$) bağlı olarak $\cos(\theta)$ ve $\sin(\theta)$ terimleri devreye girer. Standart KF, matris çarpımlarıyla trigonometrik fonksiyonları temsil edemez.
2. **Taylor Serisi ile Doğrusallaştırma (Linearization via Jacobian):**  
   EKF, doğrusal olmayan diferansiyel denklemleri anlık tahmin noktası ($\hat{\mathbf{x}}_{k|k-1}$) etrafında 1. dereceden Taylor serisi açılımı ile **doğrusallaştırır**. Bu işlem, **Jacobian Matrislerinin ($\mathbf{F}_j, \mathbf{H}_j$)** kısmi türevler alınarak hesaplanmasıyla gerçekleştirilir.
3. **Kovaryansın Doğru Yayılımı:**  
   Standart KF, açı yönelimindeki belirsizliği konum hatasına doğru bir şekilde yansıtamaz. EKF ise Jacobian matrisi sayesinde yaw açısındaki bir varyansın, zamanla X ve Y konum kovaryans elipslerini nasıl gerip döndüreceğini (error ellipse propagation) tam olarak hesaplar.

---

## 2. Matematiksel Model ve Jacobian Türev Denklemleri

Sistemimizde Durum Vektörü ($\mathbf{x}$) 4 değişkenden, Kontrol Girdisi ($\mathbf{u}$) 2 değişkenden ve Gözlem Vektörü ($\mathbf{z}$) 2 değişkenden oluşmaktadır:

$$\mathbf{x} = \begin{bmatrix} p_x \\ p_y \\ \theta \\ v \end{bmatrix}, \quad \mathbf{u} = \begin{bmatrix} v_{\text{meas}} \\ \omega \end{bmatrix}, \quad \mathbf{z} = \begin{bmatrix} p_{x,\text{meas}} \\ p_{y,\text{meas}} \end{bmatrix}$$

### A. Doğrusal Olmayan Hareket Modeli ($f$):
Aracın $k+1$ adımındaki tahmini konumu kinematik denklemlerle hesaplanır:

$$p_{x, k+1} = p_{x, k} + v_k \cdot \cos(\theta_k) \cdot dt$$

$$p_{y, k+1} = p_{y, k} + v_k \cdot \sin(\theta_k) \cdot dt$$

$$\theta_{k+1} = \theta_k + \omega \cdot dt$$

$$v_{k+1} = v_{\text{meas}}$$

### B. Durum Geçiş Jacobian Matrisi ($\mathbf{F}_j = \frac{\partial f}{\partial \mathbf{x}}$):
Yukaridaki non-lineer denklemlerin her bir durum değişkenine ($p_x, p_y, \theta, v$) göre kısmi türevleri alınarak $4 \times 4$ boyutundaki Jacobian matrisi türetilir:

$$\mathbf{F}_j = \begin{bmatrix} 
\frac{\partial f_1}{\partial p_x} & \frac{\partial f_1}{\partial p_y} & \frac{\partial f_1}{\partial \theta} & \frac{\partial f_1}{\partial v} \\
\frac{\partial f_2}{\partial p_x} & \frac{\partial f_2}{\partial p_y} & \frac{\partial f_2}{\partial \theta} & \frac{\partial f_2}{\partial v} \\
\frac{\partial f_3}{\partial p_x} & \frac{\partial f_3}{\partial p_y} & \frac{\partial f_3}{\partial \theta} & \frac{\partial f_3}{\partial v} \\
\frac{\partial f_4}{\partial p_x} & \frac{\partial f_4}{\partial p_y} & \frac{\partial f_4}{\partial \theta} & \frac{\partial f_4}{\partial v}
\end{bmatrix} = \begin{bmatrix} 
1 & 0 & -v_k \sin(\theta_k) dt & \cos(\theta_k) dt \\ 
0 & 1 & v_k \cos(\theta_k) dt & \sin(\theta_k) dt \\ 
0 & 0 & 1 & 0 \\ 0 & 0 & 0 & 0 
\end{bmatrix}$$

> [!NOTE]
> 4. satırda $v_{k+1}$ doğrudan odometri/IMU hız girdisine ($v_{\text{meas}}$) eşitlendiği için bir önceki hız adımına ($v_k$) olan bağımlılık türevi sıfırdır ($\frac{\partial f_4}{\partial v} = 0$).

### C. Gözlem Modeli Jacobian Matrisi ($\mathbf{H}_j = \frac{\partial h}{\partial \mathbf{x}}$):
GPS yalnızca $X$ ve $Y$ konumlarını ölçtüğü için gözlem modeli doğrusaldır ($2 \times 4$ boyutunda):

$$\mathbf{H}_j = \begin{bmatrix} 1 & 0 & 0 & 0 \\ 0 & 1 & 0 & 0 \end{bmatrix}$$

---

## 3. Proje Mimarisi ve Modüler Yapı

Proje, **Object-Oriented Programming (OOP)** prensiplerine uygun olarak 4 temel modüle ayrılmıştır:

```text
├── ekf.py             # EKF Çekirdek Sınıfı (Predict, Update, Joseph Form, Jacobian hesapları)
├── data_loader.py     # Sanal Veri Üreteci (8-çizen) & Real Log Parse (KITTI / Pixhawk CSV + Geodetic->XY)
├── visualization.py   # Rota Analizi, %95 Güven Aralığı Varyans Elipsleri, Kümülatif RMSE Grafikleyicisi
├── main.py            # Ana Çalıştırıcı Script (CLI Argüman Yönetimi, Simülasyon Koşturucusu)
└── README.md          # Proje Dokümantasyonu ve Akademik Kılavuz
```

---

## 4. Kurulum ve Gereksinimler

Sistem **Python 3.9+** ile tam uyumludur. Gerekli kütüphaneleri yüklemek için:

```bash
pip install numpy scipy pandas matplotlib
```

---

## 5. Kullanım ve Çalıştırma Modları

Proje ana scripti olan `main.py`, terminal üzerinden `--mode` argümanı ile 3 farklı modda çalıştırılabilir.

### A. Sanal Veri Modu (Synthetic Figure-8)
Hiçbir harici dosya indirmeden, sistemin dahili matematiksel motoru ile 8 çizen (lemniscate) bir UGV rotası oluşturur ve üzerine sensör gürültüsü ekleyerek filtreyi test eder.

```bash
python main.py --mode synthetic
```

### B. ArduPilot / Pixhawk CSV Log Modu
Gerçek bir otonom aracın uçuş kontrolcüsünden alınan veya ArduPilot Mission Planner üzerinden dışa aktarılan CSV loglarını işler.  
*(Not: Eğer harici dosya yolu belirtilmezse sistem otomatik olarak `sample_pixhawk_log.csv` adlı gerçekçi bir test kütüğü üretip bunu okur.)*

```bash
python main.py --mode csv --filepath sample_pixhawk_log.csv
```

### C. KITTI Veri Seti Entegrasyonu (OXTS Formatı)
Otonom sürüş ve navigasyon alanında bir endüstri standardı olan **KITTI Vision Benchmark Suite** verilerini kullanmak için geliştirilmiştir.

#### KITTI Verisinin İndirilmesi ve Entegrasyonu:
1. [KITTI Resmi Web Sitesinden](https://www.cvlibs.net/datasets/kitti/eval_odometry.php) herhangi bir sürüş sekansının **synced OXTS** paketini indirin (Örn: `2011_09_26_drive_0001_sync`).
2. Klasörü zipten çıkartın. İçerisindeki `oxts/data/` klasöründe her zaman adımına ait `.txt` uzantılı log dosyaları bulunur.
3. Klasör yolunu `--filepath` parametresi ile simülasyona verin:

```bash
python main.py --mode kitti --filepath "/path/to/2011_09_26/2011_09_26_drive_0001_sync/oxts/data"
```

**Sistem Ne Yapar?**
* `DataLoader.load_kitti_oxts()` metodu her bir ASCII `.txt` dosyasını sırayla okur.
* Enlem (0. sütun) ve Boylam (1. sütun), referans başlangıç noktasına göre Dünya Yarıçapı ($R_{\text{Earth}} = 6378137\text{ m}$) baz alınarak **Equirectangular Kartezyen (X-Y Metre)** düzlemine dönüştürülür.
* 8. sütundaki ileri yönlü hız ($v_f$) ile 17. sütundaki Z ekseni dönüş hızı ($\omega_z$), IMU/Odometri kontrol girdisi ($\mathbf{u}_k$) olarak EKF'ye beslenir.

---

## 6. Çıktı Analizi, RMSE ve Varyans Elipsleri

Simülasyon tamamlandığında tüm analiz sonuçları otomatik olarak `results/` klasörüne yüksek çözünürlüklü `.png` grafikler halinde kaydedilir.

### Üretilen Grafikler:
1. **`ekf_trajectory_<mode>.png` (Rota ve Varyans Elipsleri Analizi):**
   - **Siyah Kesikli Çizgi:** Ground Truth (Gerçek rota).
   - **Kırmızı Noktalar:** Gürültülü ve dağılmış GPS ölçümleri ($z_k$).
   - **Mavi Kalın Çizgi:** EKF kestirim rotası ($\hat{\mathbf{x}}_{k|k}$).
   - **Mavi Elipsler:** Özdeğer ayrışımı (Eigenvalue decomposition) ile hesaplanan **%95 Güven Aralığı ($\chi^2 = 2.447$) Varyans Elipsleri**. Elipslerin yönü ve boyutu, hangi eksende ne kadar belirsizlik (kovaryans) olduğunu görselleştirir.

2. **`ekf_rmse_<mode>.png` (Kümülatif RMSE Hatası):**
   - Konum (X-Y öklid mesafesi), Yönelim açısı (Heading) ve Çizgisel hız üzerindeki anlık hatanın zamana bağlı sönümlemesi plot edilir. EKF'nin ham GPS hatasını ne oranda azalttığı açıkça görülür.

3. **`ekf_state_evolution_<mode>.png` (Durum Vektörü Takibi):**
   - $p_x, p_y, \theta, v$ değişkenlerinin her birinin ayrı ayrı gerçek vs tahmini zaman çizelgesini gösterir.

### Örnek Terminal Raporu Çıktısı:
```text
+--------------------------------------------------------------------+
|            EKF NAVİGASYON PERFORMANS VE HATA ANALİZİ               |
+--------------------------------------------------------------------+
|  Parametre                  |  Ortalama RMSE Hatası              |
+--------------------------------------------------------------------+
|  X Konum Hatası (Doğu)      |    0.3412 metre                    |
|  Y Konum Hatası (Kuzey)     |    0.3189 metre                    |
|  Top. Konum (Öklid) Hatası  |    0.4671 metre                    |
|  Yönelim (Heading/Yaw)      |    1.2450 derece                   |
|  Çizgisel Hız               |    0.0812 m/s                      |
+--------------------------------------------------------------------+
 [*] Tüm grafikler 'results/' klasörüne yüksek çözünürlükle kaydedildi.
```
