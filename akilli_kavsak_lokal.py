# ╔══════════════════════════════════════════════════════════════╗
# ║  🚦 Akıllı Kavşak Yoğunluk Analiz Sistemi — LOKAL SÜRÜM  ║
# ║  Google Drive for Desktop ile çalışır                      ║
# ╚══════════════════════════════════════════════════════════════╝

# ════════════════════════════════════════════════════════════════
# HÜCRE 1 — Kurulumlar
# ════════════════════════════════════════════════════════════════
import sys, io
if sys.platform.startswith('win'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', write_through=True)
import torch
print('✅ Kurulumlar tamamlandı')
print(f'   PyTorch : {torch.__version__}')
print(f'   GPU     : {torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU (GPU yok)"}')

# ════════════════════════════════════════════════════════════════
# HÜCRE 2 — Model Eğitimi
# ════════════════════════════════════════════════════════════════
import os, shutil

# ⚙️  LOKAL YOLLAR (Google Drive for Desktop)
DRIVE_PROJE  = r'G:\.shortcut-targets-by-id\1MYKKQIP6QXq8WuLlzoceT2Zs2WPNgEw8\AkilliKavsak'
EGITIM_ADI   = 'kavsak_model_v2'
MODEL_HEDEF  = os.path.join(DRIVE_PROJE, EGITIM_ADI, 'weights', 'best.pt')

if os.path.exists(MODEL_HEDEF) and os.path.getsize(MODEL_HEDEF) > 1_000_000:
    print(f'✅ Özel model zaten mevcut — eğitim atlanıyor.')
    print(f'   {MODEL_HEDEF} ({os.path.getsize(MODEL_HEDEF)/1024/1024:.1f} MB)')
else:
    print('🚀 Özel model eğitimi için veri seti indiriliyor ve eğitim başlıyor...')
    from roboflow import Roboflow
    rf = Roboflow(api_key="AwRU2LxlWA5mylsH4yij")
    project = rf.workspace("gizems-workspace").project("car-ly5l8")
    version = project.version(1)
    dataset = version.download("yolov8")
    yaml_path = f'{dataset.location}/data.yaml'
    
    # 🛠️ data.yaml yol hatalarını ve eksik validasyon/test klasörü sorununu otomatik düzelt
    import yaml
    with open(yaml_path, 'r') as f:
        yaml_data = yaml.safe_load(f)
    
    loc = dataset.location.replace('\\', '/')
    yaml_data['train'] = f"{loc}/train/images"
    
    if os.path.exists(os.path.join(dataset.location, 'valid')):
        yaml_data['val'] = f"{loc}/valid/images"
    else:
        yaml_data['val'] = f"{loc}/train/images"  # Eksikse train'i kullansın (hata önleme)
        
    if os.path.exists(os.path.join(dataset.location, 'test')):
        yaml_data['test'] = f"{loc}/test/images"
    else:
        yaml_data['test'] = f"{loc}/train/images"
        
    with open(yaml_path, 'w') as f:
        yaml.safe_dump(yaml_data, f)
        
    from ultralytics import YOLO
    m = YOLO('yolov8n.pt')
    m.train(
        data=yaml_path,
        epochs=10,
        imgsz=640,
        batch=16,
        plots=True,
        project=DRIVE_PROJE,
        name=EGITIM_ADI,
        exist_ok=True,
        device=0 if torch.cuda.is_available() else 'cpu'
    )
    print(f'✅ Eğitim tamamlandı! ({os.path.getsize(MODEL_HEDEF)/1024/1024:.1f} MB)')

# ════════════════════════════════════════════════════════════════
# HÜCRE 3 — Yol Ayarları (Drive Desktop)
# ════════════════════════════════════════════════════════════════
import os

# ⚙️  BURASI DEĞİŞTİRİLEBİLİR
PROJE_KLASORU = r"G:\Drive'ım\kavsak_projesi"
VIDEO_ADI     = '4K camera example for Traffic Monitoring Road.mp4'

# Yeni eğittiğiniz özel model yolu (HÜCRE 2'deki eğitim tamamlandığında burası otomatik olarak aktif olur):
MODEL_YOLU    = os.path.join(DRIVE_PROJE, EGITIM_ADI, 'weights', 'best.pt')

# Eğer henüz yeni eğitimi tamamlamadıysanız ve eski modeli test etmek isterseniz alttaki satırın başındaki '#' işaretini kaldırabilirsiniz:
# MODEL_YOLU    = r"G:\.shortcut-targets-by-id\1KYSlidfZDaBH0bYaxPqSwZahbih7WIQX\traffic_project\outputs\traffic_intersection_model2\weights\best.pt"

VIDEO_YOLU    = os.path.join(PROJE_KLASORU, VIDEO_ADI)
CIKTI_KLASORU = os.path.join(PROJE_KLASORU, 'outputs')
os.makedirs(CIKTI_KLASORU, exist_ok=True)

assert os.path.exists(MODEL_YOLU), f"❌ Özel model weights dosyası bulunamadı! Lütfen yolu kontrol edin veya Google Drive Desktop uygulamasının açık ve bağlı olduğundan emin olun: {MODEL_YOLU}"

print('✅ Yollar ayarlandı')
print(f'   Model : {MODEL_YOLU}')
print(f'          {"✅ bulundu" if os.path.exists(MODEL_YOLU) else "❌ bulunamadı"}')
print(f'   Video : {VIDEO_YOLU}')
print(f'          {"✅ bulundu" if os.path.exists(VIDEO_YOLU) else "❌ bulunamadı"}')

# ════════════════════════════════════════════════════════════════
# HÜCRE 4 — Konfigürasyon
# ════════════════════════════════════════════════════════════════
import numpy as np

AGIRLIKLAR = {
    'bicycle':    0.3,
    'bus':        3.0,
    'car':        1.0,
    'motorcycle': 0.5,
    'motorbike':  0.5,
    'truck':      2.5,
    'person':     0.2,
}

BOLGELER = [
    {
        'isim':     'Kuzey Kolu',
        'polygon':  np.array([[800,300],[1000,0],[1750,0],[1450,300]]),
        'kapasite': 8,
    },
    {
        'isim':     'Guney Kolu',
        'polygon':  np.array([[0,800],[800,800],[750,1080],[0,1080]]),
        'kapasite': 8,
    },
    {
        'isim':     'Dogu Kolu',
        'polygon':  np.array([[1300,900],[1500,500],[1920,500],[1920,1000]]),
        'kapasite': 8,
    },
    {
        'isim':     'Bati Kolu',
        'polygon':  np.array([[0,300],[500,300],[700,500],[0,700]]),
        'kapasite': 8,
    },
]

SINYAL_MIN_SURE  = 10
SINYAL_MAX_SURE  = 90
SINYAL_SARI_SURE = 3

CONFIDENCE_ESIGI = 0.18  # Araçları kaçırmamak için güven eşiği %18'e çekildi
MODEL_IMGSZ      = 960   # Uzaktaki küçük araçları net görmek için çözünürlük 960'a yükseltildi
CLAHE_AKTIF      = True
GOSTERIM_ARALIGI = 60
KARE_ATLAMA_ORANI = 3  # Her 3 karede bir model çalışacak (Performans için)

print('✅ Konfigürasyon yüklendi')
print(f'   {len(BOLGELER)} kavşak kolu | conf={CONFIDENCE_ESIGI} | CLAHE={CLAHE_AKTIF}')
print(f'   PCU Sınıfları: {list(AGIRLIKLAR.keys())}')

# ════════════════════════════════════════════════════════════════
# HÜCRE 5 — İnteraktif Koordinat Aracı
# ════════════════════════════════════════════════════════════════
import cv2
import numpy as np

kuzey = [[800, 300], [1000, 0], [1750, 0], [1450, 300]]
guney = [[0, 800], [800, 800], [750, 1080], [0, 1080]]
dogu  = [[1300, 900], [1500, 500], [1920, 500], [1920, 1000]]
bati  = [[0, 300], [500, 300], [700, 500], [0, 700]]

cap = cv2.VideoCapture(VIDEO_YOLU)
ret, ilk_kare = cap.read()
cap.release()

if not ret:
    print('❌ Video açılamadı. VIDEO_YOLU doğru mu?')
else:
    h, w = ilk_kare.shape[:2]
    print(f'Video boyutu: {w}x{h}')

    izgara = ilk_kare.copy()
    for x in range(0, w, 100):
        cv2.line(izgara, (x,0), (x,h), (255,255,0), 1)
        cv2.putText(izgara, str(x), (x+2,18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,255,0), 1)
    for y in range(0, h, 100):
        cv2.line(izgara, (0,y), (w,y), (0,255,255), 1)
        cv2.putText(izgara, str(y), (3,y+14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,255,255), 1)
    print('\n── ADIM 1: Izgara — koordinatları okuyun ──')
    cv2.imshow('Izgara', izgara)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    tanimlar = [
        (kuzey, (0,0,220),   'Kuzey'),
        (guney, (0,200,0),   'Guney'),
        (dogu,  (220,100,0), 'Dogu'),
        (bati,  (0,180,220), 'Bati'),
    ]
    onizleme = ilk_kare.copy()
    for pts, renk, isim in tanimlar:
        arr = np.array(pts)
        cv2.polylines(onizleme, [arr.reshape(-1,1,2)], True, renk, 2)
        merkez = arr.mean(axis=0).astype(int)
        cv2.putText(onizleme, isim, tuple(merkez),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, renk, 2)
        for p in arr:
            cv2.circle(onizleme, tuple(p), 5, renk, -1)
    print('\n── ADIM 2: Polygon önizleme ──')
    cv2.imshow('Polygon Onizleme', onizleme)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    print('\n── ADIM 3: BOLGELER listesi ──\n')
    print('BOLGELER = [')
    for pts, _, isim in tanimlar:
        print(f"    {{'isim': '{isim} Kolu', 'polygon': np.array({pts}), 'kapasite': 8}},")
    print(']')

# ════════════════════════════════════════════════════════════════
# HÜCRE 6 — Modüller
# ════════════════════════════════════════════════════════════════
import cv2, numpy as np, time
from collections import defaultdict

def adaptif_on_isleme(kare):
    if not CLAHE_AKTIF:
        return kare
    lab = cv2.cvtColor(kare, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l,a,b]), cv2.COLOR_LAB2BGR)

class BolgeIstatistik:
    def __init__(self, isim, kapasite):
        self.isim = isim
        self.kapasite = kapasite
        self.giris_zamani    = {}
        self.bekleme_gecmisi = []
        self.onceki_konum    = {}
        self.anlik_hizlar    = {}
        self.max_yogunluk    = 0.0
        self.toplam_gecen    = 0

    def guncelle(self, aktif_ids, merkezler, fps):
        simdi = time.time()
        aktif_set = set(aktif_ids)
        for tid in aktif_set:
            if tid not in self.giris_zamani:
                self.giris_zamani[tid] = simdi
                self.toplam_gecen += 1
        cikanlar = set(self.giris_zamani) - aktif_set
        for tid in cikanlar:
            self.bekleme_gecmisi.append(simdi - self.giris_zamani.pop(tid))
            self.onceki_konum.pop(tid, None)
            self.anlik_hizlar.pop(tid, None)
        for tid in aktif_set:
            if tid in merkezler:
                k = merkezler[tid]
                if tid in self.onceki_konum:
                    dx = k[0]-self.onceki_konum[tid][0]
                    dy = k[1]-self.onceki_konum[tid][1]
                    self.anlik_hizlar[tid] = np.sqrt(dx**2+dy**2)*fps
                self.onceki_konum[tid] = k
        dol = self.doluluk_orani(aktif_set)
        if dol > self.max_yogunluk:
            self.max_yogunluk = dol

    def doluluk_orani(self, aktif_set=None):
        if aktif_set is None: aktif_set = set(self.giris_zamani)
        return min(len(aktif_set)/max(self.kapasite,1), 1.0)

    def ortalama_bekleme(self):
        return float(np.mean(self.bekleme_gecmisi[-50:])) if self.bekleme_gecmisi else 0.0

    def ortalama_hiz(self):
        return float(np.mean(list(self.anlik_hizlar.values()))) if self.anlik_hizlar else 0.0

    def anlik_kuyruk(self):
        return len(self.giris_zamani)

def agirlikli_yogunluk_hesapla(sinif_idler, kapasite, model_sinif_isimleri):
    agirlikli = sum(AGIRLIKLAR.get(model_sinif_isimleri[int(s)].lower(), 1.0)
                    for s in sinif_idler)
    ham = len(sinif_idler)
    indeks = min(agirlikli / max(kapasite,1), 1.0)
    return agirlikli, ham, indeks

def yogunluk_seviyesi(idx):
    return 'DUSUK' if idx<0.33 else 'ORTA' if idx<0.66 else 'YUKSEK'

class AdaptifSinyalKontrol:
    def __init__(self, kol_sayisi):
        self.kayip_sure = SINYAL_SARI_SURE * kol_sayisi

    def hesapla(self, yogunluk_dict):
        toplam = sum(yogunluk_dict.values())
        n = len(yogunluk_dict)
        if toplam < 0.01:
            esit = max(SINYAL_MIN_SURE, SINYAL_MAX_SURE//n)
            return {k: esit for k in yogunluk_dict}, esit*n
        Y  = min(toplam/n, 0.9)
        C0 = max(60, min(180, int((1.5*self.kayip_sure+5)/(1-Y))))
        yesil_toplam = C0 - self.kayip_sure
        sureler = {}
        for isim, yog in yogunluk_dict.items():
            sure = int((yog/toplam)*yesil_toplam)
            sureler[isim] = max(SINYAL_MIN_SURE, min(SINYAL_MAX_SURE, sure))
        return sureler, C0

class PerformansOlcer:
    def __init__(self):
        self.fps_gecmisi = []
        self._t = time.time()

    def guncelle(self):
        simdi = time.time()
        fps = 1.0/max(simdi-self._t, 1e-9)
        self._t = simdi
        self.fps_gecmisi.append(fps)
        return fps

    def ort_fps(self):
        return float(np.mean(self.fps_gecmisi[-100:])) if self.fps_gecmisi else 0.0

RENKLER_BGR = [
    (50, 50,220),
    (50,200, 50),
    (220,100,50),
    (30,180,220),
]

def hud_ciz(kare, bolge_verileri, fps, kare_no, toplam_kare):
    overlay = kare.copy()
    panel_h = 32 + len(bolge_verileri)*22 + 8
    cv2.rectangle(overlay, (0,0), (510, panel_h), (0,0,0), -1)
    cv2.addWeighted(overlay, 0.55, kare, 0.45, 0, kare)
    cv2.putText(kare, f'Kare {kare_no}/{toplam_kare} | FPS: {fps:.1f}',
                (8,18), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200,200,200), 1)
    for i, v in enumerate(bolge_verileri):
        dol = v['doluluk']
        renk = (0,220,0) if dol<0.4 else (0,165,255) if dol<0.75 else (0,0,255)
        txt = (f"{v['isim']:<12}| Araç:{v['arac']:>2} "
               f"| Dol:{dol:>4.0%} "
               f"| Bkl:{v['bekleme']:>4.1f}s "
               f"| Ysl:{v['yesil_sure']:>3}s")
        cv2.putText(kare, txt, (8, 36+i*22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, renk, 1)
    return kare

def ilerleme_yazdir(kare_no, toplam, baslangic_t, ort_fps):
    gecen = time.time()-baslangic_t
    kalan = (toplam-kare_no)/max(ort_fps,1)
    print(f'\r  {kare_no/toplam*100:5.1f}% | {kare_no}/{toplam} kare '
          f'| FPS {ort_fps:.1f} | Geçen {gecen:.0f}s | Kalan ~{kalan:.0f}s',
          end='', flush=True)

print('✅ Tüm modüller yüklendi')

# ════════════════════════════════════════════════════════════════
# HÜCRE 7 — Hızlı Test (Tek Kare)
# ════════════════════════════════════════════════════════════════
import cv2, supervision as sv
from ultralytics import YOLO

model = YOLO(MODEL_YOLU)
sinif_isimleri = model.names
print(f'✅ Model yüklendi | Sınıflar: {sinif_isimleri}')

cap = cv2.VideoCapture(VIDEO_YOLU)
cap.set(cv2.CAP_PROP_POS_FRAMES, 100)
ret, test_kare = cap.read()
cap.release()

if ret:
    isle = adaptif_on_isleme(test_kare)
    results   = model.predict(source=isle, imgsz=MODEL_IMGSZ, conf=0.15, verbose=False)[0]
    tespitler = sv.Detections.from_ultralytics(results)
    print(f'Tespit sayısı (conf>0.15): {len(tespitler)}')
    for j in range(len(tespitler)):
        sid  = int(tespitler.class_id[j])
        conf = tespitler.confidence[j]
        print(f'  {sinif_isimleri[sid]:<12} conf={conf:.3f}')
    gorsel = sv.BoxAnnotator(thickness=2).annotate(
        scene=test_kare.copy(), detections=tespitler)
    for i, bolge in enumerate(BOLGELER):
        cv2.polylines(gorsel, [bolge['polygon'].reshape(-1,1,2)],
                      True, RENKLER_BGR[i%4], 2)
    cv2.imshow('Hizli Test', gorsel)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
else:
    print('❌ Kare alınamadı.')

# ════════════════════════════════════════════════════════════════
# HÜCRE 8 — Ana Analiz
# ════════════════════════════════════════════════════════════════
import cv2, supervision as sv, time, os
import numpy as np
from ultralytics import YOLO

if 'model' not in dir() or model is None:
    model = YOLO(MODEL_YOLU)
    sinif_isimleri = model.names
print(f'✅ Model hazır | Sınıflar: {sinif_isimleri}')

tracker = sv.ByteTrack(
    track_activation_threshold=0.25,
    lost_track_buffer=30,
    minimum_matching_threshold=0.8,
    frame_rate=30
)

zones = [
    sv.PolygonZone(
        polygon=b['polygon'],
        triggering_anchors=[sv.Position.BOTTOM_CENTER]
    ) for b in BOLGELER
]

zone_annotators = [
    sv.PolygonZoneAnnotator(
        zone=zones[i],
        color=sv.Color(
            r=RENKLER_BGR[i%4][2],
            g=RENKLER_BGR[i%4][1],
            b=RENKLER_BGR[i%4][0]
        ),
        thickness=2
    ) for i in range(len(BOLGELER))
]
box_annotator   = sv.BoxAnnotator(thickness=1)
label_annotator = sv.LabelAnnotator(text_scale=0.4, text_padding=2)

cap = cv2.VideoCapture(VIDEO_YOLU)
fps_video    = cap.get(cv2.CAP_PROP_FPS)
genislik     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
yukseklik    = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
toplam_kare  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
cikti_yolu   = os.path.join(CIKTI_KLASORU, 'analiz_sonucu.mp4')
out = cv2.VideoWriter(cikti_yolu, cv2.VideoWriter_fourcc(*'mp4v'),
                      fps_video, (genislik, yukseklik))
print(f'📹 {genislik}x{yukseklik} @ {fps_video:.1f}fps | {toplam_kare} kare')
print(f'   Çıktı: {cikti_yolu}\n')

bolge_istatistikleri = [BolgeIstatistik(b['isim'], b['kapasite']) for b in BOLGELER]
sinyal_kontrol = AdaptifSinyalKontrol(len(BOLGELER))
performans     = PerformansOlcer()
benzersiz_ids  = set()
baslangic_t    = time.time()
kare_no        = 0
sureler        = {b['isim']: 30 for b in BOLGELER}
dongu          = 120
tespitler      = sv.Detections.empty()
bolge_verileri = []
yogunluk_dict  = {b['isim']: 0.0 for b in BOLGELER}

# ─── ANA DÖNGÜ ───────────────────────────────────────────────
while cap.isOpened():
    ret, kare = cap.read()
    if not ret:
        break
    kare_no += 1

    # Sadece ilk karede ve KARE_ATLAMA_ORANI katlarında YOLO modelini çalıştır
    if kare_no == 1 or (kare_no % KARE_ATLAMA_ORANI == 0):
        isle_kare = adaptif_on_isleme(kare)

        results   = model.predict(
            source=isle_kare, imgsz=MODEL_IMGSZ,
            conf=CONFIDENCE_ESIGI, verbose=False)[0]
        tespitler = sv.Detections.from_ultralytics(results)

        tespitler = tracker.update_with_detections(tespitler)
        if tespitler.tracker_id is not None:
            benzersiz_ids.update(tespitler.tracker_id.tolist())

        merkezler = {}
        if tespitler.tracker_id is not None and len(tespitler) > 0:
            for j, tid in enumerate(tespitler.tracker_id):
                x1,y1,x2,y2 = tespitler.xyxy[j]
                merkezler[tid] = ((x1+x2)/2, y2)

        yogunluk_dict  = {}
        bolge_verileri = []
        for i, (bolge, zone, istat) in enumerate(
                zip(BOLGELER, zones, bolge_istatistikleri)):
            zone_maskesi = zone.trigger(detections=tespitler)
            aktif_ids  = tespitler.tracker_id[zone_maskesi].tolist() \
                         if tespitler.tracker_id is not None else []
            sinif_idler = tespitler.class_id[zone_maskesi].tolist() \
                         if tespitler.class_id is not None else []
            _, ham, yog_idx = agirlikli_yogunluk_hesapla(
                sinif_idler, bolge['kapasite'], sinif_isimleri)
            istat.guncelle(aktif_ids, merkezler, fps_video)
            yogunluk_dict[bolge['isim']] = yog_idx
            bolge_verileri.append({
                'isim':      bolge['isim'],
                'arac':      ham,
                'doluluk':   yog_idx,
                'bekleme':   istat.ortalama_bekleme(),
                'hiz':       istat.ortalama_hiz(),
                'yesil_sure': sureler.get(bolge['isim'], 30),
            })

    if kare_no % 30 == 0:
        sureler, dongu = sinyal_kontrol.hesapla(yogunluk_dict)

    gorsel = kare.copy()
    for za in zone_annotators:
        gorsel = za.annotate(scene=gorsel)
    if len(tespitler) > 0:
        etiketler = [
            f'#{tespitler.tracker_id[j] if tespitler.tracker_id is not None else ""} '
            f'{sinif_isimleri[int(tespitler.class_id[j])]} '
            f'{tespitler.confidence[j]:.2f}'
            for j in range(len(tespitler))
        ]
        gorsel = box_annotator.annotate(scene=gorsel, detections=tespitler)
        gorsel = label_annotator.annotate(scene=gorsel, detections=tespitler, labels=etiketler)
    fps_anlik = performans.guncelle()
    gorsel = hud_ciz(gorsel, bolge_verileri, fps_anlik, kare_no, toplam_kare)
    out.write(gorsel)

    if kare_no % GOSTERIM_ARALIGI == 0:
        ilerleme_yazdir(kare_no, toplam_kare, baslangic_t, performans.ort_fps())

cap.release()
out.release()
cv2.destroyAllWindows()
print(f'\n\n✅ Video kaydedildi: {cikti_yolu}')

# ════════════════════════════════════════════════════════════════
# HÜCRE 9 — Rapor
# ════════════════════════════════════════════════════════════════
print('\n' + '='*60)
print('       AKILLI KAVŞAK ANALİZ RAPORU')
print('='*60)
print(f'  Video            : {VIDEO_ADI}')
print(f'  İşlenen Kare     : {kare_no}')
print(f'  Ortalama FPS     : {performans.ort_fps():.1f}')
print(f'  Benzersiz Araç   : {len(benzersiz_ids)}')
print(f'  CLAHE            : {"Aktif" if CLAHE_AKTIF else "Pasif"}')
print(f'  Confidence       : {CONFIDENCE_ESIGI}')
print(f'  Webster Döngüsü  : {dongu}s')
print()
print(f'  {"Kol":<14} {"Maks Dol":>9} {"Ort Bkl":>9} {"Ort Hız":>10} {"Toplam":>8} {"Yeşil":>7}')
print(f'  {"-"*62}')
for bolge, istat in zip(BOLGELER, bolge_istatistikleri):
    print(f'  {bolge["isim"]:<14}'
          f' {istat.max_yogunluk:>8.0%}'
          f' {istat.ortalama_bekleme():>8.1f}s'
          f' {istat.ortalama_hiz():>8.0f}px/s'
          f' {istat.toplam_gecen:>7} araç'
          f' {sureler.get(bolge["isim"],0):>6}s')
print('='*60)
