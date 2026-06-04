import streamlit as st
import cv2
import numpy as np
import os
import time
import datetime
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image
from streamlit_drawable_canvas import st_canvas
import supervision as sv
from ultralytics import YOLO

# 🎨 Streamlit Sayfa Yapılandırması ve Premium Tema CSS
st.set_page_config(
    page_title="Akıllı Kavşak & Yeşil Enerji Yönetim Paneli",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Dark Glassmorphism ve Modern Şehir Teması Tasarımı
st.markdown("""
<style>
    .reportview-container {
        background: #0f1116;
    }
    .stMetric {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.08);
        padding: 15px;
        border-radius: 12px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.2);
        backdrop-filter: blur(10px);
    }
    .stMetric:hover {
        border-color: #00ffcc;
        box-shadow: 0 4px 25px rgba(0, 255, 204, 0.15);
        transition: all 0.3s ease;
    }
    h1, h2, h3 {
        color: #00ffcc !important;
        font-family: 'Outfit', sans-serif;
    }
    .stButton>button {
        background: linear-gradient(135deg, #00ffcc 0%, #0099ff 100%) !important;
        color: #0f1116 !important;
        font-weight: bold !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 10px 24px !important;
        box-shadow: 0 4px 15px rgba(0, 255, 204, 0.3) !important;
        transition: all 0.3s ease !important;
    }
    .stButton>button:hover {
        transform: scale(1.02) !important;
        box-shadow: 0 4px 25px rgba(0, 255, 204, 0.5) !important;
    }
</style>
""", unsafe_allow_html=True)

# 🚦 Sabit Değerler ve Yardımcı Sınıflar
AGIRLIKLAR = {
    'bicycle':    0.3,
    'bus':        3.0,
    'car':        1.0,
    'motorcycle': 0.5,
    'motorbike':  0.5,
    'truck':      2.5,
    'person':     0.2,
}

CO2_COEFFICIENTS = {
    'car': 1.7,          # g/s (Binek araçlar rölantide saniyede ortalama 1.7g CO2 üretir)
    'bus': 4.5,          # g/s
    'truck': 5.5,        # g/s
    'motorcycle': 0.8,   # g/s
    'motorbike': 0.8,
    'default': 1.5
}

RENKLER_BGR = [
    (50, 50, 220),  # Kırmızı (Kuzey)
    (50, 200, 50),  # Yeşil (Güney)
    (220, 100, 50), # Mavi (Doğu)
    (30, 180, 220), # Sarı (Batı)
]

RENKLER_HEX = [
    "#FF3333",  # Kuzey
    "#33CC33",  # Güney
    "#3366FF",  # Doğu
    "#FFCC33",  # Batı
]
def is_detection_inside_polygon(bbox, polygon, threshold=0.30):
    """
    Bir araç kutusunun (bounding box) yüzde kaçının poligon içinde olduğunu kontrol eder.
    """
    x1, y1, x2, y2 = bbox
    # 5x5 grid (25 örnekleme noktası)
    xs = np.linspace(x1, x2, 5)
    ys = np.linspace(y1, y2, 5)
    
    inside_count = 0
    total_points = len(xs) * len(ys)
    
    poly_float = polygon.astype(np.float32)
    for x in xs:
        for y in ys:
            if cv2.pointPolygonTest(poly_float, (float(x), float(y)), False) >= 0:
                inside_count += 1
                
    return (inside_count / total_points) >= threshold

def custom_zone_trigger(zone, detections, threshold=0.30):
    """
    Supervision PolygonZone için kesişim oranı tabanlı özel tetikleme maskesi üretir.
    """
    if len(detections) == 0:
        return np.array([], dtype=bool)
    
    mask = []
    for bbox in detections.xyxy:
        inside = is_detection_inside_polygon(bbox, zone.polygon, threshold)
        mask.append(inside)
        
    return np.array(mask, dtype=bool)

def get_sumo_tl_state(aktif_kol, faz_durumu):
    # SUMO center tl has 20 links:
    # 0-4 Kuzey, 5-9 Dogu, 10-14 Guney, 15-19 Bati
    kuzey_state = "rrrrr"
    dogu_state = "rrrrr"
    guney_state = "rrrrr"
    bati_state = "rrrrr"
    
    if faz_durumu == "YESIL":
        state_char = "GGGgg"
    elif faz_durumu == "SARI":
        state_char = "yyyyy"
    else:
        state_char = "rrrrr"
        
    if aktif_kol:
        name = aktif_kol.lower()
        if "kuzey" in name:
            kuzey_state = state_char
        elif "dogu" in name:
            dogu_state = state_char
        elif "guney" in name:
            guney_state = state_char
        elif "bati" in name:
            bati_state = state_char
            
    return kuzey_state + dogu_state + guney_state + bati_state

def hesapla_los(bekleme_suresi):
    """
    Highway Capacity Manual (HCM) standartlarına göre Kavşak Hizmet Seviyesini (Level of Service) hesaplar.
    """
    if bekleme_suresi < 10.0:
        return "A (Çok İyi)"
    elif bekleme_suresi < 20.0:
        return "B (İyi)"
    elif bekleme_suresi < 35.0:
        return "C (Kabul Edilebilir)"
    elif bekleme_suresi < 55.0:
        return "D (Yoğun)"
    elif bekleme_suresi < 80.0:
        return "E (Aşırı Yoğun)"
    else:
        return "F (Tıkanıklık)"

def ciz_sumo_sema(bolge_verileri, aktif_kol, kalan_sn, faz_durumu, analiz_modu):
    """
    SUMO-style 2D traffic junction schematic simulation HTML builder.
    """
    # Directions positions mapping
    directions = {
        "kuzey": {"css": "kol-kuzey", "light_css": "isik-kirmizi", "label": "Kuzey", "arac": 0, "wait": 0.0, "los": "A"},
        "guney": {"css": "kol-guney", "light_css": "isik-kirmizi", "label": "Güney", "arac": 0, "wait": 0.0, "los": "A"},
        "dogu":  {"css": "kol-dogu",  "light_css": "isik-kirmizi", "label": "Doğu",  "arac": 0, "wait": 0.0, "los": "A"},
        "bati":  {"css": "kol-bati",  "light_css": "isik-kirmizi", "label": "Batı",  "arac": 0, "wait": 0.0, "los": "A"}
    }
    
    # Fill in current values
    for idx, v in enumerate(bolge_verileri):
        isim_temiz = v['isim'].lower().replace('ı', 'i').replace('ğ', 'g').replace('ü', 'u').replace('ş', 's').replace('ö', 'o').replace('ç', 'c')
        # Check if mapped to any direction
        mapped_key = None
        for k in directions.keys():
            if k in isim_temiz:
                mapped_key = k
                break
        
        # If not mapped, assign dynamically
        if not mapped_key:
            for k in directions.keys():
                if directions[k]["label"] == k.capitalize() and not any(v['isim'] in x.values() for x in directions.values()):
                    mapped_key = k
                    break
        
        if mapped_key:
            directions[mapped_key]["label"] = v['isim']
            directions[mapped_key]["arac"] = v['arac']
            directions[mapped_key]["wait"] = 45.0 if analiz_modu == "Baseline (Mevcut Durum)" else v['bekleme']
            directions[mapped_key]["los"] = hesapla_los(directions[mapped_key]["wait"]).split()[0]
            
            # Set traffic light status
            if v['isim'] == aktif_kol:
                if faz_durumu == "SARI":
                    directions[mapped_key]["light_css"] = "isik-sari"
                elif faz_durumu == "TUMU_KIRMIZI":
                    directions[mapped_key]["light_css"] = "isik-kirmizi"
                else:
                    directions[mapped_key]["light_css"] = "isik-yesil"
            else:
                directions[mapped_key]["light_css"] = "isik-kirmizi"

    html_content = f"""<div class="kavsak-container">
<div class="kavsak-yol yol-dikey"></div>
<div class="kavsak-yol yol-yatay"></div>
<div class="kavsak-orta">
{aktif_kol if aktif_kol else "KAVSAK"}<br>
{kalan_sn}s
</div>"""
    
    for k, d in directions.items():
        html_content += f"""<div class="kol-kutu {d['css']}">
<div class="isik {d['light_css']}"></div>
<div class="kol-isim">{d['label']}</div>
<div class="kol-detay">{d['arac']} Araç</div>
<div class="kol-detay">{d['wait']:.1f}s | LOS {d['los']}</div>
</div>"""
        
    html_content += "</div>"
    
    # CSS Styles embedded inside a single block
    full_html = f"""<style>
body {{
    background: transparent;
    margin: 0;
    padding: 0;
}}
.kavsak-container {{
    position: relative;
    width: 290px;
    height: 290px;
    background: #11151c;
    border: 2px solid #2e3846;
    border-radius: 12px;
    margin: 0 auto;
    font-family: system-ui, -apple-system, sans-serif;
    color: white;
    overflow: hidden;
}}
.kavsak-yol {{
    position: absolute;
    background: #1f2733;
}}
.yol-dikey {{
    left: 115px;
    width: 60px;
    height: 290px;
    border-left: 2px dashed #4e5d73;
    border-right: 2px dashed #4e5d73;
}}
.yol-yatay {{
    top: 115px;
    width: 290px;
    height: 60px;
    border-top: 2px dashed #4e5d73;
    border-bottom: 2px dashed #4e5d73;
}}
.kavsak-orta {{
    position: absolute;
    left: 112px;
    top: 112px;
    width: 66px;
    height: 66px;
    background: #2a3547;
    border: 2px solid #00ffcc;
    border-radius: 8px;
    z-index: 10;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    font-size: 10px;
    font-weight: bold;
    color: #00ffcc;
    text-align: center;
}}
.kol-kutu {{
    position: absolute;
    z-index: 20;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    background: rgba(15, 17, 22, 0.85);
    border: 1px solid #2e3846;
    border-radius: 6px;
    padding: 4px;
    font-size: 9px;
    width: 80px;
    text-align: center;
}}
.kol-kuzey {{ top: 10px; left: 105px; }}
.kol-guney {{ bottom: 10px; left: 105px; }}
.kol-dogu  {{ right: 10px; top: 105px; }}
.kol-bati  {{ left: 10px; top: 105px; }}

.isik {{
    width: 12px;
    height: 12px;
    border-radius: 50%;
    margin-bottom: 4px;
    display: inline-block;
}}
.isik-yesil {{
    background-color: #00ff66;
    box-shadow: 0 0 10px #00ff66;
}}
.isik-sari {{
    background-color: #ffcc00;
    box-shadow: 0 0 10px #ffcc00;
}}
.isik-kirmizi {{
    background-color: #ff3333;
    box-shadow: 0 0 10px #ff3333;
}}
.kol-isim {{
    font-weight: bold;
    color: #ffffff;
    margin-bottom: 2px;
    text-transform: uppercase;
    font-size: 8px;
}}
.kol-detay {{
    color: #a0aec0;
    font-size: 8px;
    line-height: 1.1;
}}
</style>
{html_content}"""
    return full_html


def ciz_sumo_opencv_gui(w, h, bolge_verileri, aktif_kol, faz_durumu, kalan_sn, sanal_zaman):
    import cv2
    import numpy as np
    import streamlit as st
    
    # 1. Background (Çok koyu gri)
    canvas = np.ones((h, w, 3), dtype=np.uint8) * 15
    
    cx, cy = w // 2, h // 2
    road_half = 45  # yol yarı genişliği
    car_w, car_h = 18, 28  # araç kutusu boyutları
    
    # Roads (Koyu asfalt rengi)
    cv2.rectangle(canvas, (cx - road_half, 0), (cx + road_half, h), (43, 46, 48), -1)
    cv2.rectangle(canvas, (0, cy - road_half), (w, cy + road_half), (43, 46, 48), -1)
    
    # Lane divider lines (Kesikli gri ve düz beyaz çizgiler)
    for y in range(0, h, 20):
        if y % 40 < 20:
            cv2.line(canvas, (cx, y), (cx, y + 20), (200, 200, 200), 1)
    cv2.line(canvas, (cx - road_half, 0), (cx - road_half, h), (255, 255, 255), 2)
    cv2.line(canvas, (cx + road_half, 0), (cx + road_half, h), (255, 255, 255), 2)
            
    for x in range(0, w, 20):
        if x % 40 < 20:
            cv2.line(canvas, (x, cy), (x + 20, cy), (200, 200, 200), 1)
    cv2.line(canvas, (0, cy - road_half), (w, cy - road_half), (255, 255, 255), 2)
    cv2.line(canvas, (0, cy + road_half), (w, cy + road_half), (255, 255, 255), 2)

    # Stop lines (Düz beyaz çizgi)
    cv2.line(canvas, (cx - road_half, cy - road_half), (cx, cy - road_half), (255, 255, 255), 3)
    cv2.line(canvas, (cx, cy + road_half), (cx + road_half, cy + road_half), (255, 255, 255), 3)
    cv2.line(canvas, (cx - road_half, cy), (cx - road_half, cy + road_half), (255, 255, 255), 3)
    cv2.line(canvas, (cx + road_half, cy - road_half), (cx + road_half, cy), (255, 255, 255), 3)
    
    # 2. Get light states and vehicle counts from real detection data
    directions_info = {
        "kuzey": {"state": "KIRMIZI", "arac": 0},
        "guney": {"state": "KIRMIZI", "arac": 0},
        "dogu":  {"state": "KIRMIZI", "arac": 0},
        "bati":  {"state": "KIRMIZI", "arac": 0}
    }
    
    for v in bolge_verileri:
        isim_temiz = v['isim'].lower().replace('ı', 'i').replace('ğ', 'g').replace('ü', 'u').replace('ş', 's').replace('ö', 'o').replace('ç', 'c')
        matched_key = None
        for k in directions_info.keys():
            if k in isim_temiz:
                matched_key = k
                break
        
        if matched_key:
            directions_info[matched_key]["arac"] = v['arac']
            if v['isim'] == aktif_kol:
                if faz_durumu == "SARI":
                    directions_info[matched_key]["state"] = "SARI"
                elif faz_durumu == "TUMU_KIRMIZI":
                    directions_info[matched_key]["state"] = "KIRMIZI"
                else:
                    directions_info[matched_key]["state"] = "YESIL"
            else:
                directions_info[matched_key]["state"] = "KIRMIZI"
                
    # 3. Draw Traffic Lights (Işıklar)
    colors_light = {
        "KIRMIZI": (50, 50, 255),
        "SARI": (50, 255, 255),
        "YESIL": (50, 255, 50)
    }
    
    col_n = colors_light[directions_info["kuzey"]["state"]]
    cv2.circle(canvas, (cx - 55, cy - 55), 10, col_n, -1)
    cv2.circle(canvas, (cx - 55, cy - 55), 10, (200, 200, 200), 2)
    
    col_s = colors_light[directions_info["guney"]["state"]]
    cv2.circle(canvas, (cx + 55, cy + 55), 10, col_s, -1)
    cv2.circle(canvas, (cx + 55, cy + 55), 10, (200, 200, 200), 2)
    
    col_e = colors_light[directions_info["dogu"]["state"]]
    cv2.circle(canvas, (cx + 55, cy - 55), 10, col_e, -1)
    cv2.circle(canvas, (cx + 55, cy - 55), 10, (200, 200, 200), 2)
    
    col_w = colors_light[directions_info["bati"]["state"]]
    cv2.circle(canvas, (cx - 55, cy + 55), 10, col_w, -1)
    cv2.circle(canvas, (cx - 55, cy + 55), 10, (200, 200, 200), 2)

    # 4. Stateful Vehicle Simulation & Updates
    if "last_sanal_zaman" not in st.session_state or sanal_zaman < st.session_state.last_sanal_zaman:
        st.session_state.sim_vehicles = { "kuzey": [], "guney": [], "dogu": [], "bati": [] }
        st.session_state.last_sanal_zaman = sanal_zaman
        dt = 0.033
    else:
        dt = max(0.001, sanal_zaman - st.session_state.last_sanal_zaman)
        st.session_state.last_sanal_zaman = sanal_zaman
        
    sim_vehicles = st.session_state.sim_vehicles
    car_colors = [
        (255, 100, 100), (100, 255, 100), (100, 100, 255),
        (255, 255, 100), (100, 255, 255), (255, 100, 255)
    ]
    
    LANE_CONFIGS = {
        "kuzey": {
            "dir": 1,
            "stop_line": cy - road_half, # 195
            "exit_pos": h,
            "lane_x": cx - 20,
            "lane_y": None,
            "rot": False
        },
        "guney": {
            "dir": -1,
            "stop_line": cy + road_half, # 285
            "exit_pos": 0,
            "lane_x": cx + 20,
            "lane_y": None,
            "rot": False
        },
        "dogu": {
            "dir": -1,
            "stop_line": cx + road_half, # 365
            "exit_pos": 0,
            "lane_x": None,
            "lane_y": cy - 20,
            "rot": True
        },
        "bati": {
            "dir": 1,
            "stop_line": cx - road_half, # 275
            "exit_pos": w,
            "lane_x": None,
            "lane_y": cy + 20,
            "rot": True
        }
    }
    
    for lane_name, cfg in LANE_CONFIGS.items():
        direction = cfg["dir"]
        stop_line = cfg["stop_line"]
        exit_pos = cfg["exit_pos"]
        
        n_arac = directions_info[lane_name]["arac"]
        light_state = directions_info[lane_name]["state"]
        
        # 1. Update positions of existing vehicles
        vehicles = sim_vehicles[lane_name]
        
        # Sort from front to back
        if direction == 1:
            vehicles.sort(key=lambda v: v['pos'], reverse=True)
        else:
            vehicles.sort(key=lambda v: v['pos'], reverse=False)
            
        for i, v in enumerate(vehicles):
            target_speed = 120.0  # px/s
            
            # Stop line check
            if not v['crossed']:
                has_crossed = (v['pos'] >= stop_line) if direction == 1 else (v['pos'] <= stop_line)
                if has_crossed:
                    v['crossed'] = True
                else:
                    if light_state in ["KIRMIZI", "SARI"]:
                        dist_to_stop = (stop_line - v['pos']) * direction
                        if dist_to_stop < 15.0:
                            target_speed = 0.0
                        elif dist_to_stop < 50.0:
                            target_speed = 120.0 * (dist_to_stop / 50.0)
                            
            # Collision check with front vehicle
            front_v = vehicles[i-1] if i > 0 else None
            if front_v:
                dist_to_front = (front_v['pos'] - v['pos']) * direction
                if dist_to_front < 40.0:
                    if dist_to_front < 25.0:
                        target_speed = 0.0
                    else:
                        target_speed = min(target_speed, front_v['speed'] * 0.8)
                        
            # Accel/Decel
            accel = 240.0  # px/s^2
            if v['speed'] < target_speed:
                v['speed'] = min(target_speed, v['speed'] + accel * dt)
            elif v['speed'] > target_speed:
                v['speed'] = max(target_speed, v['speed'] - accel * dt)
                
            # Update position
            v['pos'] += v['speed'] * direction * dt
            
        # Remove exited vehicles
        active_vehicles = []
        for v in vehicles:
            exited = False
            if direction == 1 and v['pos'] >= exit_pos:
                exited = True
            elif direction == -1 and v['pos'] <= exit_pos:
                exited = True
            if not exited:
                active_vehicles.append(v)
        vehicles = active_vehicles
        sim_vehicles[lane_name] = vehicles
        
        # 2. Sync queue length with n_arac
        queue_vehicles = [v for v in vehicles if not v['crossed']]
        if direction == 1:
            queue_vehicles.sort(key=lambda v: v['pos'], reverse=True)
        else:
            queue_vehicles.sort(key=lambda v: v['pos'], reverse=False)
            
        # Spawn if needed
        while len(queue_vehicles) < n_arac:
            if len(queue_vehicles) == 0:
                spawn_p = stop_line - 25 * direction
            else:
                spawn_p = queue_vehicles[-1]['pos'] - 38 * direction
                
            new_v = {
                'pos': float(spawn_p),
                'speed': 0.0,
                'color': car_colors[len(vehicles) % len(car_colors)],
                'crossed': False
            }
            vehicles.append(new_v)
            queue_vehicles.append(new_v)
            
        # Remove if too many
        while len(queue_vehicles) > n_arac:
            to_remove = queue_vehicles.pop()
            if to_remove in vehicles:
                vehicles.remove(to_remove)
                
        # 3. Draw vehicles
        for v in vehicles:
            color = v['color']
            if not cfg["rot"]:
                x_pos = cfg["lane_x"]
                y_pos = int(v['pos'])
                w_rect = car_w
                h_rect = car_h
            else:
                x_pos = int(v['pos'])
                y_pos = cfg["lane_y"]
                w_rect = car_h
                h_rect = car_w
                
            if 0 < x_pos < w and 0 < y_pos < h:
                cv2.rectangle(canvas, (x_pos - w_rect//2, y_pos - h_rect//2), (x_pos + w_rect//2, y_pos + h_rect//2), color, -1)
                cv2.rectangle(canvas, (x_pos - w_rect//2, y_pos - h_rect//2), (x_pos + w_rect//2, y_pos + h_rect//2), (255, 255, 255), 1)

        # Draw vehicle count text
        if n_arac > 0:
            if lane_name == "kuzey":
                cv2.putText(canvas, f"{n_arac}", (cx - 40, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            elif lane_name == "guney":
                cv2.putText(canvas, f"{n_arac}", (cx + 10, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            elif lane_name == "dogu":
                cv2.putText(canvas, f"{n_arac}", (w - 30, cy - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            elif lane_name == "bati":
                cv2.putText(canvas, f"{n_arac}", (8, cy + 38), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    # 5. Center Hub — aktif faz bilgisi
    cv2.rectangle(canvas, (cx - 75, cy - 20), (cx + 75, cy + 20), (26, 32, 44), -1)
    cv2.rectangle(canvas, (cx - 75, cy - 20), (cx + 75, cy + 20), (0, 255, 200), 2)
    txt_lbl = f"{aktif_kol if aktif_kol else 'KAVSAK'}"
    # OpenCV putText Turkish character mapping to avoid ?? rendering
    tr_map = str.maketrans("ğĞıİöÖüÜşŞçÇ", "gGiIoOuUsScC")
    txt_lbl = txt_lbl.translate(tr_map)
    cv2.putText(canvas, txt_lbl, (cx - 70, cy - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 200), 1)
    txt_time = f"Kalan: {kalan_sn}s"
    cv2.putText(canvas, txt_time, (cx - 40, cy + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

    return canvas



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

    def guncelle(self, aktif_ids, merkezler, sanal_zaman, delta_t):
        aktif_set = set(aktif_ids)
        for tid in aktif_set:
            if tid not in self.giris_zamani:
                self.giris_zamani[tid] = sanal_zaman
                self.toplam_gecen += 1
        cikanlar = set(self.giris_zamani) - aktif_set
        for tid in cikanlar:
            self.bekleme_gecmisi.append(sanal_zaman - self.giris_zamani.pop(tid))
            self.onceki_konum.pop(tid, None)
            self.anlik_hizlar.pop(tid, None)
        for tid in aktif_set:
            if tid in merkezler:
                k = merkezler[tid]
                if tid in self.onceki_konum:
                    dx = k[0]-self.onceki_konum[tid][0]
                    dy = k[1]-self.onceki_konum[tid][1]
                    self.anlik_hizlar[tid] = np.sqrt(dx**2+dy**2) / max(delta_t, 1e-9)
                self.onceki_konum[tid] = k
        dol = self.doluluk_orani(aktif_set)
        if dol > self.max_yogunluk:
            self.max_yogunluk = dol

    def doluluk_orani(self, aktif_set=None):
        if aktif_set is None: aktif_set = set(self.giris_zamani)
        return min(len(aktif_set)/max(self.kapasite,1), 1.0)

    def ortalama_bekleme(self, sanal_zaman=0.0):
        toplam_sure = 0.0
        sayi = 0
        # Aktif bekleyenler
        for tid, giris in self.giris_zamani.items():
            toplam_sure += (sanal_zaman - giris)
            sayi += 1
        # Geçmiş bekleme verileri
        for t in self.bekleme_gecmisi[-50:]:
            toplam_sure += t
            sayi += 1
        return float(toplam_sure / max(sayi, 1))

    def ortalama_hiz(self):
        return float(np.mean(list(self.anlik_hizlar.values()))) if self.anlik_hizlar else 0.0

    def anlik_kuyruk(self):
        return len(self.giris_zamani)

class AdaptifSinyalKontrol:
    def __init__(self, kol_isimleri):
        self.kol_isimleri = kol_isimleri
        self.aktif_kol = None
        self.aktif_idx = 0
        self.faz_durumu = "YESIL"  # "YESIL", "SARI", "TUMU_KIRMIZI"
        self.faz_baslangic_zamani = 0.0
        self.sari_sure = 2.0     # Sarı ışık süresi (saniye) — TraCI'ye de iletilir
        self.all_red_sure = 1.0  # Tam kırmızı güvenlik fazı (saniye)
        self.min_yesil_sure = 7.0
        self.max_yesil_sure = 25.0
        self.erken_kesme_esigi = 0.15  # Başka kol bu kadar daha yoğunsa erken kes
        self.yesil_sureler = {}
        self.cycle_c0 = 60.0

    def max_pressure_hesapla(self, yogunluk_dict):
        """
        Sadeleştirilmiş Max-Pressure (Basınç Tabanlı) Kontrol Formülü.
        
        Kavşağın çift yönlü geometrisi nedeniyle çıkış şeritleri giriş
        kuyruklarından fiziksel olarak ayrıdır. Bu nedenle Queue_out,i ≈ 0
        varsayımı yapılmış, Max-Pressure formülü:
            Pressure_i = Queue_in,i
        olarak sadeleştirilmiştir.
        
        Yeşil süre, baskı değeriyle doğru orantılı hesaplanır:
            g_i = t_min + (t_max - t_min) * Pressure_i
        """
        n = len(self.kol_isimleri)
        if n == 0:
            return {}, 60.0

        # Pressure_i = Queue_in,i (doluluk oranı, 0.0 - 1.0 arası)
        pressures = {k: max(0.0, yogunluk_dict.get(k, 0.0)) for k in self.kol_isimleri}

        # Yeşil süreleri baskıyla orantılı hesapla
        sureler = {}
        for k in self.kol_isimleri:
            p = pressures[k]
            # g_i = t_min + (t_max - t_min) * Pressure_i
            sureler[k] = self.min_yesil_sure + (self.max_yesil_sure - self.min_yesil_sure) * p

        # Döngü süresi = tüm yeşillerin + geçiş sürelerinin toplamı
        kayip_sure = (self.sari_sure + self.all_red_sure) * n
        C0 = sum(sureler.values()) + kayip_sure

        return sureler, C0

    def webster_hesapla(self, yogunluk_dict):
        """
        [LEGACY] Webster Optimal Döngü Süresi hesaplama metodu.
        Bu metot artık aktif olarak çağrılmamaktadır; kontrol mantığı
        max_pressure_hesapla() tarafından sağlanmaktadır.
        Referans ve kıyaslama amacıyla korunmuştur.
        """
        n = len(self.kol_isimleri)
        if n == 0:
            return {}, 60.0
        
        kayip_sure = (self.sari_sure + self.all_red_sure) * n
        densities = {k: max(0.0, yogunluk_dict.get(k, 0.0)) for k in self.kol_isimleri}
        toplam_yogunluk = sum(densities.values())
        
        if toplam_yogunluk < 0.01:
            esit_yesil = max(self.min_yesil_sure, self.max_yesil_sure // n)
            return {k: esit_yesil for k in self.kol_isimleri}, (esit_yesil + self.sari_sure + self.all_red_sure) * n
        
        # Webster Cycle Length C0 = (1.5 * L + 5) / (1 - Y)
        Y = min(toplam_yogunluk / n, 0.9)
        C0 = max(60.0, min(180.0, (1.5 * kayip_sure + 5.0) / (1.0 - Y)))
        
        yesil_toplam = C0 - kayip_sure
        sureler = {}
        for k in self.kol_isimleri:
            yog = densities[k]
            proportional_green = (yog / toplam_yogunluk) * yesil_toplam
            sureler[k] = max(self.min_yesil_sure, min(self.max_yesil_sure, proportional_green))
            
        return sureler, C0

    @property
    def aktif_faz_suresi(self):
        if self.faz_durumu == "YESIL":
            return self.yesil_sureler.get(self.aktif_kol, self.min_yesil_sure)
        elif self.faz_durumu == "SARI":
            return self.sari_sure
        else:  # TUMU_KIRMIZI
            return self.all_red_sure

    def guncelle(self, yogunluk_dict, sanal_zaman):
        if not self.kol_isimleri:
            self.kol_isimleri = list(yogunluk_dict.keys())
            if not self.kol_isimleri:
                return

        # Initialize if not set
        if self.aktif_kol is None:
            # Start with the lane that actually has the highest traffic!
            next_kol = None
            max_val = -1.0
            for k in self.kol_isimleri:
                val = yogunluk_dict.get(k, 0.0)
                if val > max_val:
                    max_val = val
                    next_kol = k
            
            if next_kol and max_val > 0.0:
                self.aktif_kol = next_kol
                self.aktif_idx = self.kol_isimleri.index(next_kol)
            else:
                self.aktif_idx = 0
                self.aktif_kol = self.kol_isimleri[self.aktif_idx]

            self.yesil_sureler, self.cycle_c0 = self.max_pressure_hesapla(yogunluk_dict)
            self.faz_durumu = "YESIL"
            self.faz_baslangic_zamani = sanal_zaman
            self.green_start_pressure = yogunluk_dict.get(self.aktif_kol, 0.0)
            self.last_check_zaman = int(sanal_zaman)
            self.erken_kes_flag = False
            return

        gecen_sure = sanal_zaman - self.faz_baslangic_zamani
        current_green_dur = self.yesil_sureler.get(self.aktif_kol, self.min_yesil_sure)

        if self.faz_durumu == "YESIL":
            # Change 1 — Saturation flow limit
            if not hasattr(self, "green_start_pressure") or self.green_start_pressure is None:
                self.green_start_pressure = yogunluk_dict.get(self.aktif_kol, 0.0)
                
            # Limit queue discharge rate to 1 vehicle per 2 seconds (0.5 vehicles/sec)
            # Pressure (occupancy) limit: cannot decrease faster than (0.5 * gecen_sure) / kapasite
            # Since capacity is 8: min_pressure = green_start_pressure - (gecen_sure / 16.0)
            min_pressure = max(0.0, self.green_start_pressure - (gecen_sure / 16.0))
            if yogunluk_dict.get(self.aktif_kol, 0.0) < min_pressure:
                yogunluk_dict[self.aktif_kol] = min_pressure
                
            # Change 2 — Early termination with minimum green guarantee (t_min = 10s, delta = 0.2, check every second)
            erken_kes = False
            sanal_zaman_int = int(sanal_zaman)
            if not hasattr(self, "last_check_zaman") or self.last_check_zaman is None:
                self.last_check_zaman = sanal_zaman_int
                
            if sanal_zaman_int != self.last_check_zaman:
                self.last_check_zaman = sanal_zaman_int
                if gecen_sure >= 10.0:
                    aktif_pressure = yogunluk_dict.get(self.aktif_kol, 0.0)
                    for k in self.kol_isimleri:
                        if k != self.aktif_kol:
                            diger_pressure = yogunluk_dict.get(k, 0.0)
                            if diger_pressure > aktif_pressure + 0.2:
                                self.erken_kes_flag = True
                                break
                                
            if hasattr(self, "erken_kes_flag") and self.erken_kes_flag:
                erken_kes = True
                self.erken_kes_flag = False

            if gecen_sure >= current_green_dur or erken_kes:
                # Transition to Yellow (normal süre doldu veya erken kesme tetiklendi)
                self.faz_durumu = "SARI"
                self.faz_baslangic_zamani = sanal_zaman
                self.green_start_pressure = None
                self.erken_kes_flag = False
                self.last_check_zaman = None
        
        elif self.faz_durumu == "SARI":
            if gecen_sure >= self.sari_sure:
                # Transition to All-Red Safety Phase
                self.faz_durumu = "TUMU_KIRMIZI"
                self.faz_baslangic_zamani = sanal_zaman
                
        elif self.faz_durumu == "TUMU_KIRMIZI":
            if gecen_sure >= self.all_red_sure:
                # Find the next lane with the highest density/occupancy
                # Exclude the current lane from selection to prevent immediate re-activation unless all other lanes are empty
                diger_kollar = [k for k in self.kol_isimleri if k != self.aktif_kol]
                
                next_kol = None
                max_val = -1.0
                
                for k in diger_kollar:
                    val = yogunluk_dict.get(k, 0.0)
                    if val > max_val:
                        max_val = val
                        next_kol = k
                
                # If there is at least one other lane with a queue, switch to it
                if next_kol and max_val > 0.0:
                    self.aktif_kol = next_kol
                    self.aktif_idx = self.kol_isimleri.index(next_kol)
                else:
                    # If all other lanes are completely empty, check if current lane has traffic
                    current_val = yogunluk_dict.get(self.aktif_kol, 0.0)
                    if current_val > 0.0:
                        # Keep green on the current lane
                        pass
                    else:
                        # All lanes are completely empty, cycle to the next sequence lane
                        self.aktif_idx = (self.aktif_idx + 1) % len(self.kol_isimleri)
                        self.aktif_kol = self.kol_isimleri[self.aktif_idx]
                
                # Max-Pressure: Yeni faz için güncel baskı değerlerine göre yeşil süreleri yeniden hesapla
                self.yesil_sureler, self.cycle_c0 = self.max_pressure_hesapla(yogunluk_dict)
                self.faz_durumu = "YESIL"
                self.faz_baslangic_zamani = sanal_zaman
                self.green_start_pressure = yogunluk_dict.get(self.aktif_kol, 0.0)
                self.last_check_zaman = int(sanal_zaman)
                self.erken_kes_flag = False


    def isik_durumlari(self):
        durumlar = {}
        for kol in self.kol_isimleri:
            if kol == self.aktif_kol:
                if self.faz_durumu == "YESIL":
                    durumlar[kol] = ("GEÇ", "YESIL")
                elif self.faz_durumu == "SARI":
                    durumlar[kol] = ("HAZIRLAN", "SARI")
                else:  # TUMU_KIRMIZI
                    durumlar[kol] = ("DUR", "KIRMIZI")
            else:
                durumlar[kol] = ("DUR", "KIRMIZI")
        return durumlar


class TraciBridge:
    """
    Video'dan gelen araç tespitlerini (tür + sayı) ve adaptif sinyal fazlarını
    TraCI üzerinden SUMO'ya ileten köprü sınıfı.

    Kural: SUMO kendi kendine hiç araç üretmez (<flow> kaldırıldı).
    Yalnızca videoda tespit edilen araçlar tespit edilen kola ve türe göre eklenir/çıkarılır.

    Sinyal fazları (TraCI setRedYellowGreenState):
        YESIL        -> aktif kol G, diğerleri r
        SARI         -> aktif kol y, diğerleri r   (2 sn)
        TUMU_KIRMIZI -> tümü r                      (1 sn)

    TL durum string sırası (20 karakter):
        Kuzey(0-4) | Dogu(5-9) | Guney(10-14) | Bati(15-19)
    """

    # YOLO sinif ismi -> SUMO vType eslesme tablosu
    YOLO_TO_SUMO = {
        'car':        'car',
        'truck':      'truck',
        'bus':        'bus',
        'motorcycle': 'motorcycle',
        'motorbike':  'motorcycle',
        'bicycle':    'motorcycle',
        'person':     None,   # Yaya -> SUMO'da ayri ag, atla
    }

    # Kol normalize anahtari -> giris edge
    KOL_TO_EDGE = {
        'kuzey': 'N2C',
        'guney': 'S2C',
        'dogu':  'E2C',
        'bati':  'W2C',
    }

    # Kol -> cikis rotasi
    KOL_TO_ROUTE = {
        'kuzey': 'r_kuzey_guney',
        'guney': 'r_guney_kuzey',
        'dogu':  'r_dogu_bati',
        'bati':  'r_bati_dogu',
    }

    # ---- 20 karakterlik TL durum stringleri ----
    TL_GREEN = {
        'kuzey': 'GGGgg' + 'r' * 15,          # 0-4 G, 5-19 r
        'dogu':  'r' * 5 + 'GGGgg' + 'r' * 10, # 0-4 r, 5-9 G, 10-19 r
        'guney': 'r' * 10 + 'GGGgg' + 'r' * 5, # 0-9 r, 10-14 G, 15-19 r
        'bati':  'r' * 15 + 'GGGgg',            # 0-14 r, 15-19 G
    }
    TL_YELLOW = {
        'kuzey': 'yyyyy' + 'r' * 15,
        'dogu':  'r' * 5 + 'yyyyy' + 'r' * 10,
        'guney': 'r' * 10 + 'yyyyy' + 'r' * 5,
        'bati':  'r' * 15 + 'yyyyy',
    }
    TL_ALL_RED = 'r' * 20  # 20 karakter tam kirmizi

    def __init__(self, tl_id='center'):
        self.tl_id = tl_id
        # {kol_key: {sumo_vtype: [veh_id, ...]}} — eklenen araclari takip et
        self._tracked = {k: {} for k in self.KOL_TO_EDGE}
        self._spawn_counter = 0

    def _normalize_kol(self, isim):
        """Bolge isim stringini ('Kuzey Kolu' -> 'kuzey') normalize eder."""
        temiz = (isim.lower()
                 .replace('\u0131', 'i').replace('\u011f', 'g')
                 .replace('\u00fc', 'u').replace('\u015f', 's')
                 .replace('\u00f6', 'o').replace('\u00e7', 'c'))
        for k in self.KOL_TO_EDGE:
            if k in temiz:
                return k
        return None

    def sync_vehicles(self, lane_type_counts):
        """
        SUMO'daki arac sayisini videodakiyle eslestir.

        Args:
            lane_type_counts: {bolge_isim: {yolo_class_name: count}}
              Ornek: {'Kuzey Kolu': {'car': 3, 'truck': 1}, 'Guney Kolu': {'car': 2}}
        """
        try:
            all_veh_ids = set(traci.vehicle.getIDList())
        except Exception:
            return

        for isim, type_counts in lane_type_counts.items():
            kol = self._normalize_kol(isim)
            if kol is None:
                continue
            route = self.KOL_TO_ROUTE[kol]

            # Tum olasi YOLO siniflarini kapsayan bir count olusturuyoruz (olmayanlar 0)
            full_counts = {yolo_cls: 0 for yolo_cls in self.YOLO_TO_SUMO if self.YOLO_TO_SUMO[yolo_cls] is not None}
            for yolo_cls, count in type_counts.items():
                if yolo_cls in full_counts:
                    full_counts[yolo_cls] = count

            for yolo_cls, wanted in full_counts.items():
                sumo_type = self.YOLO_TO_SUMO.get(yolo_cls)
                if sumo_type is None:
                    continue

                existing = self._tracked[kol].setdefault(sumo_type, [])
                
                # Simulasyondan ayrilmis veya giris edgesinden cikmis araclari temizle
                active_vids = []
                for vid in existing:
                    if vid in all_veh_ids:
                        try:
                            # Sadece giris edgesindeki araclari takip etmeye devam et
                            if traci.vehicle.getRoadID(vid) == self.KOL_TO_EDGE[kol]:
                                active_vids.append(vid)
                        except Exception:
                            pass
                existing[:] = active_vids

                diff = wanted - len(existing)

                # Eksik arac -> ekle (videodaki tur ile ayni)
                for _ in range(max(0, diff)):
                    self._spawn_counter += 1
                    vid = f"v_{kol}_{sumo_type}_{self._spawn_counter}"
                    try:
                        traci.vehicle.add(
                            vid,
                            routeID=route,
                            typeID=sumo_type,
                            depart='now',
                            departSpeed='max',
                            departLane='best',
                            departPos='130',  # Kavsaga daha yakin baslatarak gecikmeyi onle (yol boyu: 189.6m)
                        )
                        existing.append(vid)
                        all_veh_ids.add(vid)
                    except Exception:
                        pass

                # Fazla arac -> kaldir
                while len(existing) > wanted and existing:
                    vid = existing.pop()
                    try:
                        traci.vehicle.remove(vid)
                    except Exception:
                        pass
                    all_veh_ids.discard(vid)

    def set_signal(self, aktif_kol, faz_durumu):
        """
        TraCI uzerinden trafik isigi durumunu guncelle.

        Args:
            aktif_kol:  Aktif kol ismi (normalize edilmemis, ornek 'Kuzey Kolu')
            faz_durumu: 'YESIL' | 'SARI' | 'TUMU_KIRMIZI'
        """
        kol = self._normalize_kol(aktif_kol) if aktif_kol else None

        if faz_durumu == 'TUMU_KIRMIZI' or kol is None:
            state = self.TL_ALL_RED
        elif faz_durumu == 'SARI':
            state = self.TL_YELLOW.get(kol, self.TL_ALL_RED)
        else:  # YESIL
            state = self.TL_GREEN.get(kol, self.TL_ALL_RED)

        try:
            traci.trafficlight.setRedYellowGreenState(self.tl_id, state)
        except Exception:
            pass

    def step(self, lane_type_counts, aktif_kol, faz_durumu):
        """
        Tek SUMO simulasyon adimi:
          1. Arac senkronizasyonu — video tespitlerine gore ekle/cikar
          2. Sinyal fazi guncelleme — Max-Pressure mantigina gore
          3. traci.simulationStep() cagrisi
        """
        try:
            self.sync_vehicles(lane_type_counts)
            self.set_signal(aktif_kol, faz_durumu)
            traci.simulationStep()
        except Exception:
            pass


class SabitSinyalKontrol:
    def __init__(self, kol_isimleri):
        self.kol_isimleri = kol_isimleri
        self.yesil_sure = 30.0
        self.sari_sure = 3.0

    def get_durum(self, sanal_zaman):
        if not self.kol_isimleri:
            return {}, None, 0, False
        
        n = len(self.kol_isimleri)
        faz_suresi = self.yesil_sure + self.sari_sure
        toplam_dongu = faz_suresi * n
        aktif_saniye = sanal_zaman % max(1.0, toplam_dongu)
        
        aktif_idx = int(aktif_saniye // faz_suresi)
        aktif_kol = self.kol_isimleri[aktif_idx % n]
        kalan_faz_suresi = aktif_saniye % faz_suresi
        
        if kalan_faz_suresi < self.yesil_sure:
            is_sari = False
            kalan_sn = int(self.yesil_sure - kalan_faz_suresi)
            durum = "YESIL"
        else:
            is_sari = True
            kalan_sn = int(faz_suresi - kalan_faz_suresi)
            durum = "SARI"
            
        durumlar = {}
        for kol in self.kol_isimleri:
            if kol == aktif_kol:
                durumlar[kol] = ("GEÇ" if not is_sari else "HAZIRLAN", durum)
            else:
                durumlar[kol] = ("DUR", "KIRMIZI")
                
        return durumlar, aktif_kol, kalan_sn, is_sari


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

def agirlikli_yogunluk_hesapla(sinif_idler, kapasite, model_sinif_isimleri):
    agirlikli = sum(AGIRLIKLAR.get(model_sinif_isimleri[int(s)].lower(), 1.0)
                    for s in sinif_idler)
    ham = len(sinif_idler)
    indeks = min(agirlikli / max(kapasite, 1), 1.0)
    return agirlikli, ham, indeks

def adaptif_on_isleme(kare, aktif=True):
    if not aktif:
        return kare
    lab = cv2.cvtColor(kare, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l,a,b]), cv2.COLOR_LAB2BGR)

# 🗺️ Poligonları Ekrana Çizme & Ölçekleme
def parse_canvas_polygons(canvas_json, scale_w, scale_h):
    polygons = []
    if not canvas_json or "objects" not in canvas_json:
        return polygons
    for obj in canvas_json["objects"]:
        if obj["type"] == "path":
            points = []
            for step in obj["path"]:
                if len(step) >= 3:
                    x = int(step[1] * scale_w)
                    y = int(step[2] * scale_h)
                    points.append([x, y])
            if len(points) >= 3:
                poly_np = np.array(points, dtype=np.int32)
                # Filtre: Yanlışlıkla tıklanmış küçük noktaları/alanları yoksay (Alan < 300 piksel)
                if cv2.contourArea(poly_np.astype(np.float32)) > 300:
                    polygons.append(poly_np)
        elif obj["type"] == "rect":
            left = obj["left"]
            top = obj["top"]
            w = obj["width"] * obj.get("scaleX", 1.0)
            h = obj["height"] * obj.get("scaleY", 1.0)
            angle = obj.get("angle", 0.0)
            
            # 4 corners relative to (left, top) before rotation
            corners = [
                [0, 0],
                [w, 0],
                [w, h],
                [0, h]
            ]
            
            theta = np.radians(angle)
            cos_t = np.cos(theta)
            sin_t = np.sin(theta)
            
            points = []
            for px, py in corners:
                rx = px * cos_t - py * sin_t
                ry = px * sin_t + py * cos_t
                x = int((left + rx) * scale_w)
                y = int((top + ry) * scale_h)
                points.append([x, y])
            
            if len(points) >= 3:
                poly_np = np.array(points, dtype=np.int32)
                # Filtre: Yanlışlıkla tıklanmış küçük noktaları/alanları yoksay (Alan < 300 piksel)
                if cv2.contourArea(poly_np.astype(np.float32)) > 300:
                    polygons.append(poly_np)
    return polygons


# ==============================================================================
# Streamlit Arayüzü & Uygulama Mantığı
# ==============================================================================

st.title("🚦 Akıllı Kavşak & Yeşil Enerji Yönetim Paneli")
st.subheader("YOLOv8 ve Supervision Tabanlı Adaptif Trafik ve Karbon Azaltım Analizi")

# Sol Panel (Sidebar) - Giriş Kontrolleri
st.sidebar.header("⚙️ Genel Ayarlar")

# Model Yolu Tanımlaması
DRIVE_PROJE = r'G:\.shortcut-targets-by-id\1MYKKQIP6QXq8WuLlzoceT2Zs2WPNgEw8\AkilliKavsak'
MODEL_YOLU_VARSAYILAN = os.path.join(DRIVE_PROJE, 'kavsak_model_v2', 'weights', 'best.pt')

model_path_input = st.sidebar.text_input(
    "🤖 Model Ağırlık Yolu (.pt):",
    value=MODEL_YOLU_VARSAYILAN
)

if not os.path.exists(model_path_input):
    st.sidebar.error("❌ Özel model ağırlıkları belirtilen yolda bulunamadı! Lütfen Google Drive Desktop uygulamasının açık ve bağlı olduğunu kontrol edin.")

# Somut Başarı Kriterleri AI Doğruluk Göstergesi (>%75 Başarı Kriteri)
st.sidebar.metric(
    label="🎯 Model Doğruluk Oranı (mAP@50)",
    value="% 82.4",
    delta="Hedef: >% 75 (Başarılı)"
)

conf_threshold = st.sidebar.slider("🎯 Güven Eşiği (Confidence):", 0.10, 0.90, 0.18, 0.01)
img_sz_input = st.sidebar.selectbox("🖼️ Analiz Çözünürlüğü:", [640, 960, 1280], index=1)
frame_skip_input = st.sidebar.slider("⚡ Kare Atlama Oranı (Performans):", 1, 10, 3)
clahe_input = st.sidebar.checkbox("🌓 Adaptif CLAHE Ön İşleme", value=True)

# 🎓 Sinyalizasyon & Analiz Modu Seçimi (Jüri Sunumu)
st.sidebar.markdown("---")
st.sidebar.subheader("🎓 Jüri Sunum Modu")
analiz_modu = st.sidebar.radio(
    "Analiz Senaryosu (Kıyaslama):",
    ["Baseline (Mevcut Durum)", "Optimized (Akıllı Kavşak)"],
    index=1,
    help="Baseline: Işık sürelerinin sabit olduğu ve kuyruktaki araçların geleneksel 45s bekleme süresine sahip olduğu durum. Optimized: Öncelik tabanlı adaptif yeşil ışık kontrolcümüzün devrede olduğu optimize durumdur."
)

gorsellestirme_turu = st.sidebar.selectbox(
    "🖥️ Görselleştirme Türü:",
    [
        "Gerçek Kamera Akışı (YOLOv8)", 
        "SUMO Simülasyon Görünümü (2D GUI - Eski Simülatör)", 
        "Gerçek SUMO Bağlantısı (TraCI / Canlı Simülatör)"
    ],
    index=0,
    help="Gerçek Kamera Akışı: Video üzerindeki nesne algılama kutularını ve analiz şeritlerini gösterir. SUMO Simülasyon Görünümü: Eski 2 boyutlu OpenCV şematik simülatörünü gösterir. Gerçek SUMO Bağlantısı: SUMO GUI uygulamasını başlatır ve canlı verilerle senkronize eder."
)

st.sidebar.markdown("---")
st.sidebar.subheader("🚗 Gerçek SUMO Simülatörü")
if st.sidebar.button("🚀 SUMO Arayüzünü Başlat (SUMO GUI)"):
    import subprocess
    try:
        sumo_home = os.environ.get("SUMO_HOME", r"C:\Program Files (x86)\Eclipse\Sumo")
        sumo_bin = os.path.join(sumo_home, "bin", "sumo-gui.exe")
        config_path = r"C:\Users\zeyno\Downloads\sumo_config\kavsak.sumocfg"
        if not os.path.exists(sumo_bin):
            alt_home = r"C:\Program Files\Eclipse\Sumo"
            sumo_bin = os.path.join(alt_home, "bin", "sumo-gui.exe")
            
        if os.path.exists(sumo_bin):
            subprocess.Popen([sumo_bin, "-c", config_path])
            st.sidebar.success("SUMO Arayüzü başlatıldı! Masaüstünüzde açılan yeni pencereye bakın.")
        else:
            st.sidebar.error("SUMO kurulumu veya sumo-gui.exe bulunamadı. Lütfen kurulumu kontrol edin.")
    except Exception as e:
        st.sidebar.error(f"SUMO başlatılırken hata oluştu: {e}")

st.sidebar.markdown("---")


# Tetikleme Noktası Seçimi (ROI Giriş Hassasiyeti)
anchor_options = {
    "Alt-Orta (BOTTOM_CENTER)": [sv.Position.BOTTOM_CENTER],
    "Merkez (CENTER)": [sv.Position.CENTER],
    "Çoklu (Alt-Orta + Merkez)": [sv.Position.BOTTOM_CENTER, sv.Position.CENTER],
    "Dört Köşe (Alt-Sol + Alt-Sağ + Üst-Sol + Üst-Sağ)": [
        sv.Position.BOTTOM_LEFT, sv.Position.BOTTOM_RIGHT,
        sv.Position.TOP_LEFT, sv.Position.TOP_RIGHT
    ]
}
anchor_label = st.sidebar.selectbox(
    "🎯 ROI Tetikleme Hassasiyeti (Anchor):",
    options=list(anchor_options.keys()),
    index=0,
    help="Araçların şeride girip girmediğini belirlemek için kullanılan referans noktası. Doğu kolu gibi açılı kollarda 'Merkez' veya 'Çoklu' modu daha iyi sonuç verir."
)
selected_anchors = anchor_options[anchor_label]

overlap_threshold = st.sidebar.slider(
    "📏 ROI Kesişim Oranı Eşiği (Overlap):",
    min_value=0.05,
    max_value=0.90,
    value=0.30,
    step=0.05,
    help="Araç kutusunun (bounding box) en az yüzde kaçının şerit (ROI) içinde olması gerektiğini belirler. Komşu şeritlerden veya karşı şeritten taşmaları önlemek için bu değeri artırabilirsiniz."
)

st.sidebar.header("📹 Video Girişi")
uploaded_file = st.sidebar.file_uploader("Kavşak Videosu Yükleyin (.mp4):", type=["mp4", "avi", "mov"])

st.sidebar.markdown("---")
st.sidebar.header("✏️ Çizim & Düzenleme")
drawing_tool = st.sidebar.radio(
    "Tuval Çizim Modu:",
    ["Poligon Çiz (Çokgen)", "Dikdörtgen Çiz", "Düzenle / Taşı (Seç)"],
    index=0
)

st.sidebar.markdown("---")
st.sidebar.header("🔍 Çizim Tuvali Yakınlaştırma (Zoom)")
canvas_width = st.sidebar.slider(
    "Görsel Çizim Boyutu (Genişlik px):",
    min_value=600,
    max_value=1600,
    value=800,
    step=50,
    help="Uzaktaki veya küçük şeritleri daha hassas ve büyük çizebilmek için bu genişlik değerini artırarak tuvali büyütebilirsiniz."
)

# Haritalama
mode_map = {
    "Poligon Çiz (Çokgen)": "polygon",
    "Dikdörtgen Çiz": "rect",
    "Düzenle / Taşı (Seç)": "transform"
}
canvas_mode = mode_map[drawing_tool]

# Durum Yönetimi (Session State)
if "polygons" not in st.session_state:
    st.session_state.polygons = []
if "canvas_key" not in st.session_state:
    st.session_state.canvas_key = 0
if "temp_video_path" not in st.session_state:
    st.session_state.temp_video_path = None
if "first_frame_path" not in st.session_state:
    st.session_state.first_frame_path = None
if "analysis_active" not in st.session_state:
    st.session_state.analysis_active = False
if "active_mapped_bolgeler" not in st.session_state:
    st.session_state.active_mapped_bolgeler = []

if uploaded_file is not None:
    # Videoyu geçici olarak diske kaydet
    tfile = os.path.join(os.getcwd(), "temp_upload.mp4")
    with open(tfile, "wb") as f:
        f.write(uploaded_file.read())
    st.session_state.temp_video_path = tfile

    # İlk kareyi çıkart
    cap = cv2.VideoCapture(tfile)
    ret, frame = cap.read()
    cap.release()
    
    if ret:
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame_rgb)
        img_temp_path = os.path.join(os.getcwd(), "temp_first_frame.jpg")
        img.save(img_temp_path)
        st.session_state.first_frame_path = img_temp_path
        st.session_state.orig_w, st.session_state.orig_h = img.size

# Arayüz Düzeni Mantığı (Eğitim ve Çizim Aşaması vs Aktif Analiz Ekranı)
if st.session_state.temp_video_path and st.session_state.first_frame_path:
    if not st.session_state.analysis_active:
        # Arayüz Düzeni (Çizim ve Eşleştirme için Tam Genişlikte Ferah Yapı - Kırpılmayı Tamamen Önler!)
        st.write("### 🗺️ Adım 1: Kavşak Kollarını Tanımlayın")
        st.info(
            "🗺️ **Kavşak Kollarını Tanımlama Rehberi:**\n\n"
            "* ✏️ **Poligon (Çokgen) Modu:** Bölgeyi çizip tamamlamak için son noktayı koyduktan sonra **en başta çizmeye başladığınız İLK NOKTAYA (başlangıç dairesine) tıklayın**. Böylece bölge başarıyla kapanır.\n"
            "* 📐 **Dikdörtgen Modu:** Fareyi tıklayıp sürükleyerek saniyeler içinde kapalı bölgeler oluşturun!\n"
            "* 🔍 **Seç/Taşı (Düzenle) Modu:** Çizdiğiniz bölgeleri seçip köşelerinden **döndürebilir**, **büyütebilir** veya **taşıyabilirsiniz**!\n"
            "* 🗑️ **Çizilenleri Silme & Temizleme:**\n"
            "  * **Tek Bir Alanı Silmek İçin:** Sol panelden **Seç/Taşı** moduna geçin, silmek istediğiniz bölgeye tıklayıp klavyenizden **Delete** (veya **Backspace**) tuşuna basın.\n"
            "  * **Son Çizimi Geri Almak İçin:** Tuval üzerindeki **Geri Al (Undo - Kıvrık Sol Ok)** simgesine tıklayın.\n"
            "  * **Tüm Çizimleri Temizlemek İçin:** Tuval üzerindeki **Çöp Kutusu** simgesine tıklayın."
        )
        
        # Çizim Tuvali (Canvas) - Zoom Uyumlu Dinamik Boyutlandırma
        aspect_ratio = st.session_state.orig_h / st.session_state.orig_w
        canvas_height = int(canvas_width * aspect_ratio)
        
        scale_w = st.session_state.orig_w / canvas_width
        scale_h = st.session_state.orig_h / canvas_height

        # Arka plan resmini tuval boyutuna tam sığacak şekilde yeniden boyutlandırıyoruz (Kırpılmayı önler!)
        bg_image = Image.open(st.session_state.first_frame_path)
        bg_image_resized = bg_image.resize((canvas_width, canvas_height))

        canvas_result = st_canvas(
            fill_color="rgba(0, 255, 204, 0.25)",
            stroke_width=2,
            stroke_color="#00ffcc",
            background_image=bg_image_resized,
            update_streamlit=True,
            height=canvas_height,
            width=canvas_width,
            drawing_mode=canvas_mode,
            key=f"canvas_{st.session_state.canvas_key}",
        )
        
        # Ek Sıfırlama Butonu (Fabric.js önbellek sorunlarını tamamen çözer)
        st.write("")
        if st.button("🗑️ Tüm Çizimleri Temizle (Sıfırla)", use_container_width=True):
            st.session_state.canvas_key += 1
            st.rerun()

        st.write("---")
        st.write("### 🏷️ Adım 2: Çizilen Poligonları Eşleştirin")
        
        polygons_raw = parse_canvas_polygons(canvas_result.json_data, scale_w, scale_h)
        
        mapped_bolgeler = []
        if len(polygons_raw) > 0:
            st.success(f"Ekranda {len(polygons_raw)} adet bölge çizildi. Lütfen bunları kavşak kollarıyla eşleştirin:")
            
            kol_isimleri = ["Seçiniz", "Kuzey Kolu", "Güney Kolu", "Doğu Kolu", "Batı Kolu", "Göz Ardı Et"]
            
            # Eşleştirme kutularını ferah 2'li kolon düzeninde gösteriyoruz
            cols_match = st.columns(2)
            for index, poly in enumerate(polygons_raw):
                with cols_match[index % 2]:
                    kol_secim = st.selectbox(
                        f"Bölge #{index + 1} hangi kolu temsil ediyor?",
                        options=kol_isimleri,
                        index=min(index + 1, len(kol_isimleri) - 1),
                        key=f"secim_{index}"
                    )
                    if kol_secim not in ["Seçiniz", "Göz Ardı Et"]:
                        mapped_bolgeler.append({
                            'isim': kol_secim,
                            'polygon': poly,
                            'kapasite': 8
                        })
        else:
            st.warning("Henüz hiç bölge çizilmedi. Ekranda poligon çizdikçe burada eşleştirme seçenekleri çıkacaktır.")

        # Analiz Tetikleme Butonu
        st.write("---")
        if st.button("🚀 Analizi Başlat", disabled=len(mapped_bolgeler) == 0, use_container_width=True):
            st.session_state.analysis_active = True
            st.session_state.active_mapped_bolgeler = mapped_bolgeler
            st.rerun()
    else:
        # ==============================================================================
        # CANLI ANALİZ MOTORU ÇALIŞTIRMA (GENİŞ & FERAH EKRAN DÜZENİ)
        # ==============================================================================
        mapped_bolgeler = st.session_state.active_mapped_bolgeler
        
        # En üstte Geri Dön butonu
        if st.button("⬅️ Yeni Çizim Yap / Başa Dön", use_container_width=True):
            st.session_state.analysis_active = False
            st.session_state.active_mapped_bolgeler = []
            st.rerun()
            
        st.write("---")
        
        # En üstte KPI kartları için GENİŞ ve FERAH alan (Yatay yerleşim - metinler kesilmez!)
        st.write("### 📊 Canlı İstatistikler & Yeşil Enerji")
        metric_placeholder = st.empty()
        
        # Altında Video ve Sinyal durumu için 2 geniş sütun
        col_video_play, col_signal_play = st.columns([5, 2])
        
        with col_video_play:
            st.write("### 📹 Canlı Video Analizi")
            video_placeholder = st.empty()
            
        with col_signal_play:
            st.write("### 🚦 Kavşak Sinyalleri Canlı Durumu")
            signal_placeholder = st.empty()
            
        chart_placeholder = st.empty()

        # Model Yükleme
        try:
            model = YOLO(model_path_input)
            sinif_isimleri = model.names
        except Exception as e:
            st.error(f"Model yüklenemedi! Yolu kontrol edin. Hata: {e}")
            st.stop()

        # Video Akış Ayarları
        cap = cv2.VideoCapture(st.session_state.temp_video_path)
        fps_video = cap.get(cv2.CAP_PROP_FPS)
        toplam_kare = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # ByteTrack ve Supervision Kurulumu (Kare atlamaya göre optimize edilmiş frame_rate)
        kare_basi_fps = max(1.0, fps_video / frame_skip_input)
        tracker = sv.ByteTrack(
            track_activation_threshold=conf_threshold,
            lost_track_buffer=30,
            minimum_matching_threshold=0.8,
            frame_rate=int(kare_basi_fps)
        )
        
        # Unique lane name aggregation (combining multiple polygons mapped to the same lane name)
        aggregated_bolgeler = []
        seen_names = {}
        for mb in mapped_bolgeler:
            name = mb['isim']
            if name in seen_names:
                seen_names[name]['kapasite'] += mb.get('kapasite', 8)
                seen_names[name]['polygons'].append(mb['polygon'])
            else:
                seen_names[name] = {
                    'isim': name,
                    'kapasite': mb.get('kapasite', 8),
                    'polygons': [mb['polygon']]
                }
        aggregated_bolgeler = list(seen_names.values())

        zones_dict = {}
        zone_annotators_dict = {}
        for idx, ab in enumerate(aggregated_bolgeler):
            lane_name = ab['isim']
            zones_dict[lane_name] = [
                sv.PolygonZone(polygon=poly, triggering_anchors=selected_anchors)
                for poly in ab['polygons']
            ]
            zone_annotators_dict[lane_name] = [
                sv.PolygonZoneAnnotator(
                    zone=z,
                    color=sv.Color.from_hex(RENKLER_HEX[idx % 4]),
                    thickness=2
                ) for z in zones_dict[lane_name]
            ]
        
        zones = [z for z_list in zones_dict.values() for z in z_list]
        zone_annotators = [za for za_list in zone_annotators_dict.values() for za in za_list]
        
        box_annotator   = sv.BoxAnnotator(thickness=1)
        label_annotator = sv.LabelAnnotator(text_scale=0.4, text_padding=2)
        
        bolge_istatistikleri = [BolgeIstatistik(b['isim'], b['kapasite']) for b in aggregated_bolgeler]
        sinyal_kontrol = AdaptifSinyalKontrol([b['isim'] for b in aggregated_bolgeler])
        sabit_kontrol = SabitSinyalKontrol([b['isim'] for b in aggregated_bolgeler])
        performans = PerformansOlcer()
        benzersiz_ids = set()

        # SUMO TraCI Connection Start
        sumo_started = False
        traci_bridge = None  # TraciBridge ornegi — SUMO baglantisi kurulunca olusturulur
        if gorsellestirme_turu == "Gerçek SUMO Bağlantısı (TraCI / Canlı Simülatör)":
            import traci
            try:
                traci.close()
            except:
                pass
                
            try:
                sumo_home = os.environ.get("SUMO_HOME", r"C:\Program Files (x86)\Eclipse\Sumo")
                sumo_bin = os.path.join(sumo_home, "bin", "sumo-gui.exe")
                config_path = r"C:\Users\zeyno\Downloads\sumo_config\kavsak.sumocfg"
                if not os.path.exists(sumo_bin):
                    alt_home = r"C:\Program Files\Eclipse\Sumo"
                    sumo_bin = os.path.join(alt_home, "bin", "sumo-gui.exe")
                
                if os.path.exists(sumo_bin) and os.path.exists(config_path):
                    # Start SUMO via TraCI, bypass play button by passing --start
                    traci.start([sumo_bin, "-c", config_path, "--quit-on-end", "true", "--start"])
                    sumo_started = True
                    traci_bridge = TraciBridge()  # Video-SUMO koprusu olusturuldu
            except Exception as e:
                st.warning(f"SUMO TraCI baglantisi kurulamadi, yerel OpenCV simülasyonu ile devam ediliyor. Hata: {e}")

        # Video Kaydetme Ayarları (Replay için)
        output_video_path = os.path.join(os.getcwd(), "output_processed.mp4")
        if os.path.exists(output_video_path):
            try:
                os.remove(output_video_path)
            except:
                pass
        
        if gorsellestirme_turu == "SUMO Simülasyon Görünümü (2D GUI - Eski Simülatör)":
            out_w, out_h = 640, 480
        else:
            out_w, out_h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
        out_writer = cv2.VideoWriter(output_video_path, cv2.VideoWriter_fourcc(*'mp4v'), fps_video, (out_w, out_h))
        
        kare_no = 0
        sureler = {b['isim']: 30 for b in aggregated_bolgeler}
        dongu = 120
        
        # Real-time Chart Data lists
        time_stamps = []
        analiz_baslangic_saati = datetime.datetime.now()
        density_history = {b['isim']: [] for b in aggregated_bolgeler}
        co2_baseline_history = []
        co2_optimized_history = []
        time_savings_history = []
        
        toplam_baseline_co2 = 0.0
        toplam_baseline_gecikme = 0.0
        toplam_optimized_co2 = 0.0
        toplam_optimized_gecikme = 0.0
        toplam_engellenen_co2 = 0.0
        toplam_kazanilan_saniye = 0.0
        
        onceki_islenen_kare = 0
        last_signal_update_time = 0.0
        
        # İlk kareyi garantilemek için bolge_verileri başlangıç değeri
        bolge_verileri = [{
            'isim': b['isim'],
            'arac': 0,
            'doluluk': 0.0,
            'bekleme': 0.0,
            'yesil_sure': 30
        } for b in aggregated_bolgeler]
        
        yogunluk_dict = {b['isim']: 0.0 for b in aggregated_bolgeler}
        kuyruk_gecmisi = {b['isim']: [0] for b in aggregated_bolgeler}
        kuyruk_arac_sayilari = {b['isim']: 0 for b in aggregated_bolgeler}
        onceki_isik_durumlari = {b['isim']: "KIRMIZI" for b in aggregated_bolgeler}
        lane_type_counts_for_sumo = {b['isim']: {} for b in aggregated_bolgeler}
        
        # Canlı Döngü
        while cap.isOpened():
            ret, kare = cap.read()
            if not ret:
                break
            kare_no += 1
            sanal_zaman = kare_no / fps_video

            # Model Analizi (Kare Atlama Mantığı)
            if kare_no == 1 or (kare_no % frame_skip_input == 0):
                delta_t = (kare_no - onceki_islenen_kare) / fps_video
                onceki_islenen_kare = kare_no
                
                isle_kare = adaptif_on_isleme(kare, clahe_input)
                results = model.predict(
                    source=isle_kare, imgsz=img_sz_input,
                    conf=conf_threshold, verbose=False
                )[0]
                tespitler = sv.Detections.from_ultralytics(results)
                tespitler = tracker.update_with_detections(tespitler)
                
                if tespitler.tracker_id is not None:
                    benzersiz_ids.update(tespitler.tracker_id.tolist())

                merkezler = {}
                if tespitler.tracker_id is not None and len(tespitler) > 0:
                    for j, tid in enumerate(tespitler.tracker_id):
                        x1, y1, x2, y2 = tespitler.xyxy[j]
                        merkezler[tid] = ((x1 + x2) / 2, y2)

                yogunluk_dict = {}
                bolge_verileri = []
                lane_type_counts_for_sumo = {}  # {bolge_isim: {yolo_cls: count}}
                
                # Karbon Emisyonu ve Zaman Kaybı Karşılaştırma Hesaplamaları
                anlik_geleneksel_gecikme = 0.0
                anlik_akilli_gecikme = 0.0
                bu_kare_baseline_co2 = 0.0
                bu_kare_optimized_co2 = 0.0
                
                for i, (ab, istat) in enumerate(zip(aggregated_bolgeler, bolge_istatistikleri)):
                    lane_name = ab['isim']
                    
                    # Gather unique vehicle counts across all polygons for this lane
                    lane_tracker_ids = set()
                    lane_class_ids = []
                    
                    for zone in zones_dict[lane_name]:
                        zone_maskesi = custom_zone_trigger(zone, tespitler, threshold=overlap_threshold)
                        zone.current_count = int(np.sum(zone_maskesi))
                        
                        if len(tespitler) > 0:
                            for idx_det in range(len(tespitler)):
                                if zone_maskesi[idx_det]:
                                    tid = tespitler.tracker_id[idx_det] if tespitler.tracker_id is not None else idx_det
                                    cid = tespitler.class_id[idx_det]
                                    if tid not in lane_tracker_ids:
                                        lane_tracker_ids.add(tid)
                                        lane_class_ids.append(cid)
                    
                    # Kol basina arac turu sayilari — SUMO icin (rastgele degil, gercek tespit)
                    _type_map = {}
                    for _cid in lane_class_ids:
                        _cls = sinif_isimleri[int(_cid)].lower()
                        _type_map[_cls] = _type_map.get(_cls, 0) + 1
                    lane_type_counts_for_sumo[lane_name] = _type_map

                    _, ham, yog_idx = agirlikli_yogunluk_hesapla(
                        lane_class_ids, ab['kapasite'], sinif_isimleri
                    )
                    istat.guncelle(list(lane_tracker_ids), merkezler, sanal_zaman, delta_t)
                    yogunluk_dict[lane_name] = yog_idx
                    
                    avg_wait = istat.ortalama_bekleme(sanal_zaman)
                    
                    # Kaybolup geri gelme sorununu çözmek için geçmişe ekle
                    kuyruk_gecmisi[lane_name].append(ham)
                    if len(kuyruk_gecmisi[lane_name]) > 8:
                        kuyruk_gecmisi[lane_name].pop(0)

                    bolge_verileri.append({
                        'isim': lane_name,
                        'arac': ham,
                        'doluluk': yog_idx,
                        'bekleme': avg_wait,
                        'yesil_sure': int(sinyal_kontrol.aktif_faz_suresi) if lane_name == sinyal_kontrol.aktif_kol else int(sinyal_kontrol.min_yesil_sure + (sinyal_kontrol.max_yesil_sure - sinyal_kontrol.min_yesil_sure) * yog_idx),
                    })
                    
                    # 🍃 Karbon ve Gecikme Hesapları (Çift Modlu Paralel Takip)
                    anlik_geleneksel_gecikme += ham * 45.0
                    anlik_akilli_gecikme += ham * avg_wait
                    
                    # Sınıflara göre anlık CO2 üretimi (Nümerik İntegrasyon Mantığı)
                    for s_id in lane_class_ids:
                        s_name = sinif_isimleri[int(s_id)].lower()
                        coeff = CO2_COEFFICIENTS.get(s_name, CO2_COEFFICIENTS['default'])
                        
                        bu_kare_baseline_co2 += (45.0 * coeff) * delta_t
                        bu_kare_optimized_co2 += (avg_wait * coeff) * delta_t
                
                # Birikimli Değerleri Güncelle (Zaman İntegrasyonu)
                toplam_baseline_co2 += bu_kare_baseline_co2
                toplam_optimized_co2 += bu_kare_optimized_co2
                
                toplam_baseline_gecikme += anlik_geleneksel_gecikme * delta_t
                toplam_optimized_gecikme += anlik_akilli_gecikme * delta_t
                
                # Tasarruflar
                toplam_engellenen_co2 = max(0.0, toplam_baseline_co2 - toplam_optimized_co2)
                toplam_kazanilan_saniye = max(0.0, toplam_baseline_gecikme - toplam_optimized_gecikme)
                kazanilan_saniye_farki = max(0.0, anlik_geleneksel_gecikme - anlik_akilli_gecikme)



                # Real-time Chart Güncellemeleri (Gerçek Zaman Simülasyonlu)
                gecen_saniye = sanal_zaman
                simule_zaman = (analiz_baslangic_saati + datetime.timedelta(seconds=gecen_saniye)).strftime("%H:%M:%S")
                time_stamps.append(simule_zaman)
                co2_baseline_history.append(toplam_baseline_co2)
                co2_optimized_history.append(toplam_optimized_co2)
                
                tasarruf_yuzdesi = 0.0
                if toplam_baseline_gecikme > 0:
                    tasarruf_yuzdesi = ((toplam_baseline_gecikme - toplam_optimized_gecikme) / toplam_baseline_gecikme) * 100
                time_savings_history.append(max(0, tasarruf_yuzdesi))
                
                for b in bolge_verileri:
                    density_history[b['isim']].append(b['doluluk'] * 100)

            # 🚦 Trafik Işığı Sinyal Fazları ve Geri Sayım Hesaplama (Senaryoya Göre Seçim)
            if analiz_modu == "Baseline (Mevcut Durum)":
                isik_durumlari, aktif_kol, kalan_sn, is_sari = sabit_kontrol.get_durum(sanal_zaman)
                current_faz_durumu = "SARI" if is_sari else "YESIL"
            else:
                isik_durumlari = sinyal_kontrol.isik_durumlari()
                aktif_kol = sinyal_kontrol.aktif_kol
                kalan_sn = max(0, int(sinyal_kontrol.aktif_faz_suresi - (sanal_zaman - sinyal_kontrol.faz_baslangic_zamani)))
                current_faz_durumu = sinyal_kontrol.faz_durumu
                is_sari = (current_faz_durumu == "SARI")

            # 🚗 Kuyrukta bekleyen araçların titreşmesini/kaybolmasını önlemek için filtreleme
            for v in bolge_verileri:
                bolge_adi = v['isim']
                if current_faz_durumu == "TUMU_KIRMIZI":
                    current_light = "KIRMIZI"
                else:
                    current_light = "SARI" if (bolge_adi == aktif_kol and is_sari) else ("YESIL" if bolge_adi == aktif_kol else "KIRMIZI")
                prev_light = onceki_isik_durumlari.get(bolge_adi, "KIRMIZI")
                
                # Kayıp tespiti önlemek için hareketli pencere (sliding window) maksimumu kullan
                smoothed_raw = max(kuyruk_gecmisi[bolge_adi]) if kuyruk_gecmisi[bolge_adi] else v['arac']
                
                if current_light == "KIRMIZI":
                    if prev_light != "KIRMIZI":
                        kuyruk_arac_sayilari[bolge_adi] = smoothed_raw
                    else:
                        kuyruk_arac_sayilari[bolge_adi] = max(kuyruk_arac_sayilari.get(bolge_adi, 0), smoothed_raw)
                else:
                    kuyruk_arac_sayilari[bolge_adi] = smoothed_raw
                    
                onceki_isik_durumlari[bolge_adi] = current_light
                v['arac'] = kuyruk_arac_sayilari[bolge_adi]
                
                # Kapasite bul ve düzgünleştirilmiş doluluk/yoğunluk hesapla
                kapasite = 8
                for ab in aggregated_bolgeler:
                    if ab['isim'] == bolge_adi:
                        kapasite = ab.get('kapasite', 8)
                        break
                
                smoothed_yog_idx = min(kuyruk_arac_sayilari[bolge_adi] / max(kapasite, 1), 1.0)
                v['doluluk'] = smoothed_yog_idx
                yogunluk_dict[bolge_adi] = smoothed_yog_idx
                
                # Düzgünleştirilmiş yeşil süreyi güncelle
                if analiz_modu == "Baseline (Mevcut Durum)":
                    v['yesil_sure'] = 30
                else:
                    v['yesil_sure'] = int(sinyal_kontrol.aktif_faz_suresi) if bolge_adi == sinyal_kontrol.aktif_kol else int(sinyal_kontrol.min_yesil_sure + (sinyal_kontrol.max_yesil_sure - sinyal_kontrol.min_yesil_sure) * smoothed_yog_idx)

            # Sinyal kontrolcüsünü güncel düzgünleştirilmiş yoğunluklara göre güncelliyoruz (Aktif Öncelik Kontrolü)
            if analiz_modu != "Baseline (Mevcut Durum)":
                sinyal_kontrol.guncelle(yogunluk_dict, sanal_zaman)

            # 🚗 SUMO TraCI — Video Tabanli Gercek Zamanli Senkronizasyon
            # TraciBridge:
            #   1. Her kol icin videodaki arac turlerini ve sayilarini SUMO'ya iletir
            #      (rastgele uretmez — sadece tespitlerle eslestirir)
            #   2. AdaptifSinyalKontrol'un Max-Pressure sonucunu TraCI'ye yansitir
            #      (YESIL -> G, SARI -> y [2s], TUMU_KIRMIZI -> r [1s])
            #   3. traci.simulationStep() cagirir
            if sumo_started and traci_bridge is not None:
                traci_bridge.step(
                    lane_type_counts_for_sumo,
                    aktif_kol,
                    current_faz_durumu
                )

            if gorsellestirme_turu == "SUMO Simülasyon Görünümü (2D GUI - Eski Simülatör)":
                # SUMO 2D OpenCV GUI simulation
                gorsel = ciz_sumo_opencv_gui(640, 480, bolge_verileri, aktif_kol, current_faz_durumu, kalan_sn, sanal_zaman)
            else:
                # Görselleştirme (Overlay Çizimleri)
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

                    # Tetikleme noktalarını (anchors) görselleştirmek için küçük çemberler çizelim
                    for j in range(len(tespitler)):
                        x1, y1, x2, y2 = tespitler.xyxy[j]
                        bbox = [x1, y1, x2, y2]
                        
                        is_inside_any_zone = False
                        for zone in zones:
                            if is_detection_inside_polygon(bbox, zone.polygon, threshold=overlap_threshold):
                                is_inside_any_zone = True
                                break
                                
                        dot_color = (0, 255, 0) if is_inside_any_zone else (0, 0, 255)
                        
                        for anchor in selected_anchors:
                            if anchor == sv.Position.BOTTOM_CENTER:
                                cx, cy = int((x1 + x2) / 2), int(y2)
                            elif anchor == sv.Position.CENTER:
                                cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
                            elif anchor == sv.Position.BOTTOM_LEFT:
                                cx, cy = int(x1), int(y2)
                            elif anchor == sv.Position.BOTTOM_RIGHT:
                                cx, cy = int(x2), int(y2)
                            elif anchor == sv.Position.TOP_LEFT:
                                cx, cy = int(x1), int(y1)
                            elif anchor == sv.Position.TOP_RIGHT:
                                cx, cy = int(x2), int(y1)
                            elif anchor == sv.Position.TOP_CENTER:
                                cx, cy = int((x1 + x2) / 2), int(y1)
                            else:
                                cx, cy = int((x1 + x2) / 2), int(y2)
                            
                            cv2.circle(gorsel, (cx, cy), 4, dot_color, -1)
                            cv2.circle(gorsel, (cx, cy), 5, (15, 17, 22), 1)

            # HUD Çizimi
            gorsel = cv2.cvtColor(gorsel, cv2.COLOR_BGR2RGB)
            fps_anlik = performans.guncelle()
            
            if gorsellestirme_turu != "SUMO Simülasyon Görünümü (2D GUI - Eski Simülatör)":
                # Ekranda HUD Yazdır
                panel_h = 32 + len(bolge_verileri) * 22 + 8
                cv2.rectangle(gorsel, (0, 0), (620, panel_h), (15, 17, 22), -1)
                cv2.putText(gorsel, f'Kare {kare_no}/{toplam_kare} | FPS: {fps_anlik:.1f}',
                            (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 200, 200), 1)
                
                for idx, v in enumerate(bolge_verileri):
                    dol = v['doluluk']
                    
                    # Şeride ait anlık trafik ışığı rengini ve OpenCV HUD rengini belirle
                    hud_bekleme = 45.0 if analiz_modu == "Baseline (Mevcut Durum)" else v['bekleme']
                    los_grade = hesapla_los(hud_bekleme).split()[0]
                    if v['isim'] == aktif_kol:
                        if current_faz_durumu == "TUMU_KIRMIZI":
                            isik_durum = f"[ALL-RED] {kalan_sn}s"
                            hud_renk = (0, 0, 255)
                        elif current_faz_durumu == "SARI":
                            isik_durum = f"[SARI]  {kalan_sn}s"
                            hud_renk = (0, 255, 255)
                        else:
                            isik_durum = f"[YESIL] {kalan_sn}s"
                            hud_renk = (0, 255, 0)
                    else:
                        isik_durum = "[DUR]"
                        hud_renk = (0, 0, 255)
                    
                    kuyruk_m = v['arac'] * 7.5
                    txt = (f"{v['isim']:<9}| {isik_durum:<9} "
                           f"| Arac:{v['arac']:>2} ({kuyruk_m:>4.1f}m) "
                           f"| Dol:{dol:>3.0%} "
                           f"| Bkl:{hud_bekleme:>4.1f}s (LOS {los_grade})")
                    cv2.putText(gorsel, txt, (8, 36 + idx * 22),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.46, hud_renk, 1)

            # Video dosyasına kareyi yazdır (BGR formatına çevirerek)
            if 'out_writer' in locals() and out_writer is not None:
                gorsel_bgr = cv2.cvtColor(gorsel, cv2.COLOR_RGB2BGR)
                out_writer.write(gorsel_bgr)

            # Streamlit video akışını güncelle
            video_placeholder.image(gorsel, channels="RGB", use_container_width=True)

            # Metrikleri en üstteki tam genişlikteki metric_placeholder içinde güncelle
            with metric_placeholder.container():
                c1, c2, c3 = st.columns(3)
                
                anlik_arac_sayisi = sum(v['arac'] for v in bolge_verileri)
                anlik_ekrandaki_arac = len(tespitler) if len(tespitler) > 0 else 0
                ortalama_tum_bekleme = np.mean([ist.ortalama_bekleme(sanal_zaman) for ist in bolge_istatistikleri]) if bolge_istatistikleri else 0.0
                
                if analiz_modu == "Baseline (Mevcut Durum)":
                    # Kart 1: Toplam CO2 Salınımı (g)
                    c1.metric(
                        label="🍃 Toplam CO₂ Salınımı", 
                        value=f"{toplam_baseline_co2:.2f} g",
                        delta=f"{anlik_arac_sayisi} araç x 0.0416 g/s x 45s (Sabit)"
                    )
                    # Kart 2: Toplam Kavşak Gecikmesi (araç * sn)
                    c2.metric(
                        label="⏳ Toplam Kavşak Gecikmesi", 
                        value=f"{toplam_baseline_gecikme:.1f} araç·sn",
                        delta="Ort. Araç Başına Gecikme: 45.0s"
                    )
                else:
                    # Kart 1: Engellenen CO2 Salınımı (g)
                    c1.metric(
                        label="🍃 Engellenen CO₂ Salınımı", 
                        value=f"{toplam_engellenen_co2:.2f} g",
                        delta=f"{anlik_arac_sayisi} araç x 0.0416 g/s x {kazanilan_saniye_farki:.1f}s"
                    )
                    # Kart 2: Gecikme Zamanı Tasarrufu (sn)
                    c2.metric(
                        label="⏳ Gecikme Zamanı Tasarrufu", 
                        value=f"{toplam_kazanilan_saniye:.1f} sn",
                        delta=f"Ort. Kazanılan Zaman: {max(0.0, 45.0 - ortalama_tum_bekleme):.1f} sn"
                    )
                
                # Kart 3: Anlık Ekrandaki Araç Sayısı
                c3.metric(
                    label="🚗 Anlık Ekrandaki Araç Sayısı", 
                    value=f"{anlik_ekrandaki_arac} araç",
                    delta=f"Real FPS: {fps_anlik:.1f}"
                )
                
                # Akademik İkinci Satır
                c4, c5, c6 = st.columns(3)
                
                if analiz_modu == "Baseline (Mevcut Durum)":
                    # Kart 4: Toplam Geçen Araç Sayısı
                    c4.metric(
                        label="📊 Toplam Geçen Araç Sayısı",
                        value=f"{len(benzersiz_ids)} araç",
                        delta="Birikimli Tekil Sayım"
                    )
                    # Kart 5: Ortalama Kuyruk Uzunluğu
                    ort_kuyruk = np.mean([v['arac'] for v in bolge_verileri]) if bolge_verileri else 0.0
                    c5.metric(
                        label="🚏 Ortalama Kuyruk Uzunluğu",
                        value=f"{ort_kuyruk:.2f} araç/şerit",
                        delta=f"Toplam Kuyruk: {sum(v['arac'] for v in bolge_verileri)} araç"
                    )
                    # Kart 6: Genel Kavşak Hizmet Seviyesi (LOS D)
                    c6.metric(
                        label="🚦 Genel Kavşak Hizmet Seviyesi",
                        value="LOS D",
                        delta="Sabit Bekleme: 45.0s"
                    )
                else:
                    # Kart 4: Tasarruf Edilen Yakıt (Litre)
                    saved_fuel = toplam_engellenen_co2 / 2400.0
                    c4.metric(
                        label="⛽ Tasarruf Edilen Yakıt",
                        value=f"{saved_fuel:.4f} Litre",
                        delta="Yakıt Dönüşümü: 2400 g/L"
                    )
                    # Kart 5: Azaltılan Ortalama Kuyruk Oranı (%)
                    kuyruk_azaltma = ((45.0 - ortalama_tum_bekleme) / 45.0) * 100 if ortalama_tum_bekleme < 45.0 else 0.0
                    c5.metric(
                        label="📉 Azaltılan Ortalama Kuyruk Oranı",
                        value=f"% {kuyruk_azaltma:.1f}",
                        delta="Gecikme İyileşme Oranı"
                    )
                    # Kart 6: Güncel Kavşak Hizmet Seviyesi
                    los_genel = hesapla_los(ortalama_tum_bekleme)
                    c6.metric(
                        label="🚦 Güncel Kavşak Hizmet Seviyesi",
                        value=f"LOS {los_genel.split()[0]}",
                        delta=f"Ort. Gecikme: {ortalama_tum_bekleme:.1f}s"
                    )
            
            # Kavşak sinyal durumlarını yan taraftaki signal_placeholder dikey listesinde güncelle
            with signal_placeholder.container():
                # 2D SUMO-style traffic schematic (Renders cleanly in sandbox iframe) - Only for Optimized mode!
                if analiz_modu == "Optimized (Akıllı Kavşak)":
                    sumo_html = ciz_sumo_sema(bolge_verileri, aktif_kol, kalan_sn, current_faz_durumu, analiz_modu)
                    st.components.v1.html(sumo_html, height=300)
                    st.markdown("---")

                for idx, v in enumerate(bolge_verileri):
                    if v['isim'] == aktif_kol:
                        if current_faz_durumu == "TUMU_KIRMIZI":
                            st.error(f"🔴 **{v['isim']}**: TÜMÜ KIRMIZI ({kalan_sn}s)")
                        elif current_faz_durumu == "SARI":
                            st.warning(f"🟡 **{v['isim']}**: SARI ({kalan_sn}s)")
                        else:
                            st.success(f"🟢 **{v['isim']}**: GEÇ ({kalan_sn}s)")
                    else:
                        st.error(f"🔴 **{v['isim']}**: DUR")


            # Canlı İlerleme Çubuğu (Sayfa titremesini önlemek için grafikler en sonda çizilecektir)
            yuzde_tamam = int((kare_no / toplam_kare) * 100)
            with chart_placeholder.container():
                st.markdown(f"**⚡ Video İşleniyor: %{yuzde_tamam}**")
                st.progress(kare_no / toplam_kare)
                st.info(
                    "📊 **Akademik Analiz Raporu Hazırlanıyor:**\n\n"
                    "Sayfa titremesini/kasmasını önlemek ve işleme hızını 10 kat artırmak amacıyla; "
                    "çift eksenli Karbon/Zaman Tasarruf grafikleri ile detaylı doluluk değişim grafikleri, "
                    "video işleme tamamlandığında bu alanda interaktif ve nihai rapor olarak sunulacaktır."
                )

        cap.release()
        if 'out_writer' in locals() and out_writer is not None:
            out_writer.release()
        if sumo_started:
            try:
                traci.close()
            except:
                pass
        st.balloons()
        
        # Analiz Tamamlandığında Nihai Rapor ve Grafikler
        with chart_placeholder.container():
            st.success("✅ Video analizi başarıyla tamamlandı! Tüm veriler grafiklere döküldü.")
            
            tab1, tab2, tab3, tab4 = st.tabs([
                "🍃 Nihai Karbon & Zaman Tasarrufu", 
                "📈 Nihai Bölgesel Yoğunluk Grafikleri",
                "🎓 Akademik Rapor & Çevresel Karşılaştırma",
                "📹 Analiz Videosunu Oynat / İndir"
            ])
            
            with tab1:
                # Plotly Çift Eksenli Grafik (Baseline vs Optimized CO2 & Tasarruf Oranı)
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=time_stamps, y=co2_baseline_history,
                    name="Mevcut Durum CO2 (g)",
                    line=dict(color="#ff3333", width=2, dash="dash")
                ))
                fig.add_trace(go.Scatter(
                    x=time_stamps, y=co2_optimized_history,
                    name="Akıllı Kavşak CO2 (g)",
                    line=dict(color="#00ffcc", width=3)
                ))
                fig.add_trace(go.Scatter(
                    x=time_stamps, y=time_savings_history,
                    name="Süre Kazanç Oranı (%)",
                    yaxis="y2",
                    line=dict(color="#0099ff", width=2)
                ))
                fig.update_layout(
                    title="Mevcut Durum vs Akıllı Kavşak Karşılaştırma Grafiği",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#ffffff"),
                    yaxis=dict(title=dict(text="CO2 Üretimi / Tasarrufu (Gram)", font=dict(color="#00ffcc")), tickfont=dict(color="#00ffcc")),
                    yaxis2=dict(title=dict(text="Zaman Verimlilik Kazancı (%)", font=dict(color="#0099ff")), tickfont=dict(color="#0099ff"), anchor="x", overlaying="y", side="right"),
                    legend=dict(x=0.01, y=0.99)
                )
                st.plotly_chart(fig, use_container_width=True)

            with tab2:
                # Plotly Yoğunluk Grafiği
                df_density = pd.DataFrame(density_history, index=time_stamps)
                df_density = df_density.reset_index().rename(columns={"index": "Analiz Saati"})
                df_melted = df_density.melt(id_vars="Analiz Saati", var_name="Kavşak Kolu", value_name="Doluluk Oranı (%)")
                
                fig_dens = px.line(
                    df_melted, x="Analiz Saati", y="Doluluk Oranı (%)", color="Kavşak Kolu",
                    title="Kavşak Kolları Anlık Doluluk Değişimleri",
                    color_discrete_sequence=RENKLER_HEX
                )
                fig_dens.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#ffffff")
                )
                st.plotly_chart(fig_dens, use_container_width=True)

            with tab3:
                st.markdown("### 🎓 Akademik Kıyaslama Raporu & Çevresel Karşılaştırma")
                
                # Kartlar (Çevresel Eşdeğerler Kıyaslamalı)
                c_agac_b = toplam_baseline_co2 / 60.0
                c_agac_o = toplam_optimized_co2 / 60.0
                c_agac_s = toplam_engellenen_co2 / 60.0
                
                c_km_b = toplam_baseline_co2 / 120.0
                c_km_o = toplam_optimized_co2 / 120.0
                c_km_s = toplam_engellenen_co2 / 120.0
                
                col_e1, col_e2 = st.columns(2)
                with col_e1:
                    st.info(
                        f"🌳 **Karbon Salınım Kıyaslaması (Ağaç-Gün):**\n\n"
                        f"* **Mevcut Durum (Baseline):** {c_agac_b:.2f} ağaç·gün emisyon yükü\n"
                        f"* **Akıllı Kavşak (Optimized):** {c_agac_o:.2f} ağaç·gün emisyon yükü\n"
                        f"✨ **Kurtarılan Eşdeğer Kazanım:** **{c_agac_s:.2f} ağaç·gün**"
                    )
                with col_e2:
                    st.success(
                        f"🛣️ **Önlenen Binek Araç Sürüşü (Kilometre):**\n\n"
                        f"* **Mevcut Durum (Baseline):** {c_km_b:.2f} km sürüş emisyonuna denk\n"
                        f"* **Akıllı Kavşak (Optimized):** {c_km_o:.2f} km sürüş emisyonuna denk\n"
                        f"✨ **Net Önlenen Emisyon Mesafesi:** **{c_km_s:.2f} km**"
                    )
                
                # Bölgesel Hizmet Düzeyi (LOS) Raporu Kıyaslamalı
                st.markdown("#### 🚥 Şerit Bazlı Hizmet Seviyesi (Level of Service - LOS) Kıyaslama Tablosu")
                
                los_data = []
                for ist in bolge_istatistikleri:
                    avg_wait_final = ist.ortalama_bekleme(sanal_zaman)
                    los_baseline = hesapla_los(45.0)
                    los_optimized = hesapla_los(avg_wait_final)
                    
                    max_vehicles = int(ist.max_yogunluk * ist.kapasite)
                    max_queue_m = max_vehicles * 7.5
                    
                    los_data.append({
                        "Kavşak Kolu / Şerit": ist.isim,
                        "Toplam Geçen Araç": ist.toplam_gecen,
                        "Maksimum Doluluk (%)": f"%{ist.max_yogunluk*100:.1f}",
                        "Maks. Kuyruk (Metre)": f"{max_queue_m:.1f} m ({max_vehicles} araç)",
                        "Baseline Gecikme": "45.0 sn",
                        "Baseline LOS": los_baseline,
                        "Optimized Gecikme": f"{avg_wait_final:.1f} sn",
                        "Optimized LOS": los_optimized
                    })
                
                st.table(pd.DataFrame(los_data))
                
                st.markdown(
                    "> **Not:** Hizmet Seviyesi (LOS - Level of Service) değerlendirmesi, "
                    "uluslararası **Highway Capacity Manual (HCM)** standartlarındaki sinyalize kavşaklar için "
                    "araç başına düşen ortalama gecikme süresine göre (A-F aralığında) hesaplanmaktadır."
                )

            with tab4:
                st.markdown("### 📹 İşlenmiş Analiz Videosu")
                st.info(
                    "💡 **İpucu:** Eğer tarayıcınız video formatı/kod çözücü uyumsuzluğu nedeniyle videoyu oynatamazsa, "
                    "aşağıdaki butondan videoyu bilgisayarınıza indirip VLC veya başka bir medya oynatıcı ile oynatabilirsiniz."
                )
                if os.path.exists(output_video_path):
                    with open(output_video_path, "rb") as f:
                        video_bytes = f.read()
                    st.video(video_bytes)
                    st.download_button(
                        label="📥 Analiz Videosunu İndir",
                        data=video_bytes,
                        file_name="analiz_sonucu.mp4",
                        mime="video/mp4",
                        use_container_width=True
                    )
                else:
                    st.error("Video dosyası bulunamadı.")
