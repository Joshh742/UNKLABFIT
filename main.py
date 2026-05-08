import cv2
import math
import cvzone
import threading
import os
import json
import time
import PIL.Image
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, HTMLResponse
from fastapi.templating import Jinja2Templates 
from ultralytics import YOLO
from google import genai 

app = FastAPI()
templates = Jinja2Templates(directory="templates")

# 1. KONFIGURASI GLOBAL 
DAFTAR_KEYS = os.getenv("GOOGLE_API_KEYS", "").split(",")
if not DAFTAR_KEYS or DAFTAR_KEYS == [""]:
    raise RuntimeError(
        "Environment variable GOOGLE_API_KEYS is required and must contain "
        "one or more API keys separated by commas."
    )
DAFTAR_MODELS = ["gemini-flash-latest", "gemini-2.0-flash-lite", "gemini-2.0-flash"]

key_index = 0
model_index = 0
client = genai.Client(api_key=DAFTAR_KEYS[key_index])
MODEL_AKTIF = DAFTAR_MODELS[model_index]

model_yolo = YOLO("best yolov8x_openvino_model", task="detect")
classNames = model_yolo.names

verifikasi_cache = {} 
sedang_diproses = set()

pesan_sistem = ""
waktu_pesan_sistem = 0

# 2. FUNGSI PENDUKUNG
def ganti_resource():
    global client, MODEL_AKTIF, key_index, model_index
    if model_index < len(DAFTAR_MODELS) - 1:
        model_index += 1
    else:
        model_index = 0
        key_index = (key_index + 1) % len(DAFTAR_KEYS)
        client = genai.Client(api_key=DAFTAR_KEYS[key_index])
    MODEL_AKTIF = DAFTAR_MODELS[model_index]
    print(f"🔄 SWITCH: Key {key_index} | Model {MODEL_AKTIF}")

def panggil_gemini_analisis(track_id, image_crop):
    global verifikasi_cache, sedang_diproses, pesan_sistem, waktu_pesan_sistem, client
    try:
        img_rgb = cv2.cvtColor(image_crop, cv2.COLOR_BGR2RGB)
        pil_img = PIL.Image.fromarray(img_rgb)
        prompt = "Jenis baju? KEMEJ11++A, BLOES, KAOS_BERKERAH, atau KAOS_OBLONG. Jawab JSON: {'klasifikasi': 'NAMA'}"
        
        response = client.models.generate_content(model=MODEL_AKTIF, contents=[prompt, pil_img])
        raw_text = response.text.replace('```json', '').replace('```', '').strip()
        data = json.loads(raw_text)
        
        verifikasi_cache[track_id] = data.get('klasifikasi', 'UNKNOWN').upper()
        print(f"Gemini Memory (ID {track_id}): {verifikasi_cache[track_id]}")
        
    except Exception as e:
        error_msg = str(e).lower()
        if "429" in error_msg or "quota" in error_msg:
            # API Limit
            pesan_sistem = f"API LIMIT/PENUH! Ganti ke Key {key_index + 1}..."
            waktu_pesan_sistem = time.time()
            ganti_resource() 
        else:
            # Error lain (koneksi putus, dsb)
            pesan_sistem = f"ERROR API GEMINI: Gagal Menganalisis!"
            waktu_pesan_sistem = time.time()
            verifikasi_cache[track_id] = "ERROR" 
            print(f"Gemini Error: {e}")
            
    finally:
        sedang_diproses.discard(track_id)

# 3. ENGINE VIDEO UTAMA
def generate_frames():
    global pesan_sistem, waktu_pesan_sistem
    cap = cv2.VideoCapture(0)
    cap.set(3, 1280); cap.set(4, 720)

    while True:
        success, img = cap.read()
        if not success: break

        # Deteksi & Tracking dengan Custom Tracker
        results = model_yolo.track(
            img, 
            persist=True, 
            agnostic_nms=True, 
            conf=0.5,             # Semakin tinggi semakin teliti AI mendeteksi
            tracker="custom_tracker.yaml",
            iou=0.7,              # Memastikan kotak deteksi tidak tumpang tindih secara tidak sengaja
            augment=False         
        )
        
        status_text = "MENUNGGU OBJEK..."
        warna_bar = (200, 200, 200)

        if results[0].boxes.id is not None:
            ids = results[0].boxes.id.cpu().numpy().astype(int)
            clss = results[0].boxes.cls.cpu().numpy().astype(int)
            boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
            confs = results[0].boxes.conf.cpu().numpy()
            
            labels_frame = [classNames[int(c)] for c in clss]
            current_frame_data = {track_id: classNames[int(cls)] for track_id, cls in zip(ids, clss)}
            
            ada_id_card = "id_card" in labels_frame
            baju_standar_lokal = any(k in labels_frame for k in ["kemeja", "bloes", "Kaos_berkerah"])
            ada_kaos_oblong_lokal = "Kaos_oblong" in labels_frame

            #LOGIKA STATUS
            if ada_kaos_oblong_lokal:
                status_text = "PELANGGARAN: KAOS OBLONG!"; warna_bar = (0, 0, 255)
            elif baju_standar_lokal:
                if ada_id_card:
                    status_text = "BERSTANDAR (LULUS)"; warna_bar = (0, 255, 0)
                else:
                    status_text = "PELANGGARAN: TIDAK ADA ID CARD!"; warna_bar = (0, 165, 255)
            
            # YOLO HANYA MENDETEKSI ID CARD
            elif ada_id_card:
                # Cari track_id khusus untuk id_card di frame ini
                id_card_track_id = None
                for t_id, nama in current_frame_data.items():
                    if nama == "id_card":
                        id_card_track_id = t_id
                        break

                if id_card_track_id is not None:
                    # 1. Cek apakah sudah ada hasil dari Gemini sebelumnya (Cache)
                    if id_card_track_id in verifikasi_cache:
                        res = verifikasi_cache[id_card_track_id]
                        if any(k in res for k in ["KEMEJA", "BLOES", "BERKERAH"]):
                            status_text = "BERSTANDAR (LULUS)"; warna_bar = (0, 255, 0)
                        elif "OBLONG" in res:
                            status_text = "PELANGGARAN: KAOS OBLONG!"; warna_bar = (0, 0, 255)
                        elif res == "ERROR":
                            status_text = "AI GAGAL MENGANALISIS (API ERROR)"; warna_bar = (0, 0, 255)
                    
                    # 2. Cek apakah sedang ditanyakan ke Gemini
                    elif id_card_track_id in sedang_diproses:
                        status_text = "MENGANALISIS BAJU (AI)..."; warna_bar = (0, 165, 255)
                    
                    # 3. Jika belum keduanya, kirim ke Gemini
                    else:
                        status_text = "MENGANALISIS BAJU (AI)..."; warna_bar = (0, 165, 255)
                        sedang_diproses.add(id_card_track_id)
                        
                        # Ambil koordinat untuk di-crop dan dikirim ke Gemini
                        idx = list(ids).index(id_card_track_id)
                        x1, y1, x2, y2 = boxes[idx]
                        h, w, _ = img.shape
                        
                        # Memperluas Crop
                        img_crop = img[max(0, y1-400):min(h, y2+200), max(0, x1-300):min(w, x2+300)]
                        threading.Thread(target=panggil_gemini_analisis, args=(id_card_track_id, img_crop)).start()

            # DRAW BOXES
            for box, track_id, cls, conf in zip(boxes, ids, clss, confs):
                x1, y1, x2, y2 = box
                nama_objek = classNames[cls]
                conf_score = math.floor(conf * 100) / 100 
                
                cvzone.cornerRect(img, (x1, y1, x2-x1, y2-y1), colorR=(255, 0, 255), t=2)
                cvzone.putTextRect(img, f'ID:{track_id} {nama_objek} {conf_score}', (max(0, x1), max(35, y1)), 
                                   scale=1, thickness=1, colorR=(255, 0, 255), offset=5)
                                   
        # Dashboard Bar
        cv2.rectangle(img, (0, 0), (1280, 80), warna_bar, -1)
        cv2.putText(img, status_text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)

        if time.time() - waktu_pesan_sistem < 5: # Tampilkan pesan error selama 5 detik
            cv2.putText(img, pesan_sistem, (20, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        ret, buffer = cv2.imencode('.jpg', img)
        yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b"\r\n")
        
    cap.release()

# 4. ROUTING 
@app.get("/")
async def index(request: Request): 
    return templates.TemplateResponse("index.html", {"request": request})

@app.get("/monitor")
async def monitor(request: Request): 
    return templates.TemplateResponse("monitor.html", {"request": request})

@app.get("/video_feed")
def video_feed(): 
    return StreamingResponse(generate_frames(), media_type="multipart/x-mixed-replace; boundary=frame")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)