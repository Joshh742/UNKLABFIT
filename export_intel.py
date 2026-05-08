from ultralytics import YOLO

# Load otak AI standar 
model = YOLO("best yolov8x.pt")

# Ubah ke format khusus Intel (OpenVINO)
print("Sedang mengonversi ke format Intel OpenVINO...")
model.export(format="openvino")
print("Selesai! Folder baru telah dibuat.")