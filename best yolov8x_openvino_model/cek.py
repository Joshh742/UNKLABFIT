from google import genai

GOOGLE_API_KEY = "AIzaSyAnCgtPB9tGZ5NsLhca6v-EjzSQzUaf4WA"
client = genai.Client(api_key=GOOGLE_API_KEY)

print("--- DAFTAR MODEL YANG TERSEDIA ---")
try:
    for m in client.models.list():
        # Cukup print atribut dasar yang pasti ada
        print(f"Nama Model: {m.name}")
        print("-" * 30)
except Exception as e:
    print(f"Terjadi kesalahan: {e}")