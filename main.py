import cv2
import time
import os
import ctypes
from ultralytics import YOLO


# ==========================================================
# KONFIGURASI
# ==========================================================

MODEL_PATH = "models/yolov8n.pt"

# Resolusi pemrosesan YOLO
IMG_SIZE = 640

# Confidence minimum
CONFIDENCE = 0.25

# Folder hasil
RESULT_FOLDER = "results"

# Membuat folder results jika belum ada
os.makedirs(RESULT_FOLDER, exist_ok=True)


# ==========================================================
# MENGAMBIL UKURAN LAYAR WINDOWS
# ==========================================================

def get_screen_size():

    user32 = ctypes.windll.user32

    screen_width = user32.GetSystemMetrics(0)
    screen_height = user32.GetSystemMetrics(1)

    return screen_width, screen_height


# ==========================================================
# MENYESUAIKAN GAMBAR DENGAN UKURAN LAYAR
# ==========================================================

def resize_for_screen(image, max_width=0.90, max_height=0.85):

    screen_width, screen_height = get_screen_size()

    height, width = image.shape[:2]

    # Batas maksimal tampilan
    available_width = screen_width * max_width
    available_height = screen_height * max_height

    # Menghitung skala
    scale_width = available_width / width
    scale_height = available_height / height

    # Pilih skala terkecil agar gambar tidak terpotong
    scale = min(scale_width, scale_height, 1)

    new_width = int(width * scale)
    new_height = int(height * scale)

    # Jika gambar sudah cukup kecil
    if scale == 1:
        return image

    return cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA
    )


# ==========================================================
# LOAD MODEL
# ==========================================================

print("Memuat model YOLOv8n...")

model = YOLO(MODEL_PATH)

print("Model berhasil dimuat.")
print()


# ==========================================================
# FUNGSI DETEKSI FOTO
# ==========================================================

def detect_image():

    image_path = input(
        "Masukkan lokasi foto: "
    ).strip('"')

    if not os.path.exists(image_path):

        print("File foto tidak ditemukan.")
        return

    print("\nMemproses foto...")

    results = model.predict(
        source=image_path,
        imgsz=IMG_SIZE,
        conf=CONFIDENCE,
        device="cpu",
        verbose=False
    )

    result = results[0]

    # ======================================================
    # JUMLAH OBJEK
    # ======================================================

    object_count = len(result.boxes)

    print(
        f"Jumlah objek terdeteksi: {object_count}"
    )

    # ======================================================
    # MENYIMPAN HASIL
    # ======================================================

    output_path = os.path.join(
        RESULT_FOLDER,
        "hasil_foto.jpg"
    )

    result.save(
        filename=output_path
    )

    print(
        f"Hasil disimpan di: {output_path}"
    )

    # ======================================================
    # MENAMPILKAN HASIL
    # ======================================================

    annotated_image = result.plot()

    # Sesuaikan tampilan dengan ukuran layar
    display_image = resize_for_screen(
        annotated_image
    )

    cv2.namedWindow(
        "YOLOv8n - Deteksi Foto",
        cv2.WINDOW_NORMAL
    )

    cv2.imshow(
        "YOLOv8n - Deteksi Foto",
        display_image
    )

    print(
        "Tekan tombol apa saja pada jendela gambar untuk keluar."
    )

    cv2.waitKey(0)

    cv2.destroyAllWindows()


# ==========================================================
# FUNGSI DETEKSI VIDEO
# ==========================================================

def detect_video():

    video_path = input(
        "Masukkan lokasi video: "
    ).strip('"')

    if not os.path.exists(video_path):

        print("File video tidak ditemukan.")
        return

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():

        print("Video tidak dapat dibuka.")
        return

    print("\nMemproses video...")
    print("Tekan Q untuk menghentikan.")

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        # ==================================================
        # DETEKSI YOLO
        # ==================================================

        results = model.predict(
            source=frame,
            imgsz=IMG_SIZE,
            conf=CONFIDENCE,
            device="cpu",
            verbose=False
        )

        result = results[0]

        # ==================================================
        # BOUNDING BOX
        # ==================================================

        annotated_frame = result.plot()

        # ==================================================
        # SESUAIKAN DENGAN LAYAR
        # ==================================================

        display_frame = resize_for_screen(
            annotated_frame
        )

        cv2.namedWindow(
            "YOLOv8n - Deteksi Video",
            cv2.WINDOW_NORMAL
        )

        cv2.imshow(
            "YOLOv8n - Deteksi Video",
            display_frame
        )

        # ==================================================
        # Q = KELUAR
        # ==================================================

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()

    cv2.destroyAllWindows()

    print("Deteksi video selesai.")


# ==========================================================
# FUNGSI WEBCAM / CCTV REAL-TIME
# ==========================================================

def detect_webcam():

    print("\nMembuka kamera...")

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():

        print("Kamera tidak dapat dibuka.")
        return

    # ======================================================
    # RESOLUSI KAMERA
    # ======================================================

    camera.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        640
    )

    camera.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        480
    )

    print("Kamera berhasil dibuka.")
    print("Tekan Q untuk keluar.")
    print("Tekan S untuk menyimpan snapshot.")

    previous_time = time.time()

    while True:

        ret, frame = camera.read()

        if not ret:

            print(
                "Frame kamera tidak dapat dibaca."
            )

            break

        # ==================================================
        # DETEKSI YOLO
        # ==================================================

        results = model.predict(
            source=frame,
            imgsz=IMG_SIZE,
            conf=CONFIDENCE,
            device="cpu",
            verbose=False
        )

        result = results[0]

        # ==================================================
        # BOUNDING BOX
        # ==================================================

        annotated_frame = result.plot()

        # ==================================================
        # HITUNG FPS
        # ==================================================

        current_time = time.time()

        elapsed_time = current_time - previous_time

        if elapsed_time > 0:
            fps = 1 / elapsed_time
        else:
            fps = 0

        previous_time = current_time

        # ==================================================
        # JUMLAH OBJEK
        # ==================================================

        object_count = len(result.boxes)

        # ==================================================
        # INFORMASI DI LAYAR
        # ==================================================

        cv2.putText(
            annotated_frame,
            f"FPS: {fps:.1f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.putText(
            annotated_frame,
            f"Objects: {object_count}",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.putText(
            annotated_frame,
            "Q = Quit | S = Snapshot",
            (10, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

        # ==================================================
        # SESUAIKAN DENGAN LAYAR
        # ==================================================

        display_frame = resize_for_screen(
            annotated_frame
        )

        cv2.namedWindow(
            "CCTV Object Detection - YOLOv8n",
            cv2.WINDOW_NORMAL
        )

        cv2.imshow(
            "CCTV Object Detection - YOLOv8n",
            display_frame
        )

        # ==================================================
        # KEYBOARD
        # ==================================================

        key = cv2.waitKey(1) & 0xFF

        # Q = keluar
        if key == ord("q"):
            break

        # S = simpan snapshot
        elif key == ord("s"):

            filename = time.strftime(
                "snapshot_%Y%m%d_%H%M%S.jpg"
            )

            output_path = os.path.join(
                RESULT_FOLDER,
                filename
            )

            # Simpan frame asli, bukan frame yang
            # sudah diperkecil untuk tampilan
            cv2.imwrite(
                output_path,
                annotated_frame
            )

            print(
                f"Snapshot disimpan: {output_path}"
            )

    camera.release()

    cv2.destroyAllWindows()

    print("Kamera ditutup.")


# ==========================================================
# MENU UTAMA
# ==========================================================

def main():

    while True:

        print()
        print("=" * 50)
        print("       SISTEM OBJECT DETECTION")
        print("              YOLOv8n")
        print("=" * 50)

        print("1. Deteksi Foto")
        print("2. Deteksi Video")
        print("3. Deteksi Webcam / CCTV")
        print("4. Keluar")

        print("=" * 50)

        choice = input(
            "Pilih menu (1-4): "
        )

        if choice == "1":

            detect_image()

        elif choice == "2":

            detect_video()

        elif choice == "3":

            detect_webcam()

        elif choice == "4":

            print("Program selesai.")
            break

        else:

            print("Pilihan tidak valid.")


# ==========================================================
# PROGRAM UTAMA
# ==========================================================

if __name__ == "__main__":
    main()