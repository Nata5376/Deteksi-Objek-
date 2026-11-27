import cv2
import time
import os
import threading
import numpy as np
from collections import Counter
from ultralytics import YOLO


# ==========================================================
# KONFIGURASI
# ==========================================================


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "models", "yolov8n.pt")

# Folder hasil
RESULT_FOLDER = os.path.join(BASE_DIR, "results")

# Membuat folder results jika belum ada
os.makedirs(RESULT_FOLDER, exist_ok=True)

# ----------------------------------------------------------
# PROFIL PERFORMA
# ----------------------------------------------------------


PROFILES = {
    "hemat":    {"imgsz": 320, "conf": 0.35},
    "seimbang": {"imgsz": 416, "conf": 0.30},
    "akurat":   {"imgsz": 640, "conf": 0.25},
}

SETTINGS = {
    "profile": "seimbang",
    "imgsz": PROFILES["seimbang"]["imgsz"],
    "conf": PROFILES["seimbang"]["conf"],
}

IOU = 0.5

# Jumlah maksimum deteksi per frame video / webcam
MAX_DET = 100

# ----------------------------------------------------------
# PENGATURAN KHUSUS FOTO
# ----------------------------------------------------------

PHOTO_IMG_SIZE = 960
PHOTO_CONF = 0.25
PHOTO_TTA = True

# Warna kotak per kelas (BGR)
PALETTE = [
    (56, 56, 255), (151, 157, 255), (31, 112, 255), (29, 178, 255),
    (49, 210, 207), (10, 249, 72), (23, 204, 146), (134, 219, 61),
    (52, 147, 26), (187, 212, 0), (168, 153, 44), (255, 194, 0),
    (147, 69, 52), (255, 115, 100), (236, 24, 0), (255, 56, 132),
    (133, 0, 82), (255, 56, 203), (200, 149, 255), (199, 55, 255),
]

# Model dimuat sekali di main() lewat load_model()
model = None


# ==========================================================
# MENGAMBIL UKURAN LAYAR (Windows / Linux / macOS)
# ==========================================================

_screen_cache = None


def get_screen_size():

    global _screen_cache

    # Hanya dihitung sekali, bukan setiap frame
    if _screen_cache is not None:
        return _screen_cache

    size = None

    # Windows
    try:
        import ctypes
        user32 = ctypes.windll.user32
        size = (
            user32.GetSystemMetrics(0),
            user32.GetSystemMetrics(1)
        )
    except Exception:
        pass

    # Linux / macOS
    if size is None:
        try:
            import tkinter
            root = tkinter.Tk()
            root.withdraw()
            size = (
                root.winfo_screenwidth(),
                root.winfo_screenheight()
            )
            root.destroy()
        except Exception:
            pass

    # Jika semua gagal
    if size is None or size[0] <= 0:
        size = (1280, 720)

    _screen_cache = size

    return size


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

    # Jika gambar sudah cukup kecil
    if scale == 1:
        return image

    new_width = int(width * scale)
    new_height = int(height * scale)

    return cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA
    )


# ==========================================================
# LOAD MODEL
# ==========================================================

def load_model():

    global model

    print("Memuat model YOLOv8n...")

    model = YOLO(MODEL_PATH, task="detect")

    try:
        import torch
        cores = os.cpu_count() or 2
        torch.set_num_threads(cores if cores <= 2 else cores - 1)
    except Exception:
        pass

    print("Model berhasil dimuat.")
    print()


# ==========================================================
# PILIH PROFIL OTOMATIS (BENCHMARK SINGKAT)
# ==========================================================

def apply_profile(name):

    SETTINGS["profile"] = name
    SETTINGS["imgsz"] = PROFILES[name]["imgsz"]
    SETTINGS["conf"] = PROFILES[name]["conf"]


def auto_select_profile():

    print("Menguji kecepatan CPU (beberapa detik)...")

    dummy = np.random.randint(
        0, 255, (480, 640, 3), dtype=np.uint8
    )

    # Pemanasan: panggilan pertama selalu lebih lambat
    model.predict(
        dummy, imgsz=320, device="cpu", verbose=False
    )

    timings = []

    for _ in range(4):

        start = time.perf_counter()

        model.predict(
            dummy, imgsz=416, device="cpu", verbose=False
        )

        timings.append(
            (time.perf_counter() - start) * 1000
        )

    ms_416 = sorted(timings)[len(timings) // 2]

    # Waktu proses naik kira-kira sebanding dengan kuadrat imgsz
    ms_640 = ms_416 * 2.4

    # Target: minimal ~10 deteksi per detik
    if ms_640 <= 100:
        name = "akurat"
    elif ms_416 <= 100:
        name = "seimbang"
    else:
        name = "hemat"

    apply_profile(name)

    print(
        f"Kecepatan: {ms_416:.0f} ms/frame (416 px) "
        f"-> profil '{name}' dipilih."
    )
    print("Ubah kapan saja lewat menu 4.")
    print()


# ==========================================================
# MENGAMBIL DATA KOTAK DARI HASIL YOLO
# ==========================================================

def extract_boxes(result):

    data = result.boxes

    coordinates = data.xyxy.cpu().numpy().tolist()
    class_ids = data.cls.cpu().numpy().tolist()
    confidences = data.conf.cpu().numpy().tolist()

    boxes = []

    for xyxy, class_id, confidence in zip(
        coordinates, class_ids, confidences
    ):
        x1, y1, x2, y2 = xyxy

        name = result.names[int(class_id)]

        boxes.append(
            (x1, y1, x2, y2, class_id, confidence, name)
        )

    return boxes


# ==========================================================
# MENGGAMBAR KOTAK DETEKSI (lebih ringan dari result.plot())
# ==========================================================

def draw_boxes(image, boxes, scale_x=1.0, scale_y=1.0):

    thickness = max(1, int(round(image.shape[1] / 640)))
    font_scale = 0.45 * max(1.0, image.shape[1] / 960)

    for x1, y1, x2, y2, class_id, confidence, name in boxes:

        x1 = int(x1 * scale_x)
        x2 = int(x2 * scale_x)
        y1 = int(y1 * scale_y)
        y2 = int(y2 * scale_y)

        color = PALETTE[int(class_id) % len(PALETTE)]

        cv2.rectangle(
            image, (x1, y1), (x2, y2), color, thickness
        )

        label = f"{name} {confidence:.0%}"

        (text_w, text_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX,
            font_scale, thickness
        )

        top = max(y1 - text_h - baseline, 0)

        cv2.rectangle(
            image,
            (x1, top),
            (x1 + text_w, top + text_h + baseline),
            color,
            -1
        )

        cv2.putText(
            image, label,
            (x1, top + text_h),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale, (255, 255, 255), thickness,
            cv2.LINE_AA
        )


def put_info(image, lines):

    y = 28

    for text in lines:

        # Garis tepi hitam agar terbaca di latar apa pun
        cv2.putText(
            image, text, (10, y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65,
            (0, 0, 0), 4, cv2.LINE_AA
        )

        cv2.putText(
            image, text, (10, y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65,
            (0, 255, 0), 2, cv2.LINE_AA
        )

        y += 28


# ==========================================================
# THREAD DETEKSI (INTI PENGOPTIMALAN VIDEO)
# ==========================================================

class DetectorThread(threading.Thread):

    def __init__(self, imgsz, conf):

        super().__init__(daemon=True)

        self.imgsz = imgsz
        self.conf = conf

        self.lock = threading.Lock()
        self.wakeup = threading.Event()

        self.pending = None
        self.busy = False
        self.running = True

        self.boxes = []
        self.frame_size = (1, 1)
        self.detect_fps = 0.0

    def is_idle(self):

        return (not self.busy) and self.pending is None

    def submit(self, frame):

        with self.lock:
            self.pending = frame

        self.wakeup.set()

    def get(self):

        with self.lock:
            return (
                self.boxes,
                self.frame_size,
                self.detect_fps
            )

    def stop(self):

        self.running = False
        self.wakeup.set()

    def run(self):

        while self.running:

            self.wakeup.wait(0.2)
            self.wakeup.clear()

            with self.lock:
                frame = self.pending
                self.pending = None
                self.busy = frame is not None

            if frame is None:
                continue

            start = time.perf_counter()

            try:
                result = model.predict(
                    source=frame,
                    imgsz=self.imgsz,
                    conf=self.conf,
                    iou=IOU,
                    max_det=MAX_DET,
                    device="cpu",
                    verbose=False
                )[0]

                boxes = extract_boxes(result)

            except Exception as error:
                print(f"Kesalahan deteksi: {error}")
                boxes = []

            elapsed = time.perf_counter() - start

            height, width = frame.shape[:2]

            with self.lock:
                self.boxes = boxes
                self.frame_size = (width, height)

                instant = 1 / elapsed if elapsed > 0 else 0

                # Rata-rata halus agar angka tidak meloncat-loncat
                if self.detect_fps == 0:
                    self.detect_fps = instant
                else:
                    self.detect_fps = (
                        0.8 * self.detect_fps + 0.2 * instant
                    )

                self.busy = False


# ==========================================================
# LOOP REAL-TIME (DIPAKAI VIDEO DAN WEBCAM)
# ==========================================================

def run_realtime(capture, window_name, is_file, show_window=True):

    imgsz = SETTINGS["imgsz"]
    conf = SETTINGS["conf"]

    source_fps = capture.get(cv2.CAP_PROP_FPS)

    # Beberapa video / webcam melaporkan FPS tidak valid
    if not source_fps or source_fps < 1 or source_fps > 120:
        source_fps = 30.0

    detector = DetectorThread(imgsz, conf)
    detector.start()

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    stats = {
        "shown": 0,
        "skipped": 0,
        "snapshots": 0,
        "seconds": 0.0,
        "source_fps": source_fps,
    }

    start_time = time.perf_counter()
    frame_index = 0
    previous_time = start_time
    display_fps = 0.0

    while True:

        # ==================================================
        # AMBIL FRAME
        # ==================================================

        if is_file:

            target_index = int(
                (time.perf_counter() - start_time) * source_fps
            )

            end_of_video = False

            while frame_index < target_index:

                if not capture.grab():
                    end_of_video = True
                    break

                frame_index += 1
                stats["skipped"] += 1

            if end_of_video:
                break

        ret, frame = capture.read()

        if not ret:
            break

        frame_index += 1

        # ==================================================
        # KIRIM KE THREAD DETEKSI (hanya jika sedang menganggur)
        # ==================================================

        height, width = frame.shape[:2]

        if detector.is_idle():

            scale = imgsz / max(width, height)

            if scale < 1:
                small = cv2.resize(
                    frame,
                    (int(width * scale), int(height * scale)),
                    interpolation=cv2.INTER_LINEAR
                )
            else:
                small = frame.copy()

            detector.submit(small)

        boxes, (det_w, det_h), detect_fps = detector.get()

        # ==================================================
        # SESUAIKAN DENGAN LAYAR (sebelum menggambar)
        # ==================================================

        display_frame = resize_for_screen(frame)

        disp_h, disp_w = display_frame.shape[:2]

        draw_boxes(
            display_frame,
            boxes,
            disp_w / det_w,
            disp_h / det_h
        )

        # ==================================================
        # HITUNG FPS TAMPILAN
        # ==================================================

        current_time = time.perf_counter()

        elapsed_time = current_time - previous_time
        previous_time = current_time

        if elapsed_time > 0:

            instant = 1 / elapsed_time

            display_fps = (
                instant if display_fps == 0
                else 0.9 * display_fps + 0.1 * instant
            )

        info = [
            f"FPS: {display_fps:.1f}",
            f"Deteksi/detik: {detect_fps:.1f}",
            f"Objects: {len(boxes)}",
            f"Profil: {SETTINGS['profile']} ({imgsz}px)",
        ]

        if is_file:
            info.append(f"Frame dilewati: {stats['skipped']}")

        info.append("Q = Quit | S = Snapshot")

        put_info(display_frame, info)

        if show_window:
            cv2.imshow(window_name, display_frame)

        stats["shown"] += 1

        # ==================================================
        # JEDA AGAR TIDAK LEBIH CEPAT DARI VIDEO ASLI
        # ==================================================

        if is_file:

            due_time = start_time + frame_index / source_fps

            wait_ms = int(
                (due_time - time.perf_counter()) * 1000
            )

            wait_ms = max(1, wait_ms)

        else:
            wait_ms = 1

        # ==================================================
        # KEYBOARD
        # ==================================================

        key = cv2.waitKey(wait_ms) & 0xFF

        # Q = keluar
        if key == ord("q"):
            break

        # S = simpan snapshot (resolusi asli)
        elif key == ord("s"):

            snapshot = frame.copy()

            draw_boxes(
                snapshot,
                boxes,
                width / det_w,
                height / det_h
            )

            filename = time.strftime(
                "snapshot_%Y%m%d_%H%M%S.jpg"
            )

            output_path = os.path.join(
                RESULT_FOLDER,
                filename
            )

            cv2.imwrite(output_path, snapshot)

            stats["snapshots"] += 1

            print(
                f"Snapshot disimpan: {output_path}"
            )

        # Jendela ditutup dengan tombol X
        try:
            if cv2.getWindowProperty(
                window_name, cv2.WND_PROP_VISIBLE
            ) < 1:
                break
        except cv2.error:
            break

    stats["seconds"] = time.perf_counter() - start_time
    stats["detect_fps"] = detector.get()[2]

    detector.stop()

    capture.release()

    cv2.destroyAllWindows()

    return stats


# ==========================================================
# FUNGSI DETEKSI FOTO
# ==========================================================

def detect_image():

    image_path = input(
        "Masukkan lokasi foto: "
    ).strip().strip('"')

    if not os.path.exists(image_path):

        print("File foto tidak ditemukan.")
        return

    print("\nMemproses foto...")

    start = time.perf_counter()

    results = model.predict(
        source=image_path,
        imgsz=PHOTO_IMG_SIZE,
        conf=PHOTO_CONF,
        iou=IOU,
        augment=PHOTO_TTA,
        device="cpu",
        verbose=False
    )

    result = results[0]

    duration = time.perf_counter() - start

    # ======================================================
    # JUMLAH OBJEK
    # ======================================================

    object_count = len(result.boxes)

    print(
        f"Jumlah objek terdeteksi: {object_count} "
        f"({duration:.1f} detik)"
    )

    # Rincian per kelas
    names = result.names

    summary = Counter(
        names[int(c)] for c in result.boxes.cls.tolist()
    )

    for name, total in summary.most_common():
        print(f"  - {name}: {total}")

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
# FUNGSI DETEKSI VIDEO (REAL-TIME, KECEPATAN ASLI)
# ==========================================================

def detect_video_realtime(video_path):

    capture = cv2.VideoCapture(video_path)

    if not capture.isOpened():

        print("Video tidak dapat dibuka.")
        return

    print("\nMemproses video...")
    print("Tekan Q untuk menghentikan.")

    stats = run_realtime(
        capture,
        "YOLOv8n - Deteksi Video",
        is_file=True
    )

    print(
        f"Selesai. Durasi putar {stats['seconds']:.1f} detik, "
        f"{stats['skipped']} frame dilewati agar sesuai "
        f"kecepatan asli."
    )


# ==========================================================
# FUNGSI DETEKSI VIDEO (PROSES SEMUA FRAME & SIMPAN)
# ==========================================================

def detect_video_save(video_path):

    capture = cv2.VideoCapture(video_path)

    if not capture.isOpened():

        print("Video tidak dapat dibuka.")
        return

    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = capture.get(cv2.CAP_PROP_FPS)
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

    if not fps or fps < 1 or fps > 120:
        fps = 30.0

    output_path = os.path.join(
        RESULT_FOLDER,
        "hasil_video.mp4"
    )

    writer = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    print("\nMemproses SEMUA frame (lebih akurat, tidak real-time).")
    print("Tekan Ctrl+C untuk berhenti dan menyimpan bagian yang sudah jadi.")

    start = time.perf_counter()
    count = 0

    try:

        while True:

            ret, frame = capture.read()

            if not ret:
                break

            result = model.predict(
                source=frame,
                imgsz=SETTINGS["imgsz"],
                conf=SETTINGS["conf"],
                iou=IOU,
                max_det=MAX_DET,
                device="cpu",
                verbose=False
            )[0]

            boxes = extract_boxes(result)

            draw_boxes(frame, boxes)

            writer.write(frame)

            count += 1

            if count % 15 == 0:

                elapsed = time.perf_counter() - start
                speed = count / elapsed

                if total > 0:
                    remaining = (total - count) / speed
                    print(
                        f"\rFrame {count}/{total} "
                        f"({speed:.1f} fps, sisa ~{remaining:.0f} detik)   ",
                        end="",
                        flush=True
                    )

    except KeyboardInterrupt:

        print("\nDihentikan oleh pengguna.")

    capture.release()
    writer.release()

    print(f"\nHasil disimpan di: {output_path}")


# ==========================================================
# MENU VIDEO
# ==========================================================

def detect_video():

    video_path = input(
        "Masukkan lokasi video: "
    ).strip().strip('"')

    if not os.path.exists(video_path):

        print("File video tidak ditemukan.")
        return

    print()
    print("1. Tampilkan real-time (lancar, kecepatan asli)")
    print("2. Proses semua frame & simpan ke file (paling akurat)")

    mode = input("Pilih mode (1-2, Enter = 1): ").strip()

    if mode == "2":
        detect_video_save(video_path)
    else:
        detect_video_realtime(video_path)


# ==========================================================
# FUNGSI WEBCAM / CCTV REAL-TIME
# ==========================================================

def detect_webcam():

    print("\nMembuka kamera...")

    # DirectShow membuka kamera jauh lebih cepat di Windows
    if os.name == "nt":
        camera = cv2.VideoCapture(1, cv2.CAP_DSHOW)
    else:
        camera = cv2.VideoCapture(1)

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

    camera.set(
        cv2.CAP_PROP_FOURCC,
        cv2.VideoWriter_fourcc(*"MJPG")
    )

    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    print("Kamera berhasil dibuka.")
    print("Tekan Q untuk keluar.")
    print("Tekan S untuk menyimpan snapshot.")

    run_realtime(
        camera,
        "CCTV Object Detection - YOLOv8n",
        is_file=False
    )

    print("Kamera ditutup.")


# ==========================================================
# MENU PROFIL PERFORMA
# ==========================================================

def choose_profile():

    print()
    print(
        f"Profil aktif: {SETTINGS['profile']} "
        f"(imgsz={SETTINGS['imgsz']}, conf={SETTINGS['conf']})"
    )
    print()
    print("1. Otomatis (uji kecepatan CPU)")
    print("2. Hemat    - untuk PC / laptop lambat")
    print("3. Seimbang - kecepatan dan akurasi sedang")
    print("4. Akurat   - untuk PC / laptop yang cukup kuat")
    print("5. Kembali")

    choice = input("Pilih (1-5): ").strip()

    if choice == "1":
        auto_select_profile()

    elif choice in ("2", "3", "4"):

        name = {
            "2": "hemat",
            "3": "seimbang",
            "4": "akurat",
        }[choice]

        apply_profile(name)

        print(f"Profil '{name}' dipakai.")

    else:
        return

    # Opsional: atur confidence manual
    value = input(
        f"Confidence manual 0.05-0.95 "
        f"(Enter = {SETTINGS['conf']}): "
    ).strip()

    if value:

        try:
            SETTINGS["conf"] = min(
                max(float(value), 0.05), 0.95
            )
        except ValueError:
            print("Nilai tidak valid, memakai bawaan profil.")


# ==========================================================
# MENU UTAMA
# ==========================================================

def main():

    load_model()

    auto_select_profile()

    while True:

        print()
        print("=" * 50)
        print("       SISTEM OBJECT DETECTION")
        print("              YOLOv8n")
        print("=" * 50)

        print(
            f"Profil: {SETTINGS['profile']} "
            f"({SETTINGS['imgsz']}px, conf {SETTINGS['conf']})"
        )
        print("-" * 50)

        print("1. Deteksi Foto")
        print("2. Deteksi Video")
        print("3. Deteksi Webcam / CCTV")
        print("4. Profil Performa")
        print("5. Keluar")

        print("=" * 50)

        choice = input(
            "Pilih menu (1-5): "
        ).strip()

        if choice == "1":

            detect_image()

        elif choice == "2":

            detect_video()

        elif choice == "3":

            detect_webcam()

        elif choice == "4":

            choose_profile()

        elif choice == "5":

            print("Program selesai.")
            break

        else:

            print("Pilihan tidak valid.")


# ==========================================================
# PROGRAM UTAMA
# ==========================================================

if __name__ == "__main__":
    main()
