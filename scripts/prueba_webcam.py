from pathlib import Path
import time
import urllib.request
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# 1. CONFIGURACIÓN DE MEDIAPIPE HAND LANDMARKER
ROOT_DIR = Path(__file__).resolve().parent.parent
MODELO_MANOS = ROOT_DIR / "models" / "hand_landmarker.task"
if not MODELO_MANOS.exists():
    MODELO_MANOS.parent.mkdir(parents=True, exist_ok=True)
    print(f"Descargando modelo en {MODELO_MANOS}...")
    url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    urllib.request.urlretrieve(url, str(MODELO_MANOS))

base_options = python.BaseOptions(model_asset_path=str(MODELO_MANOS))
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5,
)
detector_manos = vision.HandLandmarker.create_from_options(options)

# 2. GEOMETRÍA CALIBRADA DEL TAPETE A4 (PLANO RECTIFICADO 1000 x 700 px)
ANCHO_TAPETE = 1000
ALTO_TAPETE = 700
MARGEN_OCLUSION = 60  # [-60..1060, -60..760]

# Coordenadas de las 4 esquinas negras de cada marcador ArUco (IDs 0, 1, 2, 3)
PUNTOS_ARUCO_DESTINO = {
    0: np.array([[45, 45], [145, 45], [145, 145], [45, 145]], dtype=np.float32),
    1: np.array([[855, 45], [955, 45], [955, 145], [855, 145]], dtype=np.float32),
    2: np.array([[855, 555], [955, 555], [955, 655], [855, 655]], dtype=np.float32),
    3: np.array([[45, 555], [145, 555], [145, 655], [45, 655]], dtype=np.float32),
}

ZONAS = {
    "MAZO ROBO":  {"tipo": "rect",   "box": (120, 190, 345, 525), "color": (180, 180, 180)},
    "DESCARTE":   {"tipo": "rect",   "box": (410, 190, 635, 525), "color": (255, 255, 255)},
    "BOTON UNO!": {"tipo": "circle", "centro": (785, 270), "radio": 75, "color": (0, 215, 255)},
    "ROJO":       {"tipo": "rect",   "box": (695, 380, 775, 445), "color": (40, 40, 220)},
    "AZUL":       {"tipo": "rect",   "box": (795, 380, 875, 445), "color": (220, 110, 30)},
    "VERDE":      {"tipo": "rect",   "box": (695, 460, 775, 525), "color": (50, 190, 50)},
    "AMARILLO":   {"tipo": "rect",   "box": (795, 460, 875, 525), "color": (30, 210, 230)},
}
ROI_YOLO_DESCARTE = (380, 145, 665, 570)  # Recorte ampliado para YOLO

# Detector ArUco compatible con OpenCV 4.7+ y versiones anteriores
aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
aruco_params = (
    cv2.aruco.DetectorParameters()
    if hasattr(cv2.aruco, "DetectorParameters")
    else cv2.aruco.DetectorParameters_create()
)
aruco_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
try:
    aruco_detector = cv2.aruco.ArucoDetector(aruco_dict, aruco_params)
    usar_nuevo_api = True
except AttributeError:
    usar_nuevo_api = False


def detectar_aruco(gris):
    if usar_nuevo_api:
        return aruco_detector.detectMarkers(gris)
    return cv2.aruco.detectMarkers(gris, aruco_dict, parameters=aruco_params)


def crear_carta_virtual_prueba():
    """Crea un sprite 2D de prueba (7 Azul) de 225x335 px para simular a la IA."""
    carta = np.full((335, 225, 3), (210, 100, 20), dtype=np.uint8)
    cv2.rectangle(carta, (8, 8), (217, 327), (255, 255, 255), 8)
    cv2.ellipse(carta, (112, 167), (75, 115), 25, 0, 360, (255, 255, 255), -1)
    cv2.putText(carta, "7", (78, 205), cv2.FONT_HERSHEY_DUPLEX, 3.5, (210, 100, 20), 8)
    cv2.putText(carta, "7", (22, 55), cv2.FONT_HERSHEY_DUPLEX, 1.1, (255, 255, 255), 3)
    cv2.putText(carta, "IA", (165, 310), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return carta


def abrir_camara(indice):
    cap = cv2.VideoCapture(indice, cv2.CAP_DSHOW)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        ok, _ = cap.read()
        if not ok:
            cap.release()
    return cap


def aplicar_exposicion(cap, auto_exp, exp_val):
    if auto_exp:
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)
        cap.set(cv2.CAP_PROP_AUTO_WB, 1)
    else:
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
        cap.set(cv2.CAP_PROP_AUTO_WB, 0)
        cap.set(cv2.CAP_PROP_EXPOSURE, exp_val)


def calcular_homografia(detectados):
    src = np.vstack([detectados[k] for k in sorted(detectados.keys())]).astype(np.float32)
    dst = np.vstack([PUNTOS_ARUCO_DESTINO[k] for k in sorted(detectados.keys())]).astype(np.float32)
    H_nueva, _ = cv2.findHomography(src, dst)
    return H_nueva



# 3. BUCLE PRINCIPAL DE PRUEBA EN TIEMPO REAL
cam_idx = 1
cap = abrir_camara(cam_idx)
if not cap.isOpened():
    cam_idx = 0
    cap = abrir_camara(cam_idx)
if not cap.isOpened():
    detector_manos.close()
    raise RuntimeError("No se pudo abrir ninguna webcam (índices 1 y 0).")

auto_exp = False
exp_inicial = cap.get(cv2.CAP_PROP_EXPOSURE)
exp_val = float(exp_inicial) - 1.0 if np.isfinite(exp_inicial) and exp_inicial != 0 else -6.0
aplicar_exposicion(cap, auto_exp, exp_val)

carta_ia_demo = crear_carta_virtual_prueba()
H_ultima = None
mostrar_carta_ar = True
ultimo_ts_ms = 0

print("Controles activos:")
print("  [c]       Alternar cámara (1 <-> 0)")
print("  [+/-]     Ajustar exposición manual")
print("  [e]       Alternar autoexposición + auto-WB")
print("  [a]       Mostrar / ocultar carta virtual AR de prueba")
print("  [r]       Reiniciar matriz de homografía guardada")
print("  [q / ESC] Salir")

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h_cam, w_cam = frame.shape[:2]
        gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # BLOQUE A: DETECCIÓN ARUCO Y MANOS 
        corners, ids, _ = detectar_aruco(gris)
        detectados = {}
        if ids is not None:
            cv2.aruco.drawDetectedMarkers(frame, corners, ids)
            for i, marker_id in enumerate(ids.flatten()):
                if marker_id in PUNTOS_ARUCO_DESTINO:
                    detectados[int(marker_id)] = corners[i][0]

        arucos_visibles = len(detectados)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts_ms = max(int(time.monotonic() * 1000), ultimo_ts_ms + 1)
        ultimo_ts_ms = ts_ms
        res_manos = detector_manos.detect_for_video(mp_img, ts_ms)

        manos_cam = []
        if res_manos.hand_landmarks:
            for lm in res_manos.hand_landmarks:
                pts = np.array([[p.x * w_cam, p.y * h_cam] for p in lm], dtype=np.float32)
                manos_cam.append(pts)
                cv2.circle(frame, (int(pts[8][0]), int(pts[8][1])), 10, (0, 255, 255), -1)

        # BLOQUE B: ACTUALIZACIÓN ESTABLE DE H_ultima
        mano_en_tablero = False
        if H_ultima is not None:
            for pts in manos_cam:
                pts_cen = cv2.perspectiveTransform(pts.reshape(-1, 1, 2), H_ultima).reshape(-1, 2)
                if np.any(
                    (pts_cen[:, 0] >= -MARGEN_OCLUSION)
                    & (pts_cen[:, 0] <= ANCHO_TAPETE + MARGEN_OCLUSION)
                    & (pts_cen[:, 1] >= -MARGEN_OCLUSION)
                    & (pts_cen[:, 1] <= ALTO_TAPETE + MARGEN_OCLUSION)
                ):
                    mano_en_tablero = True
                    break

            if arucos_visibles == 4 and not mano_en_tablero:
                H_nueva = calcular_homografia(detectados)
                if H_nueva is not None:
                    H_ultima = H_nueva
        elif arucos_visibles == 4:
            H_nueva = calcular_homografia(detectados)
            if H_nueva is not None:
                H_ultima = H_nueva

        # BLOQUE C: RECTIFICACIÓN, ZONAS, ANTI-OCLUSIÓN Y AR
        zona_activa = None
        if H_ultima is not None:
            cenital = cv2.warpPerspective(frame, H_ultima, (ANCHO_TAPETE, ALTO_TAPETE))

            puntas_indice = []
            for pts in manos_cam:
                pts_cen = cv2.perspectiveTransform(pts.reshape(-1, 1, 2), H_ultima).reshape(-1, 2)
                if np.any(
                    (pts_cen[:, 0] >= -MARGEN_OCLUSION)
                    & (pts_cen[:, 0] <= ANCHO_TAPETE + MARGEN_OCLUSION)
                    & (pts_cen[:, 1] >= -MARGEN_OCLUSION)
                    & (pts_cen[:, 1] <= ALTO_TAPETE + MARGEN_OCLUSION)
                ):
                    mano_en_tablero = True
                puntas_indice.append((int(pts_cen[8][0]), int(pts_cen[8][1])))

            # Marco cian de la ROI ampliada para YOLO
            rx1, ry1, rx2, ry2 = ROI_YOLO_DESCARTE
            cv2.rectangle(cenital, (rx1, ry1), (rx2, ry2), (255, 255, 0), 2)
            cv2.putText(cenital, "ROI YOLO", (rx1, ry1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

            # Comprobar colisión de la punta del índice con cada zona
            for nombre, cfg in ZONAS.items():
                tocando = False
                if cfg["tipo"] == "rect":
                    x1, y1, x2, y2 = cfg["box"]
                    if any(x1 <= dx <= x2 and y1 <= dy <= y2 for dx, dy in puntas_indice):
                        tocando = True
                        zona_activa = nombre
                    grosor = 6 if tocando else 2
                    color_borde = (0, 255, 0) if tocando else cfg["color"]
                    cv2.rectangle(cenital, (x1, y1), (x2, y2), color_borde, grosor)
                    cv2.putText(cenital, nombre, (x1 + 8, y1 - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color_borde, 2)
                elif cfg["tipo"] == "circle":
                    cx, cy = cfg["centro"]
                    r = cfg["radio"]
                    if any(np.hypot(dx - cx, dy - cy) <= r for dx, dy in puntas_indice):
                        tocando = True
                        zona_activa = nombre
                    grosor = 6 if tocando else 3
                    color_borde = (0, 255, 0) if tocando else cfg["color"]
                    cv2.circle(cenital, (cx, cy), r, color_borde, grosor)
                    cv2.putText(cenital, "UNO!", (cx - 40, cy + 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, color_borde, 2)

            for dedo_cenital in puntas_indice:
                cv2.circle(cenital, dedo_cenital, 10, (0, 255, 0), -1)

            # Proyección AR inversa (H^-1) con máscara explícita del rectángulo DESCARTE
            if mostrar_carta_ar and not mano_en_tablero:
                try:
                    H_inv = np.linalg.inv(H_ultima)
                    lienzo_ar = np.zeros((ALTO_TAPETE, ANCHO_TAPETE, 3), dtype=np.uint8)
                    mask_tapete = np.zeros((ALTO_TAPETE, ANCHO_TAPETE), dtype=np.uint8)
                    x1, y1, x2, y2 = ZONAS["DESCARTE"]["box"]
                    lienzo_ar[y1:y2, x1:x2] = carta_ia_demo
                    mask_tapete[y1:y2, x1:x2] = 255

                    ar_inclinado = cv2.warpPerspective(lienzo_ar, H_inv, (w_cam, h_cam))
                    mask_ar = cv2.warpPerspective(mask_tapete, H_inv, (w_cam, h_cam)) > 127
                    frame[mask_ar] = ar_inclinado[mask_ar]
                except np.linalg.LinAlgError:
                    pass

            cv2.imshow("SmartUNO - Tablero Rectificado (1000x700)", cenital)

        # BLOQUE D: TELEMETRÍA EN PANTALLA (HUD)
        cv2.rectangle(frame, (10, 10), (620, 136), (25, 25, 25), -1)
        modo_exp = "AUTO" if auto_exp else f"MANUAL ({exp_val:.1f})"
        cv2.putText(frame, f"Cam: {cam_idx} | ArUcos: {arucos_visibles}/4 | Exp: {modo_exp}",
                    (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        if H_ultima is None:
            cv2.putText(frame, "Buscando las 4 esquinas ArUco...",
                        (20, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 180, 255), 2)
        elif mano_en_tablero:
            cv2.putText(frame, f"ANTI-OCLUSION ACTIVO | Zona: {zona_activa or 'Ninguna'}",
                        (20, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 80, 255), 2)
        else:
            estado_h = "ACTIVA" if arucos_visibles == 4 else "CONGELADA"
            cv2.putText(frame, f"TABLERO DESPEJADO | H: {estado_h}",
                        (20, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 230, 0), 2)

        cv2.putText(frame, "[c] Cam | [+/-] Exp | [e] AutoExp | [a] AR | [r] ResetH | [q/ESC] Salir",
                    (20, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (190, 190, 190), 1)

        cv2.imshow("SmartUNO - Camara AR (Live)", frame)

        tecla = cv2.waitKey(1) & 0xFF
        if tecla in (27, ord("q")):
            break
        elif tecla == ord("c"):
            anterior = cam_idx
            cap.release()
            nuevo = 1 if cam_idx == 0 else 0
            cap_prueba = abrir_camara(nuevo)
            if cap_prueba.isOpened():
                cam_idx, cap = nuevo, cap_prueba
            else:
                cap = abrir_camara(anterior)
            aplicar_exposicion(cap, auto_exp, exp_val)
            H_ultima = None
        elif tecla in (ord("+"), ord("="), ord("]")):
            auto_exp = False
            exp_val = float(np.clip(exp_val + 1.0, -13.0, 0.0))
            aplicar_exposicion(cap, auto_exp, exp_val)
        elif tecla in (ord("-"), ord("_"), ord("[")):
            auto_exp = False
            exp_val = float(np.clip(exp_val - 1.0, -13.0, 0.0))
            aplicar_exposicion(cap, auto_exp, exp_val)
        elif tecla == ord("e"):
            auto_exp = not auto_exp
            aplicar_exposicion(cap, auto_exp, exp_val)
        elif tecla == ord("a"):
            mostrar_carta_ar = not mostrar_carta_ar
        elif tecla == ord("r"):
            H_ultima = None
finally:
    cap.release()
    detector_manos.close()
    cv2.destroyAllWindows()
