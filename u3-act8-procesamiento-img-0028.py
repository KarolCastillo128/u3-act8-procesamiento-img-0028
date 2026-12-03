import cv2
import numpy as np

# 1. Cargar la imagen a color y en escala de grises
img = cv2.imread('aguila.jpg', cv2.IMREAD_COLOR)
if img is None:
    print("Error: No se pudo cargar 'aguila.jpg'.")
    exit()

img_gray = cv2.imread('aguila.png', cv2.IMREAD_GRAYSCALE)
cv2.imwrite('01-original.jpg', img)
cv2.imwrite('02-escala-grises.jpg', img_gray)

# 2. Aislar canales de color (Azul [0], Verde [1], Rojo [2])
img_azul = img.copy()
img_azul[:, :, 1] = 0
img_azul[:, :, 2] = 0
cv2.imwrite('03-canal-azul.jpg', img_azul)

img_verde = img.copy()
img_verde[:, :, 0] = 0
img_verde[:, :, 2] = 0
cv2.imwrite('04-canal-verde.jpg', img_verde)

img_rojo = img.copy()
img_rojo[:, :, 0] = 0
img_rojo[:, :, 1] = 0
cv2.imwrite('05-canal-rojo.jpg', img_rojo)

# 3. Detección de rostro y ojos con Haar Cascades
# Nota: Si tu entorno aún da error en CascadeClassifier, asegúrate de haber ejecutado:
# python -m pip install --force-reinstall opencv-contrib-python
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eyes_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

faces_detected = face_cascade.detectMultiScale(img_gray, scaleFactor=1.1, minNeighbors=5)
img_deteccion = img.copy()

if len(faces_detected) > 0:
    (x, y, w, h) = faces_detected[0]
    cv2.rectangle(img_deteccion, (x, y), (x + w, y + h), (0, 255, 0), 2)
    eyes = eyes_cascade.detectMultiScale(img_gray[y:y+h, x:x+w])
    for (ex, ey, ew, eh) in eyes:
        cv2.rectangle(img_deteccion, (x + ex, y + ey), (x + ex + ew, y + ey + eh), (255, 255, 255), 2)
else:
    # Respaldo si no hay rostro humano en la imagen
    h, w = img.shape[:2]
    x, y = 0, 0

cv2.imwrite('06-deteccion-rostro-ojos.jpg', img_deteccion)

# 4. Rotación (ej. 45 grados)
rows, cols = img.shape[:2]
angle = 45
M = cv2.getRotationMatrix2D((cols / 2, rows / 2), angle, 1)
img_rotated = cv2.warpAffine(img, M, (cols, rows))
cv2.imwrite('07-rotacion.jpg', img_rotated)

# 5. Recorte seguro con margen p
p = 10
y1 = max(0, y - p + 1)
y2 = min(rows, y + h + p)
x1 = max(0, x - p + 1)
x2 = min(cols, x + w + p)
img_crop = img_rotated[y1:y2, x1:x2]
cv2.imwrite('08-recorte-crop.jpg', img_crop)

# 6. Redimensionamiento (Resize a 300x300)
img_resized = cv2.resize(img, (300, 300), interpolation=cv2.INTER_LINEAR)
cv2.imwrite('09-redimensionada.jpg', img_resized)

# 7. Normalización (Min-Max entre 0 y 255)
norm_img = np.zeros((300, 300))
norm_img = cv2.normalize(img_resized, norm_img, 0, 255, cv2.NORM_MINMAX)
cv2.imwrite('10-normalizada.jpg', norm_img)

print("Todos los ejemplos del flujo se guardaron correctamente.")