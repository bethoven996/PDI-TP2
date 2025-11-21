import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# Este script:
# - Recorre las imágenes "img*.png" de la carpeta "data"
# - Detecta la patente (aproximadamente)
# - La recorta y la muestra


if __name__ == "__main__":

    # 1) Busco la carpeta "data" y las imágenes que empiezan con "img"
    carpeta_actual = os.getcwd()
    carpeta_data = os.path.join(carpeta_actual, "data")
    archivos = os.listdir(carpeta_data)

    imagenes = [f for f in archivos if f.startswith("img")]  # ej: img1.png, img2.png, etc.

    for nombre_img in imagenes:
        print(f"Procesando: {nombre_img}")

        # 2) Leo la imagen
        ruta_img = os.path.join(carpeta_data, nombre_img)
        img = cv2.imread(ruta_img)

        if img is None:
            print(f"No se pudo leer {nombre_img}")
            continue

        # 3) Paso a escala de grises
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # 4) Aplico Top-Hat para resaltar regiones claras sobre fondo más oscuro
        se = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 7))
        img_top_hat = cv2.morphologyEx(img_gray, cv2.MORPH_TOPHAT, se)

        # 5) Normalizo la imagen Top-Hat a rango 0–255
        img_top_hat_norm = cv2.normalize(
            img_top_hat, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U
        )

        # 6) Umbralado binario (blanco/negro)
        _, img_thresh = cv2.threshold(img_top_hat_norm, 100, 255, cv2.THRESH_BINARY)

        # 7) Componentes conectadas
        # stats: para cada componente -> [x, y, w, h, area]
        connectivity = 10
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            img_thresh, connectivity, cv2.CV_32S
        )

        # 8) Filtro las componentes que podrían ser letras según:
        #    - relación de aspecto (alto/ancho)
        #    - área
        aspect_min = 1.3
        aspect_max = 5.0
        area_min = 15
        area_max = 150

        candidatos = []  # posibles letras
        for st in stats:
            x = st[0]
            y = st[1]
            w = st[2]
            h = st[3]
            area = st[4]

            if w > 0:
                aspect_ratio = float(h) / float(w)
            else:
                aspect_ratio = 0

            if aspect_min <= aspect_ratio <= aspect_max and area_min <= area <= area_max:
                candidatos.append(st)

        # 9) De esos candidatos, busco los que estén cerca entre sí
        #    (alineados como letras de la patente)
        letras = []
        for i in range(len(candidatos)):
            for j in range(len(candidatos)):
                if i == j:
                    continue

                st_i = candidatos[i]
                st_j = candidatos[j]

                dx = abs(st_i[0] - st_j[0])  # diferencia en x
                dy = abs(st_i[1] - st_j[1])  # diferencia en y

                # Si están cerca horizontalmente y casi a la misma altura,
                # supongo que son letras vecinas
                if dx <= 20 and dy <= 5:
                    letras.append(st_i)
                    letras.append(st_j)

        # 10) Si no encontré letras, no puedo armar la patente
        if len(letras) == 0:
            print(f"No se detectó patente en {nombre_img}")
            continue

        # 11) A partir de las letras detectadas, armo un rectángulo grande
        #     que encierra toda la patente
        x_min = min(st[0] for st in letras)
        y_min = min(st[1] for st in letras)
        x_max = max(st[0] + st[2] for st in letras)
        y_max = max(st[1] + st[3] for st in letras)

        # 12) Recorte de la patente (segmentación)
        patente_recorte = img_gray[y_min:y_max, x_min:x_max]

        # 13) Dibujo el rectángulo sobre la imagen original (en escala de grises)
        img_vis = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)
        cv2.rectangle(img_vis, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)

        # 14) Muestro resultados
        plt.figure(figsize=(10, 4))
        plt.suptitle(f"Patente detectada - {nombre_img}")

        plt.subplot(1, 2, 1)
        plt.imshow(img_vis, cmap="gray")
        plt.title("Patente detectada")
        plt.xticks([]), plt.yticks([])

        plt.subplot(1, 2, 2)
        plt.imshow(patente_recorte, cmap="gray")
        plt.title("Patente segmentada")
        plt.xticks([]), plt.yticks([])

        plt.tight_layout()
        plt.show(block=True)
