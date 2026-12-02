import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

def guardar_figura_paso(ruta_salida, titulo_principal, paneles, figsize=(8, 6)):
    """
    Genera y guarda una figura de matplotlib con fondo blanco y títulos limpios.
    paneles: lista de tuplas (imagen, subtitulo, es_gris)
    """
    n = len(paneles)
    fig, axes = plt.subplots(1, n, figsize=figsize, dpi=150)
    if n == 1:
        axes = [axes]
    
    fig.suptitle(titulo_principal, fontsize=13, fontweight="bold")
    
    for ax, (img, subtitulo, es_gris) in zip(axes, paneles):
        if es_gris:
            ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        else:
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        if subtitulo:
            ax.set_title(subtitulo, fontsize=10)
        ax.axis("off")
        
    plt.tight_layout()
    plt.savefig(ruta_salida, bbox_inches="tight", facecolor="white")
    plt.close(fig)

def procesar_video_tirada(i):
    input_path = f"Videos/Iniciales/tirada_{i}.mp4"
    output_dir = f"Videos/Resultados/tirada_{i}"
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"resultado_tirada_{i}.mp4")

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"Error: No se pudo abrir el video en {input_path}")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    
    out = cv2.VideoWriter(
        output_path, 
        cv2.VideoWriter_fourcc(*'mp4v'), 
        fps, 
        (width, height)
    )

    prev_gray = None
    prev_frame_rgb = None
    estaticos_contador = 0
    UMBRAL_MOVIMIENTO = 1.5         
    FRAMES_REPOSO_MIN = 10      
    COLOR_VERDE = (0, 255, 0) # Formato BGR!!!
    
    en_reposo = False
    dados_detectados = []
    valores_dados = []
    frame_idx = 0
    pasos_guardados = False
    
    # Guardar el par de frames con el pico máximo de movimiento real
    datos_movimiento = None
    max_mov_capturado = -1.0

    print(f"Procesando: {input_path} -> Carpeta: {output_dir}")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_salida = frame.copy()
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)

        # 1. Segmentación de dados rojos con rangos HSV
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        lower_red1 = np.array([0, 40, 40])
        upper_red1 = np.array([12, 255, 255])
        lower_red2 = np.array([168, 40, 40])
        upper_red2 = np.array([180, 255, 255])

        mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
        mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
        mask_red = cv2.bitwise_or(mask1, mask2)

        # Búsqueda de contornos externos directamente sobre la máscara roja
        contours, _ = cv2.findContours(mask_red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        candidatos = []
        for c in contours:
            area = cv2.contourArea(c)
            if 300 < area < 25000:
                x, y, w, h = cv2.boundingRect(c)
                aspect_ratio = float(w) / h
                if 0.6 < aspect_ratio < 1.4:
                    candidatos.append((x, y, w, h))

        # Capturar el par de frames consecutivos con MAYOR movimiento antes del reposo
        if prev_gray is not None and prev_frame_rgb is not None and not pasos_guardados:
            diff_temp = cv2.absdiff(blur, prev_gray)
            diff_masked_temp = cv2.bitwise_and(diff_temp, diff_temp, mask=mask_red)
            mov_temp = float(np.mean(diff_masked_temp))
            
            if mov_temp > max_mov_capturado:
                max_mov_capturado = mov_temp
                separador = np.full((height, 6, 3), 255, dtype=np.uint8)
                par_mov_rgb = np.hstack([prev_frame_rgb.copy(), separador, frame_rgb.copy()])
                
                datos_movimiento = {
                    "frame_idx": frame_idx,
                    "par_rgb": par_mov_rgb,
                    "diff": diff_temp.copy(),
                    "dif_media": mov_temp
                }

        # 2. Detección de estado de reposo cuando hay exactamente 5 candidatos
        if prev_gray is not None and len(candidatos) == 5:
            diff = cv2.absdiff(blur, prev_gray)
            diff_masked = cv2.bitwise_and(diff, diff, mask=mask_red)
            movimiento = float(np.mean(diff_masked))

            if movimiento < UMBRAL_MOVIMIENTO:
                estaticos_contador += 1
            else:
                estaticos_contador = 0
                en_reposo = False

            if estaticos_contador >= FRAMES_REPOSO_MIN:
                if not en_reposo:
                    dados_detectados = candidatos
                    valores_dados = []

                    print(f"  [Reposo detectado en frame {frame_idx} para {input_path}]")
                    
                    # Guardar imágenes de pasos intermedios con títulos uniformes
                    if not pasos_guardados:
                        # 0. Diferencia entre frames consecutivos
                        fig, axes = plt.subplots(
                            1, 4, 
                            figsize=(18, 4.5), 
                            dpi=150,
                            gridspec_kw={'width_ratios': [2, 1, 2, 1]}
                        )
                        fig.suptitle(f"Tirada {i}: diferencia entre frames consecutivos", fontsize=13, fontweight="bold")

                        separador = np.full((height, 6, 3), 255, dtype=np.uint8)
                        par_rep_rgb = np.hstack([prev_frame_rgb.copy(), separador, frame_rgb.copy()])

                        f_mov = datos_movimiento["frame_idx"]
                        axes[0].imshow(datos_movimiento["par_rgb"])
                        axes[0].set_title(f"Frames {f_mov-1} | {f_mov} (movimiento)", fontsize=10)
                        axes[0].axis("off")

                        axes[1].imshow(cv2.multiply(datos_movimiento["diff"], 3), cmap="gray", vmin=0, vmax=255)
                        axes[1].set_title(f"Dif. {f_mov-1}→{f_mov}\n(media {datos_movimiento['dif_media']:.3f})", fontsize=10)
                        axes[1].axis("off")

                        axes[2].imshow(par_rep_rgb)
                        axes[2].set_title(f"Frames {frame_idx-1} | {frame_idx} (reposo)", fontsize=10)
                        axes[2].axis("off")

                        axes[3].imshow(cv2.multiply(diff, 3), cmap="gray", vmin=0, vmax=255)
                        axes[3].set_title(f"Dif. {frame_idx-1}→{frame_idx}\n(media {movimiento:.3f})", fontsize=10)
                        axes[3].axis("off")

                        plt.tight_layout()
                        plt.savefig(os.path.join(output_dir, "0_deteccion_reposo.jpg"), bbox_inches="tight", facecolor="white")
                        plt.close(fig)

                        # 1. Frame estático capturado
                        guardar_figura_paso(
                            os.path.join(output_dir, "1_frame_estatico.jpg"),
                            f"Tirada {i}: captura en estado de reposo",
                            [(frame, f"Frame {frame_idx} ({estaticos_contador} frames estáticos)", False)],
                            figsize=(6, 7)
                        )

                        # 2. Máscara HSV de color rojo
                        guardar_figura_paso(
                            os.path.join(output_dir, "2_hsv_mask_rojos.jpg"),
                            f"Tirada {i}: segmentación por color (HSV rojo)",
                            [(mask_red, "Máscara binaria de píxeles rojos", True)],
                            figsize=(6, 7)
                        )
                        
                        # 3. Detección de candidatos por área y proporción
                        frame_det = frame.copy()
                        for idx, (x, y, w, h) in enumerate(dados_detectados, 1):
                            cv2.rectangle(frame_det, (x, y), (x + w, y + h), COLOR_VERDE, 2)
                            cv2.putText(frame_det, f"Dado {idx}", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_VERDE, 2)
                        
                        guardar_figura_paso(
                            os.path.join(output_dir, "3_deteccion_candidatos.jpg"),
                            f"Tirada {i}: detección de dados",
                            [(frame_det, "5 candidatos filtrados por área y proporción", False)],
                            figsize=(6, 7)
                        )

                    # Conteo preciso de pips para cada dado
                    for idx, (x, y, w, h) in enumerate(dados_detectados, 1):
                        roi_dado = frame[y:y+h, x:x+w]
                        roi_hsv = cv2.cvtColor(roi_dado, cv2.COLOR_BGR2HSV)
                        
                        lower_white = np.array([0, 0, 160])
                        upper_white = np.array([180, 55, 255])
                        mask_pips = cv2.inRange(roi_hsv, lower_white, upper_white)
                        
                        kernel_pip = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
                        mask_pips_clean = cv2.morphologyEx(mask_pips, cv2.MORPH_OPEN, kernel_pip)
                        
                        pips_contours, _ = cv2.findContours(mask_pips_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        
                        pips_count = 0
                        roi_pips_vis = roi_dado.copy()
                        
                        margen_x = w * 0.12
                        margen_y = h * 0.12

                        for pc in pips_contours:
                            p_area = cv2.contourArea(pc)
                            if 12 < p_area < 450:
                                perimetro = cv2.arcLength(pc, True)
                                if perimetro == 0:
                                    continue
                                
                                circularidad = 4 * np.pi * (p_area / (perimetro * perimetro))
                                px, py, pw, ph = cv2.boundingRect(pc)
                                p_aspect = float(pw) / ph
                                
                                cx = px + pw / 2.0
                                cy = py + ph / 2.0
                                dentro_margen = (margen_x < cx < w - margen_x) and (margen_y < cy < h - margen_y)

                                if circularidad > 0.65 and (0.65 < p_aspect < 1.35) and dentro_margen:
                                    pips_count += 1
                                    cv2.drawContours(roi_pips_vis, [pc], -1, COLOR_VERDE, 2)
                        
                        valores_dados.append(pips_count)
                        print(f"    -> D{idx}: {pips_count} puntos")

                        # 4. Proceso individual de cada dado
                        if not pasos_guardados:
                            guardar_figura_paso(
                                os.path.join(output_dir, f"4_dado_{idx}_proceso.jpg"),
                                f"Tirada {i} - Dado {idx}: conteo de puntos ({pips_count} detectados)",
                                [
                                    (roi_dado, "1. Recorte ROI", False),
                                    (mask_pips, "2. Filtro blanco (HSV)", True),
                                    (mask_pips_clean, "3. Apertura morfológica", True),
                                    (roi_pips_vis, "4. Filtro geométrico", False)
                                ],
                                figsize=(13, 4)
                            )

                    pasos_guardados = True
                en_reposo = True
        else:
            if len(candidatos) != 5:
                estaticos_contador = 0
                en_reposo = False

        prev_gray = blur.copy()
        prev_frame_rgb = frame_rgb.copy()

        # 3. Dibujar Bounding Boxes y texto SOLO cuando los dados están en reposo
        if en_reposo and len(dados_detectados) == 5:
            for idx, ((x, y, w, h), val) in enumerate(zip(dados_detectados, valores_dados), 1):
                cv2.rectangle(frame_salida, (x, y), (x + w, y + h), COLOR_VERDE, 2)
                texto = f"D{idx}-{val}"
                cv2.putText(frame_salida, texto, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_VERDE, 2)

        out.write(frame_salida)
        frame_idx += 1

    cap.release()
    out.release()
    print(f"Tirada {i} procesada con éxito.\n")

if __name__ == "__main__":
    for i in range(1, 5):
        procesar_video_tirada(i)