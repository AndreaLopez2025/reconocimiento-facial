import cv2
import os

def asegurar_directorio(ruta):
    if not os.path.exists(ruta):
        os.makedirs(ruta)

def capturar_rostros(nombre_persona, carpeta_base='data', max_fotos=30):
    ruta_persona = os.path.join(carpeta_base, nombre_persona)
    asegurar_directorio(ruta_persona)

    cap = cv2.VideoCapture(0)

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )

    contador = 0
    print("Presiona 's' para guardar una foto, 'q' para salir.")
    print(f"Las fotos se guardarán en: {ruta_persona}")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("No se pudo leer la cámara.")
            break

        gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        caras = face_cascade.detectMultiScale(gris, 1.3, 5)

        for (x, y, w, h) in caras:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

        cv2.imshow("Captura de rostros", frame)

        tecla = cv2.waitKey(1) & 0xFF

        if tecla == ord('s'):
            if len(caras) > 0:
                (x, y, w, h) = caras[0]
                rostro = gris[y:y+h, x:x+w]
                nombre_archivo = os.path.join(
                    ruta_persona, f"{nombre_persona}_{contador:03d}.jpg"
                )
                cv2.imwrite(nombre_archivo, rostro)
                contador += 1
                print(f"Foto guardada: {nombre_archivo} ({contador}/{max_fotos})")
                if contador >= max_fotos:
                    print("Ya se alcanzó el número máximo de fotos.")
                    break
            else:
                print("No se detectó ninguna cara, intenta acomodarte mejor.")
        elif tecla == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    nombre = input("Escribe tu nombre (sin espacios): ").strip()
    capturar_rostros(nombre_persona=nombre)
