import cv2

# Cargar video o cámara
cap = cv2.VideoCapture(1) # 0 para webcam

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    # 1. Dimensiones del frame
    height, width, _ = frame.shape
    text = "Texto Centrado"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 3.5
    thickness = 5
    color = (255, 255, 255) # Blanco

    # 2. Calcular el tamaño del texto
    text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
    text_width, text_height = text_size

    # 3. Calcular la posición x,y para centrar
    x = (width - text_width) // 2
    y = (height + text_height) // 4

    # 4. Poner el texto en el frame
    cv2.putText(frame, text, (x, y), font, font_scale, color, thickness, cv2.LINE_AA)

    cv2.imshow('Video Centrado', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()
