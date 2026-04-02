from ultralytics import YOLO

# 1. Cargar tu archivo de pesos (el "cerebro" de la red)
model = YOLO("best.pt")

# 2. Imprimir el diccionario exacto de objetos que aprendió a detectar
print("Este modelo fue entrenado para detectar las siguientes clases:")
print(model.names)
