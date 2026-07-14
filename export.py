from ultralytics import YOLO

model = YOLO(r"C:\Users\krish\OneDrive\Desktop\Computer Vision\runs\detect\runs\FaceMask_v1-10\weights\best.pt")

model.export(format="onnx")