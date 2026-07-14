from ultralytics import YOLO

model = YOLO(r"C:\Users\krish\OneDrive\Desktop\Computer Vision\runs\detect\runs\FaceMask_v1-10\weights\best.pt")

results = model(r"C:\Users\krish\OneDrive\Desktop\Computer Vision\week 15-16\facemaskproject\dataset\test\images\25.jpg", show=True)

print(results[0].boxes)
results[0].show()