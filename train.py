from ultralytics import YOLO

def main():

    model = YOLO("yolov8n.pt")

    model.train(
        data=r"C:\Users\krish\OneDrive\Desktop\Computer Vision\week 15-16\facemaskproject\dataset\data.yaml",
        epochs=50,
        imgsz=640,
        batch=16,
        device=0,
        workers=2,
        project="runs",
        name="FaceMask_v1",
        patience=20,
        save=True,
        optimizer="auto"
    )

if __name__ == "__main__":
    main()