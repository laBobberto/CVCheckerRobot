import cv2


def find_available_cameras():
    print("Finding available cameras...")
    available_cameras = []
    for i in range(10):
        cap = cv2.VideoCapture(i)

        if cap.isOpened():
            print(f"Camera: {i}")
            available_cameras.append(i)
            cap.release()

    if not available_cameras:
        print("Camera not found.")
    else:
        print(f"\nAvailable cams: {available_cameras}")


if __name__ == "__main__":
    find_available_cameras()