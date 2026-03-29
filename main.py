import cv2
import time
import numpy as np
import os

# Suppress OpenCV warnings
os.environ['OPENCV_IO_ENABLE_JASPER'] = 'false'
os.environ['OPENCV_VIDEOIO_PRIORITY_MSMF'] = '0'

# Configurable constants
MOTION_THRESH = 25
MIN_CONTOUR_AREA = 10000
ALERT_COOLDOWN = 10  # seconds between alerts
ALERT_DELAY = 5  # seconds countdown
SIM_WIDTH, SIM_HEIGHT = 640, 480

def find_camera():
    for i in range(5):
        cap_test = cv2.VideoCapture(i)
        if cap_test.isOpened():
            ret, test_frame = cap_test.read()
            cap_test.release()
            if ret and test_frame is not None:
                print(f"Using camera index {i}")
                return i
    return None

camera_index = find_camera()
is_sim = camera_index is None

if is_sim:
    print("No camera found. Using live motion simulation.")
    cap = None
else:
    cap = cv2.VideoCapture(camera_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, SIM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, SIM_HEIGHT)

# Initial frames
frame_num = 0
ret1, frame1 = True, np.zeros((SIM_HEIGHT, SIM_WIDTH, 3), np.uint8)
ret2, frame2 = True, frame1.copy()

if not is_sim:
    ret1, frame1 = cap.read()
    if not ret1 or frame1 is None:
        print("Error: Could not read initial frame1")
        exit()
    ret2, frame2 = cap.read()
    if not ret2 or frame2 is None:
        print("Error: Could not read initial frame2")
        exit()

alert_triggered = False
last_alert_time = 0

try:
    while True:
        frame_num += 1
        if is_sim:
            # Live simulation: moving circle
            frame2 = np.zeros((SIM_HEIGHT, SIM_WIDTH, 3), np.uint8)
            x = int((frame_num * 3) % SIM_WIDTH)
            y = int((frame_num * 2) % SIM_HEIGHT)
            cv2.circle(frame2, (x, y), 50, (0, 255, 0), -1)
            ret = True
        else:
            ret, frame2 = cap.read()
            if not ret:
                print("Failed to grab frame, restarting...")
                cap.release()
                time.sleep(1)
                cap = cv2.VideoCapture(camera_index)
                continue

        # Motion detection
        diff = cv2.absdiff(frame1, frame2)
        gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (21, 21), 0)
        _, thresh = cv2.threshold(blur, MOTION_THRESH, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        motion_area = sum(cv2.contourArea(c) for c in contours if cv2.contourArea(c) > MIN_CONTOUR_AREA)

        if motion_area > 0:
            print("⚠ Motion Detected!")
            display_frame = frame2.copy()
            cv2.putText(display_frame, "MOTION DETECTED", (50, SIM_HEIGHT - 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            cv2.imshow("Camera Feed", display_frame)

            current_time = time.time()
            if current_time - last_alert_time > ALERT_COOLDOWN:
                print("⏳ Alert countdown starting...")
                alert_remaining = ALERT_DELAY
                cancelled = False
                while alert_remaining > 0:
                    if is_sim:
                        # Update sim frame for countdown
                        frame2 = np.zeros((SIM_HEIGHT, SIM_WIDTH, 3), np.uint8)
                        x = int((frame_num * 3) % SIM_WIDTH)
                        y = int((frame_num * 2) % SIM_HEIGHT)
                        cv2.circle(frame2, (x, y), 50, (0, 255, 0), -1)
                    else:
                        ret, frame2 = cap.read()
                        if not ret:
                            break

                    display_frame = frame2.copy()
                    cv2.putText(display_frame, f"ALERT in {alert_remaining:.1f}s - Press C to cancel", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                    cv2.imshow("Camera Feed", display_frame)
                    
                    key = cv2.waitKey(250)
                    if key == 27:  # ESC
                        raise KeyboardInterrupt
                    if key == ord('c') or key == ord('C'):
                        print("✅ Alert Cancelled by user")
                        cancelled = True
                        break
                    alert_remaining -= 0.25
                
                if not cancelled and alert_remaining <= 0:
                    print("🚨 ALERT SENT!")
                    last_alert_time = current_time
            alert_triggered = False
        else:
            display_frame = frame2.copy()
            cv2.imshow("Camera Feed", display_frame)

        frame1 = frame2.copy()

        key = cv2.waitKey(30)
        if key == 27:
            break

except KeyboardInterrupt:
    print("Exiting...")
except Exception as e:
    print(f"Error: {e}")

if not is_sim:
    cap.release()
cv2.destroyAllWindows()
print("Program ended.")
