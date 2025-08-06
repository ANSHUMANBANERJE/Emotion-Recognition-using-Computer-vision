import sys
import time
import cv2
from keras.models import model_from_json
import numpy as np

sys.stdout.reconfigure(encoding='utf-8')

json_file = open("emotiondetector.json", "r")
model_json = json_file.read()
json_file.close()
model = model_from_json(model_json)
model.load_weights("emotiondetector.h5")

haar_file = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
face_cascade = cv2.CascadeClassifier(haar_file)

def extract_features(image):
    feature = np.array(image)
    feature = feature.reshape(1, 48, 48, 1)
    return feature / 255.0


webcam = cv2.VideoCapture(0)
labels = {0: 'angry', 1: 'disgust', 2: 'fear', 3: 'happy', 4: 'neutral', 5: 'sad', 6: 'surprise'}

fps_start_time = time.time()
frame_count = 0

while True:
    ret, im = webcam.read()
    if not ret:
        break

    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (p, q, r, s) in faces:
        image = gray[q:q+s, p:p+r]
        cv2.rectangle(im, (p, q), (p+r, q+s), (255, 0, 0), 2)
        image = cv2.resize(image, (48, 48))
        img = extract_features(image)
        pred = model.predict(img)

        prediction_label = labels[pred.argmax()]
        confidence = np.max(pred) * 100  # Convert to percentage

        
        cv2.putText(im, f'{prediction_label} ({confidence:.2f}%)', (p-10, q-10), 
                    cv2.FONT_HERSHEY_COMPLEX_SMALL, 0.8, (0, 0, 255), 2)


    frame_count += 1
    elapsed_time = time.time() - fps_start_time
    if elapsed_time > 1.0: 
        fps = frame_count / elapsed_time
        cv2.putText(im, f'FPS: {fps:.2f}', (10, 30), 
                    cv2.FONT_HERSHEY_COMPLEX_SMALL, 1, (0, 255, 0), 2)
        fps_start_time = time.time()
        frame_count = 0

    cv2.imshow("Output", im)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
webcam.release()
cv2.destroyAllWindows()