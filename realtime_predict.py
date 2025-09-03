import cv2
from deepface import DeepFace

cap = cv2.VideoCapture(0) 

if not cap.isOpened():
    raise IOError("Cannot open webcam")

latest_results = None
frame_counter = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame_counter += 1
    if frame_counter % 30 == 0:
        try:
            results = DeepFace.analyze(frame, actions=['age', 'gender', 'emotion', 'race'], enforce_detection=False)
            if isinstance(results, list) and len(results) > 0:
                latest_results = results[0]

        except Exception as e:
            
            print(f"Error: {e}")
            latest_results = None
    if latest_results:
        try:
            face_region = latest_results['region']
            x, y, w, h = face_region['x'], face_region['y'], face_region['w'], face_region['h']

            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            age = latest_results['age']
            gender = latest_results['dominant_gender']
            emotion = latest_results['dominant_emotion']
            race = latest_results['dominant_race']

            label1 = f"Age: {age}, Gender: {gender}"
            label2 = f"Emotion: {emotion}, Race: {race}"
            cv2.putText(frame, label1, (x, y - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, label2, (x, y - 45), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        except Exception as e:
            pass

    cv2.imshow('Real-time Face Analysis', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()