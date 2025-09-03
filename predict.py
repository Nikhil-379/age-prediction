import cv2
from deepface import DeepFace

image_path = "my_image3.jpg" 
try:
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Could not read the image file at {image_path}")
        exit()
except Exception as e:
    print(f"An error occurred: {e}")
    exit()
try:
  
    predictions = DeepFace.analyze(
        img_path = image_path, 
        actions = ['age', 'gender', 'emotion', 'race'],
        detector_backend = 'retinaface'
    )
    face_data = predictions[0]

    age = face_data['age']
    gender = face_data['dominant_gender']
    face_region = face_data['region']
    emotion = face_data['dominant_emotion']
    race = face_data['dominant_race']

    print(f"Predicted Age: {age}")
    print(f"Predicted Gender: {gender}")
    print(f"Predicted Emotion: {emotion}")
    print(f"Predicted Race: {race}")
    print("--------------------------")

    x, y, w, h = face_region['x'], face_region['y'], face_region['w'], face_region['h']
    cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)

    label1 = f"Age: {age}, Gender: {gender}"
    label2 = f"Emotion: {emotion}, Race: {race}"

    cv2.putText(image, label1, (x, y - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.putText(image, label2, (x, y - 45), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow("Multi-Prediction", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

except Exception as e:
    print(f"Could not analyze the image. Is there a face in the picture? Error: {e}")