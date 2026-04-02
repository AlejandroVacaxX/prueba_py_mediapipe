import cv2
import mediapipe as mp

# Solo importamos estos
mp_drawing = mp.solutions.drawing_utils
mp_face_mesh = mp.solutions.face_mesh

video = cv2.VideoCapture(0)

with mp_face_mesh.FaceMesh(min_detection_confidence = 0.5,
                           min_tracking_confidence = 0.5) as face_mesh:
    

    while True:
        ret, image = video.read()
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        results = face_mesh.process(image)
        #print(results)
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        
        cv2.imshow("Face Mash", image)
        k = cv2.waitKey(1)
        if k == ord("q"):
            break
    video.release()
    cv2.destroyAllWindows()