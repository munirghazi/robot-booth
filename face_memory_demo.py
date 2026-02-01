import cv2
import os

KNOWN_FACES_DIR = "known_faces"

# Make sure known_faces folder exists
os.makedirs(KNOWN_FACES_DIR, exist_ok=True)

# Load known faces as images (convert to RGB for consistency)
known_faces = {}
for filename in os.listdir(KNOWN_FACES_DIR):
    if filename.endswith(".jpg") or filename.endswith(".png"):
        name = os.path.splitext(filename)[0]
        img_path = os.path.join(KNOWN_FACES_DIR, filename)
        img = cv2.imread(img_path)
        if img is not None:
            rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            known_faces[name] = rgb_img

# Initialize camera
cap = cv2.VideoCapture(0)
face_cascade = cv2.CascadeClassifier(
    "models/haarcascade_frontalface_default.xml"
)

if not cap.isOpened():
    print("❌ Cannot access camera")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=5,
        minSize=(80, 80)
    )

    for (x, y, w, h) in faces:
        # Draw rectangle around detected face
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # Crop the face region for matching
        face_img = frame[y:y + h, x:x + w]
        rgb_face = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)

        # Placeholder: match against known faces
        matched_name = "Unknown / Demo"

        # Simple matching by shape/size/color (replace later with real recognition)
        for name, known_face in known_faces.items():
            if abs(known_face.shape[0] - rgb_face.shape[0]) < 50 and \
               abs(known_face.shape[1] - rgb_face.shape[1]) < 50:
                matched_name = name
                break

        # Display name above face
        cv2.putText(frame, matched_name, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    cv2.imshow("Robot Face Memory Demo", frame)

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
