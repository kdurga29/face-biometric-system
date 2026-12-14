import cv2
import os
import numpy 
from tkinter import *
from tkinter import messagebox
from PIL import Image, ImageTk

DATASET_DIR = "dataset"
if not os.path.exists(DATASET_DIR):
    os.makedirs(DATASET_DIR)

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

def register_face(username)::
    name = name_entry.get()
    if not name:
        messagebox.showerror("Error", "Please enter your name first!")
        return
    cap = cv2.VideoCapture(0)
    messagebox.showinfo("Info", "Press 's' to capture face")
    while True:
        ret,frame = cap.read()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        face = face_cascade.detectMultiScale(gray,1.3,5)

        for(x,y,w,h) in face:
            cv2.rectangle(frame, (x,y), (x+w, y+h), (0,255,0),2)
        
        cv2.imshow("register face - press s to save", frame)
        key = cv2.waitKey(1)
        if key == ord('s'):
            if len(face) == 0:
                messagebox.showerror("error", "no face detected")
            else:
                (x,y,w,h) = face[0]
                face_img = gray[y:y+h, x:x+w]
                cv2.imwrite(f"{DATASET_DIR}/{name}.jpg", face_img)
                messagebox.showinfo("success",f"face registered for {name}")
                break
        elif key == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()

def authenticate_face():
    known_face = {}
    for file in os.listdir(DATASET_DIR):
        img = cv2.imread(os.path.join(DATASET_DIR, file),cv2.IMREAD_GRAYSCALE)
        name = os.path.splitext(file)[0]
        known_face[name] = img
    if len(known_face) == 0:
        messagebox.showerror("error", "no face registered yet")
        return
    
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    names = list(known_face.keys())
    faces = list(known_face.values())
    labels = numpy.arange(len(faces))
    recognizer.train(faces,labels)

    cap = cv2.VideoCapture(0)
    messagebox.showinfo("Info", "press 'q' to quit")
    while True:
        ret, frame = cap.read()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces_detected = face_cascade.detectMultiScale(gray,1.3,5)
        for(x,y,w,h) in faces_detected:
            face_img = gray[y:y+h, x:x+w]
            label, confidence = recognizer.predict(face_img)
            name = names[label] if confidence < 100 else "Unknown"

            cv2.rectangle(frame,(x,y),(x+w, y+h),(0,255,0),2)
            cv2.putText(frame,f"{name}",(x,y - 10), cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,255,0),2)
        cv2.imshow("Authenticate Face", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()

root = Tk()
root.title("face biometric system")
root.geometry("400x200")
Label(root,text="entry name to register:").pack(pady=5)
name_entry = Entry(root)
name_entry.pack(pady=5)
Button(root, text="register face", command = register_face).pack(pady=10)
Button(root,text="Authenticate face", command=authenticate_face).pack(pady=10)
root.mainloop()
    



