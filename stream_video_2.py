import cv2, zmq

cap = cv2.VideoCapture(2)
if not cap.isOpened():
    raise RuntimeError("Could not open right eye camera index 2")
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

sock = zmq.Context().socket(zmq.PUB)
sock.setsockopt(zmq.SNDHWM, 1)
sock.bind("tcp://*:5556")
print("Streaming right eye camera index 2 on port 5556")

while True:
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError("Could not read from right eye camera index 2")
    ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if ok:
        sock.send(jpg.tobytes())
