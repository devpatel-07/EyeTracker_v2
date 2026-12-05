import cv2, zmq

cap = cv2.VideoCapture(1)
if not cap.isOpened():
    raise RuntimeError("Could not open left eye camera index 1")
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

sock = zmq.Context().socket(zmq.PUB)
sock.setsockopt(zmq.SNDHWM, 1)
sock.bind("tcp://*:5555")
print("Streaming left eye camera index 1 on port 5555")

while True:
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError("Could not read from left eye camera index 1")
    ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if ok:
        sock.send(jpg.tobytes())
