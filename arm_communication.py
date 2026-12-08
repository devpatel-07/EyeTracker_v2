import argparse
import atexit
import math
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
import time
from coord_convert import format_arm_target_inches

ARM_TARGET_PATH = Path(__file__).resolve().with_name("arm_target.txt")

try:
    import serial
except ImportError:
    serial = None

# Serial connection to the ESP32. Opened once on the first goToPoint call and kept open,
# since opening the port can reset the ESP32 and any message sent while it boots is lost
esp32 = None

# Opens the serial port without resetting the ESP32, then waits for it to be ready - function
def open_connection():
    global esp32
    if serial is None:
        return None
    if esp32 is not None and esp32.is_open:
        return esp32

    # DTR/RTS are set low before opening so the ESP32 auto-reset circuit is not triggered
    esp32 = serial.Serial()
    esp32.port = "/dev/cu.usbserial-0001"
    esp32.baudrate = 115200
    esp32.timeout = 1
    esp32.dtr = False
    esp32.rts = False
    esp32.open()

    # Gives the ESP32 time to finish booting in case it reset anyway
    time.sleep(2)
    esp32.reset_input_buffer()
    return esp32

# Closes the serial port when the program exits - function
def close_connection():
    if esp32 is not None and esp32.is_open:
        esp32.close()

atexit.register(close_connection)

def goToPoint(x_in, y_in, z_in):
    """Send an already converted arm-basis point in inches."""
    message = format_arm_target_inches((x_in, y_in, z_in))
    ser = open_connection()
    if ser is None:
        return False
    ser.write((message + "\n").encode("ascii"))

    # Waits until the whole message has been sent
    ser.flush()
    return True


def write_arm_target_file(path, target_in):
    """Publish a single XYZ line, or an empty file when there is no target."""
    path = Path(path)
    line = "" if target_in is None else format_arm_target_inches(target_in) + "\n"
    # Readers see a complete snapshot while the live pipeline updates it.
    output = NamedTemporaryFile(mode="w", encoding="ascii", dir=path.parent, delete=False)
    temporary_path = Path(output.name)
    try:
        with output:
            output.write(line)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def send_arm_target_file(path=ARM_TARGET_PATH):
    """Send the file's XYZ in arm-frame inches, returning the sent line."""
    text = Path(path).read_text(encoding="ascii").strip()
    if not text:
        raise ValueError("no valid arm target in the file")
    try:
        x, y, z = (float(field) for field in text.split(","))
        if not all(math.isfinite(value) for value in (x, y, z)):
            raise ValueError
    except ValueError as error:
        raise ValueError("expected one comma-separated line with three finite XYZ values") from error
    return format_arm_target_inches((x, y, z)) if goToPoint(x, y, z) else None


def main():
    parser = argparse.ArgumentParser(description="Send XYZ in arm-frame inches from a text file.")
    parser.add_argument("target_file", nargs="?", type=Path, default=ARM_TARGET_PATH)
    args = parser.parse_args()
    try:
        sent = send_arm_target_file(args.target_file)
    except (OSError, ValueError) as error:
        print(f"Arm target could not be sent: {error}", file=sys.stderr)
        return 1
    if sent is None:
        print("Arm serial connection unavailable.", file=sys.stderr)
        return 1
    print(f"Sent arm target (in): {sent}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
