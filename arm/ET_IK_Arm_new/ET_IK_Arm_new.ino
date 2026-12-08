// ET_IK_Arm_new: firmware for the eye-tracker arm.
//
// Input: one target per line over USB serial (115200 baud), in ARM-FRAME INCHES:
//     x, y, z\n
// This is exactly what arm_communication.goToPoint() sends (coord_convert.format_arm_target_inches):
//   origin = arm reference point, x toward the person, y the person's left, z up.
// The ESP32 cannot read the host's arm_target.txt. The Python side reads that file and forwards its single line
// over serial, so serial lines are the real interface and the .txt is only a host-side handoff.
//
// Differences from ET_IK_Arm.ino, so targets can arrive continuously:
//   * Lines are buffered, so partial lines and CR/LF are fine. If several arrive between loops, only the newest is used.
//   * Motion is non-blocking and re-targets mid-move. The old firmware blocked, and went back to center before every move.
//   * A target is rejected when it is beyond the arm's reach. The old firmware clamped the elbow angle and silently
//     stopped short of the target.
//   * Targets within TARGET_DEADBAND_IN of the previous one are ignored, so gaze jitter does not make the arm shake.

#include <Wire.h>
#include <Adafruit_PWMServoDriver.h>
#include <math.h>
#include <stdlib.h>

Adafruit_PWMServoDriver pwm = Adafruit_PWMServoDriver();

#define BASEMIN 60
#define BASEMAX 512

#define SHOULDERMIN 85
#define SHOULDERMAX 485

#define ELBOWMIN 60
#define ELBOWMAX 530

// Set these to the physical limits of the wrist servo
#define WRISTMIN 90
#define WRISTMAX 490

#define CENTER 285

const float PWM_PER_DEGREE = 200.0f / 90.0f;

// Arm geometry (inches)
const float BASE_TO_SHOULDER = 0.5f;
const float SHOULDER_TO_ELBOW = 4.0f;
const float ELBOW_TO_WRIST = 3.5f;
const float WRIST_TO_TIP = 7.0f;

const uint8_t SERVO_CHANNELS[4] = {0, 1, 2, 3};  // base, shoulder, elbow, wrist

// Change these to -1 if a servo moves in the opposite direction
const int SERVO_DIRECTIONS[4] = {-1, 1, 1, -1};
const int SERVO_MIN_PWM[4] = {BASEMIN, SHOULDERMIN, ELBOWMIN, WRISTMIN};
const int SERVO_MAX_PWM[4] = {BASEMAX, SHOULDERMAX, ELBOWMAX, WRISTMAX};

// Motion: every MOVE_INTERVAL_MS the furthest-moving servo advances PWM_STEP and the others advance in proportion,
// so all four arrive together. 2 PWM per 20 ms is about 45 degrees per second.
const int PWM_STEP = 2;
const unsigned long MOVE_INTERVAL_MS = 20;

// Preferred tip angle from horizontal (-90 = pointing straight down). Nearby angles are tried if it cannot reach.
const float DEFAULT_PITCH = -90.0f;
const float PITCH_SEARCH_STEP = 5.0f;

// A wrist point farther than the two links can stretch is unreachable, with this much slack for rounding
const float REACH_TOLERANCE_IN = 0.01f;

// New targets closer than this to the last handled target are ignored
const float TARGET_DEADBAND_IN = 0.25f;

// Rest point the arm goes to after power up
const float REST_X = 0.0f, REST_Y = 0.0f, REST_Z = 11.0f;

const size_t SERIAL_LINE_MAX = 64;
char lineBuffer[SERIAL_LINE_MAX];
size_t lineLength = 0;
bool lineOverflow = false;

bool pendingValid = false;
float pendingTarget[3];

bool haveHandled = false;
float lastHandled[3];

float currentPWM[4] = {CENTER, CENTER, CENTER, CENTER};
float targetPWM[4] = {CENTER, CENTER, CENTER, CENTER};
unsigned long lastMoveMs = 0;

void readSerial();
bool parseTarget(const char *text, float out[3]);
void handleTarget(float x, float y, float z);
bool solveTarget(float x, float y, float z, uint16_t outPWM[4], float &pitchOut, float &baseAngleOut,
                 const char *&reason);
void stepServos();
void moveUntilArrived();


void setup() {
  Serial.begin(115200);

  Wire.begin();
  pwm.begin();
  pwm.setPWMFreq(50);

  // Start at center, then go to the rest point
  for (int i = 0; i < 4; i++) {
    pwm.setPWM(SERVO_CHANNELS[i], 0, CENTER);
  }
  delay(1000);

  handleTarget(REST_X, REST_Y, REST_Z);
  moveUntilArrived();
  Serial.println("READY");
}


void loop() {
  readSerial();

  if (pendingValid) {
    pendingValid = false;
    handleTarget(pendingTarget[0], pendingTarget[1], pendingTarget[2]);
  }

  stepServos();
}


// SERIAL INPUT

// Reads every available byte. Each complete line replaces the pending target, so the newest wins.
void readSerial() {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();

    if (c == '\r') {
      continue;
    }

    if (c != '\n') {
      if (lineLength < SERIAL_LINE_MAX - 1) {
        lineBuffer[lineLength++] = c;
      } else {
        lineOverflow = true;
      }
      continue;
    }

    // End of line
    lineBuffer[lineLength] = '\0';
    bool tooLong = lineOverflow;
    size_t length = lineLength;
    lineLength = 0;
    lineOverflow = false;

    if (length == 0) {
      continue;
    }
    if (tooLong || !parseTarget(lineBuffer, pendingTarget)) {
      Serial.println("ERR bad line, expected: x, y, z");
      continue;
    }
    pendingValid = true;
  }
}

// Parses "x, y, z" (commas and/or spaces between the numbers). Returns false for anything else.
bool parseTarget(const char *text, float out[3]) {
  const char *position = text;

  for (int i = 0; i < 3; i++) {
    char *end;
    double value = strtod(position, &end);
    if (end == position || !isfinite(value)) {
      return false;
    }
    out[i] = (float)value;
    position = end;

    while (*position == ' ' || *position == ',' || *position == '\t') {
      position++;
    }
  }

  // Nothing but whitespace may follow the third number
  return *position == '\0';
}


// TARGET HANDLING

void handleTarget(float x, float y, float z) {

  if (haveHandled) {
    float dx = x - lastHandled[0];
    float dy = y - lastHandled[1];
    float dz = z - lastHandled[2];
    if (sqrtf(dx * dx + dy * dy + dz * dz) < TARGET_DEADBAND_IN) {
      return;
    }
  }
  lastHandled[0] = x;
  lastHandled[1] = y;
  lastHandled[2] = z;
  haveHandled = true;

  uint16_t newPWM[4];
  float pitch, baseAngle;
  const char *reason;

  if (!solveTarget(x, y, z, newPWM, pitch, baseAngle, reason)) {
    Serial.print("REJECT ");
    Serial.println(reason);
    return;
  }

  for (int i = 0; i < 4; i++) {
    targetPWM[i] = newPWM[i];
  }

  Serial.print("OK x=");
  Serial.print(x, 2);
  Serial.print(" y=");
  Serial.print(y, 2);
  Serial.print(" z=");
  Serial.print(z, 2);
  Serial.print(" base=");
  Serial.print(baseAngle, 1);
  Serial.print(" pitch=");
  Serial.println(pitch, 0);
}


// INVERSE KINEMATICS

// Convert a robot joint angle into PWM. Returns false if the angle is outside the servo's limits.
bool angleToPWM(float angle, int direction, int minPWM, int maxPWM, uint16_t &outputPWM) {

  float pwmValue = CENTER + direction * angle * PWM_PER_DEGREE;
  if (pwmValue < minPWM || pwmValue > maxPWM) {
    return false;
  }

  outputPWM = (uint16_t)roundf(pwmValue);
  return true;
}

// Wrap an angle in degrees to [-180, 180]
float wrapDegrees(float angle) {
  while (angle > 180.0f) angle -= 360.0f;
  while (angle < -180.0f) angle += 360.0f;
  return angle;
}

// Solve shoulder, elbow and wrist angles in the arm's vertical plane.
//   r         - horizontal distance from the base axis to the tip
//   shoulderZ - tip height relative to the shoulder
//   pitch     - tip angle from horizontal in degrees (-90 = straight down)
// Returns false if the wrist point is closer than the arms can fold or farther than they can stretch.
bool solvePlanarIK(float r, float shoulderZ, float pitch,
                   float &shoulderAngle, float &elbowAngle, float &wristAngle) {

  float pitchRadians = pitch * PI / 180.0f;

  // WRIST POSITION: step back from the tip along the tool direction
  float wristR = r - WRIST_TO_TIP * cosf(pitchRadians);
  float wristZ = shoulderZ - WRIST_TO_TIP * sinf(pitchRadians);

  // CHECK WRIST DISTANCE
  float distance = sqrtf(wristR * wristR + wristZ * wristZ);
  float maxReach = SHOULDER_TO_ELBOW + ELBOW_TO_WRIST;
  float minReach = fabsf(SHOULDER_TO_ELBOW - ELBOW_TO_WRIST);

  if (distance < minReach || distance > maxReach + REACH_TOLERANCE_IN) {
    return false;
  }

  // ELBOW IK
  float cosElbow =
      (wristR * wristR + wristZ * wristZ -
       SHOULDER_TO_ELBOW * SHOULDER_TO_ELBOW -
       ELBOW_TO_WRIST * ELBOW_TO_WRIST) /
      (2.0f * SHOULDER_TO_ELBOW * ELBOW_TO_WRIST);

  // Only rounding error is left to protect against, since out-of-reach points were rejected above
  cosElbow = constrain(cosElbow, -1.0f, 1.0f);
  float elbowRadians = acosf(cosElbow);

  // SHOULDER IK
  float targetAngle = atan2f(wristZ, wristR);
  float correctionAngle =
      atan2f(ELBOW_TO_WRIST * sinf(elbowRadians),
             SHOULDER_TO_ELBOW + ELBOW_TO_WRIST * cosf(elbowRadians));
  float shoulderFromHorizontal = targetAngle - correctionAngle;

  // WRIST IK: whatever rotation is left over to point the tip at the requested pitch
  float wristRadians = pitchRadians - shoulderFromHorizontal - elbowRadians;

  // Shoulder 0 deg is straight UP, not horizontal
  shoulderAngle = 90.0f - shoulderFromHorizontal * 180.0f / PI;
  elbowAngle = elbowRadians * 180.0f / PI;
  // Wrist 0 deg is in line with the forearm, positive in the same sense as the elbow
  wristAngle = wrapDegrees(wristRadians * 180.0f / PI);

  return true;
}

// Finds servo PWM values that put the tip exactly on x, y, z, or returns false with the reason.
bool solveTarget(float x, float y, float z, uint16_t outPWM[4], float &pitchOut, float &baseAngleOut,
                 const char *&reason) {

  float r = sqrtf(x * x + y * y);
  float baseAngle = atan2f(y, x) * 180.0f / PI;

  uint16_t basePWM;
  if (!angleToPWM(baseAngle, SERVO_DIRECTIONS[0], SERVO_MIN_PWM[0], SERVO_MAX_PWM[0], basePWM)) {
    reason = "outside the base rotation range";
    return false;
  }

  // Shoulder is 0.5 inches above the base
  float shoulderZ = z - BASE_TO_SHOULDER;

  // Try the preferred pitch first, then step outward on both sides until a solution is reachable and
  // inside every servo's limits
  float shoulderAngle, elbowAngle, wristAngle, pitch;
  uint16_t shoulderPWM, elbowPWM, wristPWM;
  bool anyReachable = false;

  for (float offset = 0.0f; offset <= 180.0f; offset += PITCH_SEARCH_STEP) {
    for (int side = 0; side < 2; side++) {

      // Offset 0 and 180 only need one side
      if (side == 1 && (offset == 0.0f || offset == 180.0f)) {
        continue;
      }

      pitch = wrapDegrees(DEFAULT_PITCH + (side == 0 ? offset : -offset));

      if (!solvePlanarIK(r, shoulderZ, pitch, shoulderAngle, elbowAngle, wristAngle)) {
        continue;
      }
      anyReachable = true;

      if (angleToPWM(shoulderAngle, SERVO_DIRECTIONS[1], SERVO_MIN_PWM[1], SERVO_MAX_PWM[1], shoulderPWM) &&
          angleToPWM(elbowAngle, SERVO_DIRECTIONS[2], SERVO_MIN_PWM[2], SERVO_MAX_PWM[2], elbowPWM) &&
          angleToPWM(wristAngle, SERVO_DIRECTIONS[3], SERVO_MIN_PWM[3], SERVO_MAX_PWM[3], wristPWM)) {
        outPWM[0] = basePWM;
        outPWM[1] = shoulderPWM;
        outPWM[2] = elbowPWM;
        outPWM[3] = wristPWM;
        pitchOut = pitch;
        baseAngleOut = baseAngle;
        return true;
      }
    }
  }

  reason = anyReachable ? "within reach but outside the servo limits" : "beyond the arm's reach";
  return false;
}


// MOTION

// Advance every servo toward its target, all arriving together. Called every loop, acts every MOVE_INTERVAL_MS.
void stepServos() {
  unsigned long now = millis();
  if (now - lastMoveMs < MOVE_INTERVAL_MS) {
    return;
  }
  lastMoveMs = now;

  float maxDifference = 0.0f;
  for (int i = 0; i < 4; i++) {
    maxDifference = max(maxDifference, fabsf(targetPWM[i] - currentPWM[i]));
  }
  if (maxDifference < 0.5f) {
    return;
  }

  float scale = min(1.0f, PWM_STEP / maxDifference);
  for (int i = 0; i < 4; i++) {
    currentPWM[i] += (targetPWM[i] - currentPWM[i]) * scale;
    pwm.setPWM(SERVO_CHANNELS[i], 0, (uint16_t)roundf(currentPWM[i]));
  }
}

// Blocks until the servos reach their targets. Only used at startup.
void moveUntilArrived() {
  for (;;) {
    bool arrived = true;
    for (int i = 0; i < 4; i++) {
      if (fabsf(targetPWM[i] - currentPWM[i]) >= 0.5f) {
        arrived = false;
      }
    }
    if (arrived) {
      return;
    }
    stepServos();
    delay(1);
  }
}
