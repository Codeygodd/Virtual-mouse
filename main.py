import cv2
import mediapipe as mp
import pyautogui
import time

# Disable pyautogui failsafe for smoother movement
pyautogui.FAILSAFE = False

cap = cv2.VideoCapture(0)
hand_detector = mp.solutions.hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
drawing_utils = mp.solutions.drawing_utils
screen_width, screen_height = pyautogui.size()

# Smoothing parameters
smoothing = 5
prev_x, prev_y = 0, 0

# Click detection parameters
click_cooldown = 0.5
last_left_click = 0
last_right_click = 0

# Finger state tracking
prev_index_thumb_distance = 0
prev_middle_thumb_distance = 0

print("Virtual Mouse Controls:")
print("- Index finger (tip): Controls cursor movement")
print("- Index + Thumb pinch: Left click")
print("- Middle + Thumb pinch: Right click")
print("Press 'q' to quit")

while True:
    _, frame = cap.read()
    frame = cv2.flip(frame, 1)
    frame_height, frame_width, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    output = hand_detector.process(rgb_frame)
    hands = output.multi_hand_landmarks
    
    if hands:
        for hand in hands:
            drawing_utils.draw_landmarks(frame, hand)
            landmarks = hand.landmark
            
            # Get key finger positions
            index_tip = landmarks[8]
            middle_tip = landmarks[12]
            thumb_tip = landmarks[4]
            
            # Convert to screen coordinates
            index_x = int(index_tip.x * frame_width)
            index_y = int(index_tip.y * frame_height)
            middle_x = int(middle_tip.x * frame_width)
            middle_y = int(middle_tip.y * frame_height)
            thumb_x = int(thumb_tip.x * frame_width)
            thumb_y = int(thumb_tip.y * frame_height)
            
            # Calculate distances for click detection
            index_thumb_dist = ((index_x - thumb_x)**2 + (index_y - thumb_y)**2)**0.5
            middle_thumb_dist = ((middle_x - thumb_x)**2 + (middle_y - thumb_y)**2)**0.5
            
            # Draw visual indicators
            # Index finger - Green (cursor control)
            cv2.circle(frame, (index_x, index_y), 12, (255, 255, 255), -1)
            cv2.circle(frame, (index_x, index_y), 10, (0, 255, 0), -1)
            
            # Middle finger - Yellow (right click)
            cv2.circle(frame, (middle_x, middle_y), 10, (255, 255, 255), -1)
            cv2.circle(frame, (middle_x, middle_y), 8, (0, 255, 255), -1)
            
            # Thumb - Blue
            cv2.circle(frame, (thumb_x, thumb_y), 10, (255, 255, 255), -1)
            cv2.circle(frame, (thumb_x, thumb_y), 8, (255, 0, 0), -1)
            
            # Map to screen coordinates with smoothing
            screen_x = screen_width / frame_width * index_x
            screen_y = screen_height / frame_height * index_y
            
            # Apply smoothing
            current_x = prev_x + (screen_x - prev_x) / smoothing
            current_y = prev_y + (screen_y - prev_y) / smoothing
            
            # Move cursor
            pyautogui.moveTo(current_x, current_y)
            prev_x, prev_y = current_x, current_y
            
            # Left click detection (Index + Thumb pinch)
            current_time = time.time()
            if index_thumb_dist < 40:
                cv2.line(frame, (index_x, index_y), (thumb_x, thumb_y), (0, 255, 0), 3)
                cv2.putText(frame, "LEFT CLICK", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 
                           1, (0, 255, 0), 2)
                if current_time - last_left_click > click_cooldown:
                    pyautogui.click(button='left')
                    last_left_click = current_time
            
            # Right click detection (Middle + Thumb pinch)
            if middle_thumb_dist < 40:
                cv2.line(frame, (middle_x, middle_y), (thumb_x, thumb_y), (0, 255, 255), 3)
                cv2.putText(frame, "RIGHT CLICK", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 
                           1, (0, 255, 255), 2)
                if current_time - last_right_click > click_cooldown:
                    pyautogui.click(button='right')
                    last_right_click = current_time
            
            # Display status
            cv2.putText(frame, f"Index-Thumb: {int(index_thumb_dist)}", 
                       (frame_width - 250, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, f"Middle-Thumb: {int(middle_thumb_dist)}", 
                       (frame_width - 250, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    cv2.imshow('Virtual Mouse', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()