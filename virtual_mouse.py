import cv2
import mediapipe as mp
import numpy as np
import pyautogui
import time
import os
from datetime import datetime

# Initialize MediaPipe hands module
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False,
                      max_num_hands=1,
                      min_detection_confidence=0.7,
                      min_tracking_confidence=0.7)
mp_drawing = mp.solutions.drawing_utils

# Set up screen parameters
screen_width, screen_height = pyautogui.size()
# Create a frame reduction factor to convert camera coordinates to screen coordinates
frame_reduction_x = 100  # Reduce the active frame area
frame_reduction_y = 100

# Smoothing factor
smoothing = 5
prev_x, prev_y = 0, 0

# Initialize action variables
click_delay = 15  # frames
action_counter = 0
current_action = None
last_action_time = time.time()
cooldown_period = 0.8  # seconds between actions to prevent accidental triggers

# For status display
font = cv2.FONT_HERSHEY_SIMPLEX
font_scale = 0.7
font_color = (255, 255, 255)
font_thickness = 2
status_text = "Ready"

# Gesture detection thresholds
finger_distance_threshold = 0.08  # For detecting if fingers are close together

def take_screenshot():
    """Take and save a screenshot"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    screenshot_dir = "screenshots"
    if not os.path.exists(screenshot_dir):
        os.makedirs(screenshot_dir)
    filename = f"{screenshot_dir}/screenshot_{timestamp}.png"
    screenshot = pyautogui.screenshot()
    screenshot.save(filename)
    print(f"Screenshot saved: {filename}")

def calculate_distance(point1, point2):
    """Calculate Euclidean distance between two points"""
    return np.sqrt((point1.x - point2.x) ** 2 + (point1.y - point2.y) ** 2 + (point1.z - point2.z) ** 2)

def detect_gesture(hand_landmarks):
    """Detect gesture based on finger positions"""
    # Get finger landmarks
    thumb_tip = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
    index_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
    middle_tip = hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
    ring_tip = hand_landmarks.landmark[mp_hands.HandLandmark.RING_FINGER_TIP]
    pinky_tip = hand_landmarks.landmark[mp_hands.HandLandmark.PINKY_TIP]
    
    # Get MCP points (knuckles) for reference
    index_mcp = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_MCP]
    middle_mcp = hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_MCP]
    ring_mcp = hand_landmarks.landmark[mp_hands.HandLandmark.RING_FINGER_MCP]
    pinky_mcp = hand_landmarks.landmark[mp_hands.HandLandmark.PINKY_MCP]
    wrist = hand_landmarks.landmark[mp_hands.HandLandmark.WRIST]
    
    # Calculate distances between finger tips
    thumb_index_dist = calculate_distance(thumb_tip, index_tip)
    index_middle_dist = calculate_distance(index_tip, middle_tip)
    
    # Calculate distances from tip to MCP to check if fingers are extended
    index_extended = calculate_distance(index_tip, index_mcp) > calculate_distance(index_mcp, wrist) * 0.5
    middle_extended = calculate_distance(middle_tip, middle_mcp) > calculate_distance(middle_mcp, wrist) * 0.5
    ring_extended = calculate_distance(ring_tip, ring_mcp) > calculate_distance(ring_mcp, wrist) * 0.5
    pinky_extended = calculate_distance(pinky_tip, pinky_mcp) > calculate_distance(pinky_mcp, wrist) * 0.5
    
    # Check if all fingers are curled (for screenshot)
    all_fingers_curled = (not index_extended and not middle_extended and 
                          not ring_extended and not pinky_extended)
    
    # Check distances to palm center to detect curl
    palm_center_x = (index_mcp.x + pinky_mcp.x) / 2
    palm_center_y = (index_mcp.y + pinky_mcp.y) / 2
    palm_center_z = (index_mcp.z + pinky_mcp.z) / 2
    palm_center = type('obj', (object,), {'x': palm_center_x, 'y': palm_center_y, 'z': palm_center_z})
    
    # Detect specific gestures
    # 1. Move cursor: Only index finger extended
    if (index_extended and not middle_extended and not ring_extended and not pinky_extended and 
        thumb_index_dist > finger_distance_threshold):
        return "move", index_tip
    
    # 2. Left click: Index finger + thumb close together
    elif (index_extended and thumb_index_dist < finger_distance_threshold and 
          not middle_extended and not ring_extended and not pinky_extended):
        return "left_click", index_tip
    
    # 3. Right click: Index finger + middle finger close together
    elif (index_extended and middle_extended and index_middle_dist < finger_distance_threshold and 
          not ring_extended and not pinky_extended):
        return "right_click", index_tip
    
    # 4. Double click: Index finger + middle finger + ring finger + pinky finger all extended
    # UPDATED as requested
    elif (index_extended and middle_extended and ring_extended and pinky_extended):
        return "double_click", index_tip
    
    # 5. Screenshot: All fingers curled into a fist
    elif all_fingers_curled:
        return "screenshot", index_tip
    
    # Default: Move cursor with index finger if it's extended
    elif index_extended:
        return "move", index_tip
    
    return None, index_tip

# Open video capture
cap = cv2.VideoCapture(0)

while cap.isOpened():
    success, image = cap.read()
    if not success:
        print("Failed to read from webcam")
        break

    # Flip the image horizontally for a more intuitive mirror view
    image = cv2.flip(image, 1)
    
    # Get image dimensions
    img_height, img_width, _ = image.shape
    
    # Convert the BGR image to RGB
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Process the image and detect hands
    results = hands.process(image_rgb)
    
    # Draw hand annotations on the image
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                image, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
            # Detect gesture and get cursor position
            gesture, index_tip = detect_gesture(hand_landmarks)
            
            # Convert landmark coordinates to pixel coordinates
            index_x = int(index_tip.x * img_width)
            index_y = int(index_tip.y * img_height)
            
            # Define the active frame area
            active_frame_x_min = frame_reduction_x
            active_frame_x_max = img_width - frame_reduction_x
            active_frame_y_min = frame_reduction_y
            active_frame_y_max = img_height - frame_reduction_y
            
            # Map camera coordinates to screen coordinates
            screen_x = np.interp(index_x, 
                                (active_frame_x_min, active_frame_x_max), 
                                (0, screen_width))
            screen_y = np.interp(index_y, 
                                (active_frame_y_min, active_frame_y_max), 
                                (0, screen_height))
            
            # Apply smoothing
            smooth_x = prev_x + (screen_x - prev_x) / smoothing
            smooth_y = prev_y + (screen_y - prev_y) / smoothing
            
            # Always update cursor position if hand is detected
            pyautogui.moveTo(smooth_x, smooth_y)
            
            # Store current position for smoothing
            prev_x, prev_y = smooth_x, smooth_y
            
            # Draw a circle at the index finger tip
            cv2.circle(image, (index_x, index_y), 10, (0, 255, 0), cv2.FILLED)
            
            # Check cooldown period
            current_time = time.time()
            if current_time - last_action_time < cooldown_period:
                # Still in cooldown, don't trigger new actions
                pass
            elif gesture and gesture != "move":
                if current_action != gesture:
                    current_action = gesture
                    action_counter = 0
                    status_text = gesture.replace("_", " ").title()
            else:
                if current_action:
                    current_action = None
                    action_counter = 0
                if gesture == "move":
                    status_text = "Moving"
                else:
                    status_text = "Ready"
            
            # Process the current action
            if current_action:
                action_counter += 1
                
                # Execute action after delay
                if action_counter > click_delay:
                    if current_action == "left_click":
                        pyautogui.click()
                    elif current_action == "right_click":
                        pyautogui.rightClick()
                    elif current_action == "double_click":
                        pyautogui.doubleClick()
                    elif current_action == "screenshot":
                        take_screenshot()
                    
                    # Reset and start cooldown
                    current_action = None
                    action_counter = 0
                    last_action_time = time.time()
                    status_text = "Ready"
    
    # Draw status text (kept this as requested)
    cv2.putText(image, f"Status: {status_text}", (10, 30), font, font_scale, font_color, font_thickness)
    
    # Draw helper rectangle to show active frame area
    cv2.rectangle(image, 
                 (frame_reduction_x, frame_reduction_y), 
                 (img_width - frame_reduction_x, img_height - frame_reduction_y), 
                 (255, 0, 0), 2)

    
    # Display the resulting frame
    cv2.imshow('Virtual Mouse', image)
    
    # Break the loop on 'q' key press
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()