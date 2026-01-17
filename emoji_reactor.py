#!/usr/bin/env python3
"""
Real-time emoji display based on camera pose and facial expression detection.
"""

import cv2
import mediapipe as mp
import numpy as np

# Initialize MediaPipe
mp_pose = mp.solutions.pose
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils

# Configuration
SMILE_THRESHOLD = 0.35
WINDOW_WIDTH = 720
WINDOW_HEIGHT = 450
EMOJI_WINDOW_SIZE = (WINDOW_WIDTH, WINDOW_HEIGHT)

# Load emoji images
try:
    smiling_emoji = cv2.imread("smile.jpg")
    straight_face_emoji = cv2.imread("plain.png")   
    hands_up_emoji = cv2.imread("air.jpg")
    wink_emoji = cv2.imread("wink.png")
    shocked_emoji = cv2.imread("shocked.png")
    laughing_emoji = cv2.imread("laughing.png")

    if smiling_emoji is None:
        raise FileNotFoundError("smile.jpg not found")
    if straight_face_emoji is None:
        raise FileNotFoundError("plain.png not found")
    if hands_up_emoji is None:
        raise FileNotFoundError("air.png not found")
    if wink_emoji is None:
        raise FileNotFoundError("wink.png not found")
    if shocked_emoji is None:
        raise FileNotFoundError("shocked.png not found")
    if laughing_emoji is None:
        raise FileNotFoundError("laughing.png not found")

    # Resize emojis
    smiling_emoji = cv2.resize(smiling_emoji, EMOJI_WINDOW_SIZE)
    straight_face_emoji = cv2.resize(straight_face_emoji, EMOJI_WINDOW_SIZE)
    hands_up_emoji = cv2.resize(hands_up_emoji, EMOJI_WINDOW_SIZE)
    wink_emoji = cv2.resize(wink_emoji, EMOJI_WINDOW_SIZE)
    shocked_emoji = cv2.resize(shocked_emoji, EMOJI_WINDOW_SIZE)
    laughing_emoji = cv2.resize(laughing_emoji, EMOJI_WINDOW_SIZE)
    
except Exception as e:
    print("Error loading emoji images!")
    print(f"Details: {e}")
    print("\nExpected files:")
    print("- smile.jpg (smiling face)")
    print("- plain.png (straight face)")
    print("- air.png (hands up)")
    print("- wink.png (winking face)")
    print("- shocked.png (shocked face)")
    print("- laughing.png (laughing face)")
    exit()

blank_emoji = np.zeros((EMOJI_WINDOW_SIZE[0], EMOJI_WINDOW_SIZE[1], 3), dtype=np.uint8)

# Start webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

cv2.namedWindow('Emoji Output', cv2.WINDOW_NORMAL)
cv2.namedWindow('Camera Feed', cv2.WINDOW_NORMAL)
cv2.resizeWindow('Camera Feed', WINDOW_WIDTH, WINDOW_HEIGHT)
cv2.resizeWindow('Emoji Output', WINDOW_WIDTH, WINDOW_HEIGHT)
cv2.moveWindow('Camera Feed', 100, 100)
cv2.moveWindow('Emoji Output', WINDOW_WIDTH + 150, 100)

print("Controls:")
print("  Press 'q' to quit")
print("  Raise hands above shoulders for hands up")
print("  Smile for smiling emoji")
print("  Wink (close one eye) for wink emoji")
print("  Open mouth wide for shocked emoji")
print("  Big smile with cheeks up for laughing emoji")
print("  Straight face for neutral emoji")

with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose, \
     mp_face_mesh.FaceMesh(max_num_faces=1, min_detection_confidence=0.5) as face_mesh:

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            continue

        frame = cv2.flip(frame, 1)
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image_rgb.flags.writeable = False

        current_state = "STRAIGHT_FACE"

        # Check for hands up
        results_pose = pose.process(image_rgb)
        if results_pose.pose_landmarks:
            landmarks = results_pose.pose_landmarks.landmark
            
            left_shoulder = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER]
            right_shoulder = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER]
            left_wrist = landmarks[mp_pose.PoseLandmark.LEFT_WRIST]
            right_wrist = landmarks[mp_pose.PoseLandmark.RIGHT_WRIST]

            if (left_wrist.y < left_shoulder.y) or (right_wrist.y < right_shoulder.y):
                current_state = "HANDS_UP"
        
        # Check facial expression if hands not up
        if current_state != "HANDS_UP":
            results_face = face_mesh.process(image_rgb)
            if results_face.multi_face_landmarks:
                for face_landmarks in results_face.multi_face_landmarks:
                    # Mouth landmarks
                    left_corner = face_landmarks.landmark[291]
                    right_corner = face_landmarks.landmark[61]
                    upper_lip = face_landmarks.landmark[13]
                    lower_lip = face_landmarks.landmark[14]
                    
                    # Eye landmarks for wink detection
                    left_eye_left = face_landmarks.landmark[33]
                    left_eye_right = face_landmarks.landmark[133]
                    left_eye_top = face_landmarks.landmark[159]
                    left_eye_bottom = face_landmarks.landmark[145]
                    
                    right_eye_left = face_landmarks.landmark[362]
                    right_eye_right = face_landmarks.landmark[263]
                    right_eye_top = face_landmarks.landmark[386]
                    right_eye_bottom = face_landmarks.landmark[374]
                    
                    # Cheek landmarks for laughing detection
                    left_cheek = face_landmarks.landmark[226]
                    right_cheek = face_landmarks.landmark[446]

                    mouth_width = ((right_corner.x - left_corner.x)**2 + (right_corner.y - left_corner.y)**2)**0.5
                    mouth_height = ((lower_lip.x - upper_lip.x)**2 + (lower_lip.y - upper_lip.y)**2)**0.5
                    
                    # Calculate eye heights for wink detection
                    left_eye_height = abs(left_eye_top.y - left_eye_bottom.y)
                    right_eye_height = abs(right_eye_top.y - right_eye_bottom.y)
                    
                    # Calculate mouth opening for shocked detection
                    mouth_open = abs(lower_lip.y - upper_lip.y)
                    
                    # Calculate cheek positions for laughing detection
                    cheek_height = abs(left_cheek.y + right_cheek.y) / 2
                    
                    if mouth_width > 0:
                        mouth_aspect_ratio = mouth_height / mouth_width
                        
                        # Wink detection - one eye significantly smaller than the other
                        eye_ratio = left_eye_height / right_eye_height if right_eye_height > 0 else 1
                        if (left_eye_height < 0.01 and right_eye_height > 0.025) or \
                           (right_eye_height < 0.01 and left_eye_height > 0.025) or \
                           (eye_ratio < 0.3 or eye_ratio > 3):
                            current_state = "WINK"
                        # Shocked detection - mouth very open
                        elif mouth_open > 0.04:
                            current_state = "SHOCKED"
                        # Laughing detection - big smile with cheeks up and open mouth
                        elif mouth_aspect_ratio > 0.4 and mouth_open > 0.02:
                            current_state = "LAUGHING"
                        # Regular smile
                        elif mouth_aspect_ratio > SMILE_THRESHOLD:
                            current_state = "SMILING"
                        else:
                            current_state = "STRAIGHT_FACE"
        
        # Select emoji based on state
        if current_state == "SMILING":
            emoji_to_display = smiling_emoji
            emoji_name = "😊"
        elif current_state == "WINK":
            emoji_to_display = wink_emoji
            emoji_name = "😉"
        elif current_state == "SHOCKED":
            emoji_to_display = shocked_emoji
            emoji_name = "😲"
        elif current_state == "LAUGHING":
            emoji_to_display = laughing_emoji
            emoji_name = "😂"
        elif current_state == "STRAIGHT_FACE":
            emoji_to_display = straight_face_emoji
            emoji_name = "😐"
        elif current_state == "HANDS_UP":
            emoji_to_display = hands_up_emoji
            emoji_name = "🙌"
        else:
            emoji_to_display = blank_emoji
            emoji_name = "❓"

        camera_frame_resized = cv2.resize(frame, (WINDOW_WIDTH, WINDOW_HEIGHT))
        
        cv2.putText(camera_frame_resized, f'STATE: {current_state} {emoji_name}', (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(camera_frame_resized, 'Press "q" to quit', (10, WINDOW_HEIGHT - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

        cv2.imshow('Camera Feed', camera_frame_resized)
        cv2.imshow('Emoji Output', emoji_to_display)

        if cv2.waitKey(5) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
