import cv2
import numpy as np
import requests
import time
import tensorflow as tf

# Load the TFLite model
model_path = 'yol_best_full_int8.tflite'
interpreter = tf.lite.Interpreter(model_path=model_path)
interpreter.allocate_tensors()

# Get input and output details
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Stream URL of ESP32-CAM
url = 'http://192.168.1.42:81/stream'

print("Connecting to the camera, please wait... (Press 'q' or 'ESC' to exit)")

# Target model dimensions (adjust according to your model, e.g., 224 or 640)
target_width = 640
target_height = 640

# Variables for FPS calculation
prev_time = 0

try:
    response = requests.get(url, stream=True, timeout=10)
    
    if response.status_code == 200:
        bytes_data = b''
        
        for chunk in response.iter_content(chunk_size=1024):
            bytes_data += chunk
            a = bytes_data.find(b'\xff\xd8') # JPEG Start marker
            b = bytes_data.find(b'\xff\xd9') # JPEG End marker
            
            if a != -1 and b != -1:
                jpg = bytes_data[a:b+2]
                bytes_data = bytes_data[b+2:]
                
                frame = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
                
                if frame is not None:
                    # FPS Calculation
                    current_time = time.time()
                    fps = 1.0 / (current_time - prev_time) if (current_time - prev_time) > 0 else 0
                    prev_time = current_time
                    
                    # Preprocess the frame for the model
                    img_resized = cv2.resize(frame, (target_width, target_height))
                    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
                    
                    # Convert data type to float32 (standard for most TFLite interpreters)
                    input_data = np.expand_dims(img_rgb, axis=0).astype(np.float32)
                    
                    # Set input tensor and invoke inference
                    interpreter.set_tensor(input_details[0]['index'], input_data)
                    interpreter.invoke()
                    
                    # Get the output
                    output_data = interpreter.get_tensor(output_details[0]['index'])
                    
                    # Display scaling (large window)
                    display_frame = cv2.resize(frame, (1024, 768), interpolation=cv2.INTER_LINEAR)
                    
                    # Draw the FPS text on the display frame
                    fps_text = f"FPS: {int(fps)}"
                    cv2.putText(display_frame, fps_text, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
                    
                    cv2.imshow('ESP32-CAM INT8 Inference Stream', display_frame)
                    
                key = cv2.waitKey(1)
                if key == ord('q') or key == 27: # q or ESC
                    break
                    
        cv2.destroyAllWindows()
    else:
        print(f"Server returned error code: {response.status_code}")
        
except Exception as e:
    print(f"\nConnection error occurred: {e}")
    print("Please ensure the stream from ESP32-CAM is active and the IP address is correct.")