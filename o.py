import tensorflow as tf
import numpy as np

model_path = 'yol_best_full_int8.tflite'


try:
    # Initialize the TFLite interpreter
    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    print("Tensors allocated successfully.")
    
    # Retrieve input and output details safely
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    # Check if inputs and outputs exist
    print(f"Number of input tensors: {len(input_details)}")
    for i, detail in enumerate(input_details):
        print(f"Input {i}: Name={detail['name']}, Shape={detail['shape']}, Type={detail['dtype']}")
        
    print(f"\nNumber of output tensors: {len(output_details)}")
    for i, detail in enumerate(output_details):
        print(f"Output {i}: Name={detail['name']}, Shape={detail['shape']}, Type={detail['dtype']}")
        
except Exception as e:
    print(f"Error occurred: {e}")