# encrypted_inference_breast_cancer.py

import torch
import tenseal as ts
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
import joblib
import numpy as np
import sys
import time
from tqdm import tqdm

# Import the model from our new model.py file
from model import FCN, Square

def evaluate_encrypted_accuracy():
    """
    This function loads the trained model, performs encrypted inference on the
    entire test set, and calculates the final accuracy.
    """
    # --- 1. Load model and scaler ---
    try:
        model = FCN()
        model.load_state_dict(torch.load("breast_cancer_model.pth", map_location="cpu"))
        model.eval()
        scaler = joblib.load("scaler.save")
        print("Deeper model and scaler loaded successfully.")
    except FileNotFoundError as e:
        print(f"❌ Error: {e}.")
        print("Please ensure 'breast_cancer_model.pth' and 'scaler.save' exist.")
        sys.exit(1)

    # --- 2. Load and preprocess the test set ---
    data = load_breast_cancer()
    _, X_test, _, y_test = train_test_split(data.data, data.target, test_size=0.2, random_state=42)
    X_test_scaled = scaler.transform(X_test)
    print(f"Loaded and scaled {len(X_test_scaled)} test samples.")

    # --- 3. Setup TenSEAL Context with Robust Parameters ---
    print("Setting up TenSEAL context for a deeper model...")
    context = ts.context(
        ts.SCHEME_TYPE.CKKS,
        poly_modulus_degree=32768,
        coeff_mod_bit_sizes=[60, 40, 40, 40, 40, 40, 60]
    )
    context.global_scale = 2 ** 40
    context.generate_galois_keys()
    context.generate_relin_keys()

    # --- 4. DYNAMIC Encrypted Forward Pass Function ---
    def encrypted_forward_dynamic(enc_x, model_to_process):
        for layer in model_to_process.net:
            if isinstance(layer, torch.nn.Linear):
                weight = layer.weight.T.numpy()
                bias = layer.bias.numpy()
                enc_x = enc_x.mm(weight) + bias
            elif isinstance(layer, Square):
                enc_x = enc_x * enc_x
        return enc_x

    # --- 5. Perform Inference on the Entire Test Set ---
    print("\nRunning encrypted inference on the full test set...")
    correct_predictions = 0
    total_samples = len(X_test_scaled)
    total_inference_time = 0

    # Using tqdm for a progress bar
    for i in tqdm(range(total_samples), desc="Encrypted Inference"):
        sample = X_test_scaled[i]
        true_label = y_test[i]

        start_time = time.time()
        # Encrypt the single sample
        enc_input = ts.ckks_vector(context, sample.tolist())

        # Perform inference
        with torch.no_grad():
            enc_output = encrypted_forward_dynamic(enc_input, model)
            decrypted_output = enc_output.decrypt()

        end_time = time.time()
        total_inference_time += (end_time - start_time)

        if decrypted_output:
            output_tensor = torch.tensor(decrypted_output)
            predicted_label = torch.argmax(output_tensor).item()
            if predicted_label == true_label:
                correct_predictions += 1

    # --- 6. Print Final Results ---
    accuracy = (correct_predictions / total_samples) * 100
    avg_inference_time = total_inference_time / total_samples

    print("\n--- Final Evaluation Result ---")
    print(f"Correct Predictions: {correct_predictions} / {total_samples}")
    print(f"Encrypted Test Accuracy: {accuracy:.2f}%")
    print(f"Average Inference Time per Sample: {avg_inference_time:.4f} seconds")

if __name__ == '__main__':
    # You may need to install tqdm: pip install tqdm
    evaluate_encrypted_accuracy()