import numpy as np
import os

def main():
    # Sample file path found in previous step
    file_path = "/disk/disk1/jjt/MLC/fashion/train_face/fashionMENDenimid0000008001_7additional.npy"

    print(f"Inspecting file: {file_path}")

    if not os.path.exists(file_path):
        print("File does not exist.")
        return

    try:
        data = np.load(file_path)
        print("\n=== Content Stats ===")
        print(f"Shape: {data.shape}")
        print(f"Dtype: {data.dtype}")
        print(f"Min:   {data.min()}")
        print(f"Max:   {data.max()}")
        print(f"Mean:  {data.mean()}")
        print(f"Std:   {data.std()}")

        print("\n=== Validation ===")
        if data.shape == (512,):
            print("SUCCESS: Shape is (512,), which matches a standard ArcFace/InsightFace embedding.")
            # Check if normalized
            norm = np.linalg.norm(data)
            print(f"L2 Norm: {norm} (Expected approx 1.0 for ArcFace)")
        elif len(data.shape) == 2 and data.shape[1] == 512:
             print(f"SUCCESS: Shape is {data.shape}, looks like batch of embeddings.")
        else:
            print(f"WARNING: Unexpected shape {data.shape}. Expected (512,).")

    except Exception as e:
        print(f"Error loading file: {e}")

if __name__ == "__main__":
    main()
