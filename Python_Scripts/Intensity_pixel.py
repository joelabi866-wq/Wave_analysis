import cv2
import numpy as np
from scipy.stats import skew,kurtosis
from skimage.feature import graycomatrix,graycoprops
import os
import pandas as pd

preprocessed_path ="/Users/joelabishek/Documents/Waves Analysis/preprocessed_videos"

intensity_path ="/Users/joelabishek/Documents/Waves Analysis/Statistical_features"

intensity = []
for root,dirs,files in os.walk(preprocessed_path):
    for frame_file in sorted(files):
        if frame_file.endswith((".jpg")):
            frame_path = os.path.join(root,frame_file)
            frame =cv2.imread(frame_path,cv2.IMREAD_GRAYSCALE)

            pixels = frame.flatten()

            #Intensity Pixels:
            mean_intensity = np.mean(pixels)
            std_dev = np.std(pixels)
            min_intensity =np.min(pixels)
            max_intensity =np.max(pixels)
            skewness = skew(pixels)
            kurt = kurtosis(pixels)

            intensity.append({
                "frame": frame_file,
                "mean": mean_intensity,
                "std": std_dev,
                "min": min_intensity,
                "max": max_intensity,
                "skewness": skewness,
                "kurtosis": kurt,
            })

csv_folder = os.path.join(intensity_path, "Intensity pixel values")
os.makedirs(csv_folder, exist_ok=True)

df = pd.DataFrame(intensity)
output_file = os.path.join(csv_folder, "intensity_features.csv")
df.to_csv(output_file, index=False)
print(f"Saved all features → {output_file}")