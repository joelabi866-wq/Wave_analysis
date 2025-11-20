import cv2
import os
import numpy as np
from skimage.feature import graycomatrix,graycoprops
import pandas as pd


preprocessed_path ="/Users/joelabishek/Documents/Waves Analysis/preprocessed_videos"

Texture = "/Users/joelabishek/Documents/Waves Analysis/Statistical_features"

glcm_features =[]
for root,dirs,files in os.walk(preprocessed_path):
    for frame_file in sorted(files):
        if frame_file.endswith((".jpg")):
            frame_path = os.path.join(root,frame_file)
            frame =cv2.imread(frame_path,cv2.IMREAD_GRAYSCALE)

            glcm =graycomatrix(frame,distances=[1], angles=[0], levels=256,symmetric=True,normed= True)
            contrast = graycoprops(glcm, 'contrast')[0,0]
            homogeneity = graycoprops(glcm, 'homogeneity')[0, 0]
            energy = graycoprops(glcm, 'energy')[0, 0]


            relative_path =os.path.relpath(root,preprocessed_path)
            glcm_features.append({
                'video': relative_path,
                'frame': frame_file,
                'contrast': contrast,
                'homogeneity': homogeneity,
                'energy': energy
            })

                
csv_folder = os.path.join(Texture,"Texture")
os.makedirs(csv_folder,exist_ok=True)

df = pd.DataFrame(glcm_features)
output_file = os.path.join(csv_folder, "Texture.csv")
df.to_csv(output_file, index=False)
print(f"Saved all features → {output_file}")
