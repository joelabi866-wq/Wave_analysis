import cv2
import os
import numpy as np
import pandas as pd

preprocessed_path = "/Users/joelabishek/Documents/Waves Analysis/preprocessed_videos"

Frequency_feature = "/Users/joelabishek/Documents/Waves Analysis/Statistical_features"
os.makedirs(Frequency_feature,exist_ok=True)
Frequency_features = []
for root,dirs,files in os.walk(preprocessed_path):
    for file in files:
        if file.endswith((".jpg",".png")):
            frame_path =os.path.join(root,file)
            frame =cv2.imread(frame_path,cv2.IMREAD_GRAYSCALE)
            
            #FFT:
            f = np.fft.fft2(frame)
            fshift =np.fft.fftshift(f)
            mag =20*np.log(np.abs(fshift)+1)
            fft_low = mag[:20, :20].flatten()

            #DCT:
            frame_float = np.float32(frame) / 255.0  
            dct = cv2.dct(frame_float)
            dct_low = dct[:20, :20].flatten()

            Frequency_features.append({
                "FFT":fft_low,
                "DCT":dct_low
            })

csv_folder = os.path.join(Frequency_feature,"Frequency")
os.makedirs(csv_folder,exist_ok=True)

df = pd.DataFrame(Frequency_features)
output_file = os.path.join(csv_folder, "Frequency.csv")
df.to_csv(output_file, index=False)
print(f"Saved all features → {output_file}")

        


