import os
import cv2
import numpy as np

frequency_file ="/Users/joelabishek/Documents/Waves Analysis/Frequency_Features"
preprocessed_file = "/Users/joelabishek/Documents/Waves Analysis/preprocessed_videos"

methods =["FFT","DCT"]
for method in methods:
    os.makedirs(os.path.join(frequency_file,method),exist_ok=True)

for root,dirs,files in os.walk(preprocessed_file):
    for file in files:
        if file.endswith((".jpg",".png")):
            frame_path =os.path.join(root,file)
            frame =cv2.imread(frame_path,cv2.IMREAD_GRAYSCALE)

            f = np.fft.fft2(frame)
            fshift =np.fft.fftshift(f)
            mag =20*np.log(np.abs(fshift)+1)

            magnitude = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
            magnitude_spectrum = magnitude.astype(np.uint8)


            frame_float = np.float32(frame) / 255.0  
            dct = cv2.dct(frame_float)

            dct_log = np.abs(dct)
            dct_log_norm = cv2.normalize(dct_log, None, 0, 255, cv2.NORM_MINMAX)
            dct_image = np.uint8(dct_log_norm)

            relative_folder =os.path.relpath(root,preprocessed_file)
            for method in methods:
                save_folder =os.path.join(frequency_file,method,relative_folder)
                os.makedirs(save_folder,exist_ok=True)

            cv2.imwrite(os.path.join(frequency_file,"FFT",relative_folder,file),magnitude_spectrum)
            cv2.imwrite(os.path.join(frequency_file,"DCT",relative_folder,file),dct_image)

            print(f"Progressed file : {file} in {relative_folder}")
                  
