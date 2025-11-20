import cv2
import os
import numpy as np
import pandas as pd
from skimage.feature import local_binary_pattern
from skimage.filters import gabor

Saptial_features = "/Users/joelabishek/Documents/Waves Analysis/Spatial_features"
preprocessed_file = "/Users/joelabishek/Documents/Waves Analysis/preprocessed_videos"

methods = ["Canny","Contours","Hull","Shi_Tomasi","LDP","Gabor"]
for method in methods:
    os.makedirs(os.path.join(Saptial_features,method),exist_ok=True)

for root,dirs,files in os.walk(preprocessed_file):
    for frame_file in sorted(files):
        if frame_file.endswith((".jpg",".png")):
            frame_path =os.path.join(root,frame_file)
            frame = cv2.imread(frame_path,cv2.IMREAD_GRAYSCALE)
            #Edge detection:
            canny = cv2.Canny(frame,50,150)

            # Shape Detection 
            contours,_ =cv2.findContours(canny,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
            if len(contours) == 0:
                continue
            contour = max(contours,key = cv2.contourArea)
            hull = cv2.convexHull(contour)

            # corner detection:
            tomasi = cv2.goodFeaturesToTrack(frame,200,0.01,10)

            # Texture Detection:
            radius = 1
            n_points = 8 * radius
            ldp = local_binary_pattern(frame,n_points,radius,method= "uniform")
            ldp_unit = np.uint8((ldp/ldp.max()) * 255)

            gabor_response = gabor(frame,frequency= 0.6)[0]
            gabor_unit = np.uint8((gabor_response/gabor_response.max()) * 255)

            relative_path = os.path.relpath(root,preprocessed_file)
            for method in methods:
                save_folder = os.path.join(Saptial_features,method,relative_path)
                os.makedirs(save_folder,exist_ok=True)

            cv2.imwrite(os.path.join(Saptial_features,"Canny",relative_path,frame_file),canny)

            canvas_contours_bgr = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
            cv2.drawContours(canvas_contours_bgr,[contour], -1, (0, 0, 255), 2)
            cv2.imwrite(os.path.join(Saptial_features,"Contours",relative_path,frame_file),canvas_contours_bgr)

            canvas_hull_bgr = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
            cv2.drawContours(canvas_hull_bgr, [hull], -1, (0, 255, 0), 2)  
            cv2.imwrite(os.path.join(Saptial_features,"Hull",relative_path,frame_file),canvas_hull_bgr)
            
            shi_img = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
            if tomasi is not None:
                for x, y in tomasi.reshape(-1, 2):
                    cv2.circle(shi_img, (int(x), int(y)), 3, (0, 255, 0), -1)
            cv2.imwrite(os.path.join(Saptial_features,"Shi_Tomasi",relative_path,frame_file),shi_img)

            cv2.imwrite(os.path.join(Saptial_features,"LDP",relative_path,frame_file),ldp_unit)
            cv2.imwrite(os.path.join(Saptial_features,"Gabor",relative_path,frame_file),gabor_unit)

            print(f" Processed: {frame_file} in {relative_path}")





