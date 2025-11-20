import cv2
import os
import pandas as pd

preprocessed_path = "/Users/joelabishek/Documents/Waves Analysis/preprocessed_videos"
shape_contours = "/Users/joelabishek/Documents/Waves Analysis/Statistical_features"

spatial_features =[]
for root,dirs,files in os.walk(preprocessed_path):
    for frame_file in sorted(files):
        if frame_file.endswith((".jpg")):
            frame_path = os.path.join(root,frame_file)
            frame = cv2.imread(frame_path,cv2.IMREAD_GRAYSCALE)

            edges = cv2.Canny(frame,50,150)

            contours,_ = cv2.findContours(edges,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            if len(contours) == 0:
                continue
            contour = max(contours,key = cv2.contourArea)
            contour_frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
            cv2.drawContours(contour_frame,[contour],-1, (0,255,0),2)

            hull = cv2.convexHull(contour)

            hull_frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
            cv2.drawContours(hull_frame, [hull], -1, (255,0,0),2)

            x,y,w,h = cv2.boundingRect(contour)
            aspect_ratio = float(w)/h

            area = cv2.contourArea(contour)
            hull_area = cv2.contourArea(hull)
            solidity = area/hull_area if hull_area != 0 else 0

            moments =cv2.moments(contour)
            hu_moments =cv2.HuMoments(moments).flatten()

            features ={
                'Frame': frame_file,
                'Aspect_Ratio': aspect_ratio,
                'Solidity': solidity,
                'Global Spread': hu_moments[0],
                'Symmetry': hu_moments[1],
                'Directional Tilt': hu_moments[2],
                'Curvature Sharpness': hu_moments[3],
                'Irregularity': hu_moments[4],
                'Fine Symmetry': hu_moments[5],
                'Overall Shape Signature': hu_moments[6]
            }
            spatial_features.append(features)

df = pd.DataFrame(spatial_features)
csv_folder = os.path.join(shape_contours, "Shape_Contours")
os.makedirs(csv_folder, exist_ok=True)
output_path = os.path.join(csv_folder, "Shape_Contours.csv")
df.to_csv(output_path, index=False)
print(f" Saved all features → {output_path}")
