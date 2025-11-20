import cv2
import os
import numpy as np

Temporal_features = "/Users/joelabishek/Documents/Waves Analysis/Temporal_features"
preprocessed_file = "/Users/joelabishek/Documents/Waves Analysis/preprocessed_videos"

methods =["Frame_Difference","Optical_Flow_Mag","Motion_Energy","Optical_Flow_Ang"]
for method in methods:
    os.makedirs(os.path.join(Temporal_features,method),exist_ok=True)

for root,dirs,files in os.walk(preprocessed_file):
    img_frame=[]
    for file in sorted(files):
        if file.endswith((".jpg",".png")):
            img_frame.append(file)

    if not img_frame:
       continue
    tau = 10
    prev_gray = cv2.imread(os.path.join(root,img_frame[0]),cv2.IMREAD_GRAYSCALE)
    mhi =np.zeros_like(prev_gray,dtype=np.float32)

    for frame in range(1,len(img_frame)):
        curr_gray = cv2.imread(os.path.join(root,img_frame[frame]),cv2.IMREAD_GRAYSCALE)
        
        #Frame Difference:
        diff = cv2.absdiff(prev_gray,curr_gray)
        _,thresh = cv2.threshold(diff,30,255,cv2.THRESH_BINARY)
        
        kernel = np.ones((3,3),np.uint8)
        motion_mask = cv2.dilate(thresh,kernel,iterations=2)
 
       #Optical Flow
        flow =cv2.calcOpticalFlowFarneback(prev_gray,curr_gray,None,0.5,3,15,3,5,1.2,0)
        mag,ang =cv2.cartToPolar(flow[...,0],flow[...,1])
        mag_img =np.uint8(255*mag/np.max(mag))
        ang_img = np.uint8(255 * ang / (2 * np.pi))
        ang_color = cv2.applyColorMap(ang_img, cv2.COLORMAP_HSV)


        #Motion Energy
        _,motion =cv2.threshold(diff,30,1,cv2.THRESH_BINARY)
        mhi =np.where(motion==1,tau,np.maximum(0,mhi-1))
        mhi_vis = np.uint8((mhi / tau) * 255)


        relative_path = os.path.relpath(root,preprocessed_file)
        for method in methods:
            output_folder = os.path.join(Temporal_features,method,relative_path)
            os.makedirs(output_folder,exist_ok=True)
            
        output_file = f"diff_{img_frame[frame]}"
        cv2.imwrite(os.path.join(Temporal_features,"Frame_Difference",relative_path,output_file),motion_mask)
        cv2.imwrite(os.path.join(Temporal_features,"Optical_Flow_Mag",relative_path,output_file),mag_img)
        cv2.imwrite(os.path.join(Temporal_features,"Motion_Energy",relative_path,output_file),mhi_vis)
        cv2.imwrite(os.path.join(Temporal_features,"Optical_Flow_Ang",relative_path,output_file),ang_img)

        prev_gray = curr_gray.copy()

        print(f"Processed file :{img_frame[frame]} in {relative_path}")