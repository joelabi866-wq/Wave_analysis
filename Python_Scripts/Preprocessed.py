import cv2
import os

Raw_path = "/Users/joelabishek/Documents/Waves Analysis/Ocean_videos"
processed_path = "/Users/joelabishek/Documents/Waves Analysis/Processed_videos"
os.makedirs(processed_path,exist_ok=True)

for video_file in os.listdir(Raw_path):
    if video_file.endswith((".mp4",".MOV",".mov",".avi")):
        video_path = os.path.join(Raw_path,video_file)
        cap = cv2.VideoCapture(video_path)


        video_name = os.path.splitext(video_file)[0]
        output_folder = os.path.join(processed_path,video_name)
        os.makedirs(output_folder,exist_ok=True)

        frame_count = 0
        saved_count = 0
        success,frame = cap.read()

        while success:
            if frame_count % 10 == 0:
                frame_filename = os.path.join(output_folder,f"frame_{frame_count}.jpg")
                cv2.imwrite(frame_filename, frame)
                saved_count += 1
            success, frame = cap.read()
            frame_count += 1
        cap.release()
        print("Extracted", saved_count, "frames from", video_file)

preprocessed_path = "/Users/joelabishek/Documents/Waves Analysis/Preprocessed_videos"
os.makedirs(preprocessed_path,exist_ok = True)

for root,dirs,files in os.walk(processed_path):
    for frame_file in files:
        if frame_file.endswith((".jpg",".png")):
            frame_path =os.path.join(root,frame_file)
            frame = cv2.imread(frame_path)

            if frame is None:
                continue

            relative_folder =os.path.relpath(root, processed_path)
            save_folder = os.path.join(preprocessed_path,relative_folder)
            os.makedirs(save_folder,exist_ok=True)

            frame_resized = cv2.resize(frame,(224,224))

            gray =cv2.cvtColor(frame_resized, cv2.COLOR_BGR2GRAY)

            blur = cv2.GaussianBlur(gray, (5,5),0)

            normalized = blur/ 255.0

            save_path =os.path.join(save_folder,frame_file)
            cv2.imwrite(save_path,(normalized * 255).astype("uint8"))

print("Frame preprocessed completed")





