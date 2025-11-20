import pandas as pd
import numpy as np
import os


statistical_folder = "/Users/joelabishek/Documents/Waves Analysis/Statistical_features"

dfs =[]
for root,dirs,files in os.walk(statistical_folder):
    for file in files:
        if file.endswith(".csv"):
            file_path = os.path.join(root,file)
            df =pd.read_csv(file_path)
            dfs.append(df)

merge_file = pd.concat(dfs,axis=1)
output_file = os.path.join(statistical_folder, "merged_statistical_features.csv")
merge_file.to_csv(output_file, index=False)
print(" All statistical features merged successfully!")



