import os
import pandas as pd
import joblib
from pandas.io.common import file_path_to_url
from pyexpat import features
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import config

class ForensicTrainer:
    def __init__(self,extractor):
        self.extractor=extractor
        self.model = RandomForestClassifier(n_estimators=100,random_state=42)
        self.data=[]

    def save_model(self, file_name="forensic_model.joblib"):
        joblib.dump(self.model, file_name)
        print(f"\n[SUCCESS] AI Model saved as: {file_name}")

    def load_dataset(self):

        print(f"---Scanning data from: {config.DATA_PATH}---")
        count = 0
        for folder_name,label in config.CATEGORIES.items():
            folder_path=os.path.join(config.DATA_PATH, folder_name)

            if not os.path.exists(folder_path):
                print(f" [!] Warning: Folder {folder_path} not found.")
                continue
            for file_name in os.listdir(folder_path):

                if file_name.lower().endswith(('.wav', '.mp3', '.flac', '.ogg', '.m4a')):
                    file_path = os.path.join(folder_path,file_name)
                    print(f"  > Processing: {folder_name}/{file_name} ")

                    features=self.extractor.compute_features(file_path)
                    if features:
                        features['label']=label
                        self.data.append(features)
                count += 1
                if count % 500 == 0:
                    print(f"--- [PROGRESS] Analyzed {count} / 52,000 files ---")
        return pd.DataFrame(self.data)


    def train(self,df):
        if df.empty:
            return None
        x=df[config.FEATURE_COLUMNS]
        y=df['label']

        X_train,X_test,Y_train,Y_test = train_test_split(x,y,test_size=0.2, random_state=42)

        self.model.fit(X_train,Y_train)

        y_pred=self.model.predict(X_test)
        accuracy = accuracy_score(Y_test,y_pred)
        return x.columns,accuracy

    def get_important(self,features_name):
        importances = self.model.feature_importances_
        return sorted(zip(features_name,importances), key=lambda x:x[1], reverse=True)

