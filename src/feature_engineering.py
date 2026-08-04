# import os
# import pandas as pd
# import sys
# from sklearn.model_selection import train_test_split
# from sklearn.feature_selection import mutual_info_classif
# from src.logger import get_logger
# from src.custom_exception import CustomException
# from config.paths_config import *
# from utils.helpers import *
# logger = get_logger(__name__)

# class FeatureEngineer:
#     def __init__(self):
#         self.data_path = PROCESSED_DATA_PATH
#         self.df = None
#         self.label_mapping = {}

#     def load_data(self):
#         try:
#             logger.info("Loading Data")
#             self.df = pd.read_csv(self.data_path)
#             logger.info("Data Loaded Successfully")
#         except Exception as e:
#             logger.error(f"Error while loading data {e}")
#             raise CustomException("Error while loading data", sys)

#     def feature_construction(self):
#         try:
#             logger.info("Started Feature Construction")
#             self.df["Total Delay"] = self.df['Departure Delay in Minutes'] + self.df["Arrival Delay in Minutes"]
#             self.df['Delay Ratio'] = self.df['Total Delay'] / (self.df["Flight Distance"] + 1)
#             logger.info("Feature Construction done successfully")
#         except Exception as e:
#             logger.error(f"Error while feature construction  {e}")
#             raise CustomException("Error while feature construction ", sys)

#     def bin_age(self):
#         try:
#             logger.info("Starting Binning of Age Columns")
#             self.df["Age Group"] = pd.cut(self.df['Age'], bins=[0,18,30,50,100], labels=["child","Youngster","Adult","Senior"])
#             logger.info("Binning of Age Column Successfull")

#         except Exception as e:
#             logger.error(f"Error while binning   {e}")
#             raise CustomException("Error while binning  ", sys)

#     def label_encoding(self):
#         try:
#             columns_to_encode=['Gender','Customer Type','Type of Travel','Class','satisfaction','Age Group']
#             logger.info(f"Performing Label encoding on {columns_to_encode}")

#             self.df,self.label_mapping=label_encode(self.df,columns_to_encode)

#             for col,mapping in self.label_mapping.items():
#                 logger.info(f"Mapping for {col} : {mapping}")

#             logger.info("Label Encoding Successfull")


#         except Exception as e:
#             logger.error(f"Error while label encoding {e}")
#             raise CustomException("Error while label encoding ", sys)

#     def feature_selection(self):
#         try:
#             logger.info("Starting Feature Selection")
#             X= self.df.drop(columns="satisfaction")
#             y= self.df['satisfaction']
#             X_train,X_test,y_train,y_test= train_test_split(X,y,test_size=0.20, random_state=42)
#             mutual_info= mutual_info_classif(X_train,y_train,discrete_features=True)
#             mutual_info_df= pd.DataFrame({
#                 'Feature': X.columns,
#                 'Mutual Information': mutual_info
#             }).sort_values(by='Mutual Information',ascending=False)
#             logger.info(f"Mutual Information Table is : \n{mutual_info_df}")
#             top_features = mutual_info_df.head(12)['Feature'].tolist()
#             self.df=self.df[top_features + ['satisfaction']]
#             logger.info(f"Top Features : {top_features}")
#             logger.info("Feature")
#         except Exception as e:
#             logger.error(f"Error while feature selection {e}")
#             raise CustomException("Error while feature selection", sys)     


#     def save_data(self):
#         try:
#             logger.info("Saving your data")
#             os.makedirs(ENGINEERED_DIR,exist_ok=True)
#             self.df.to_csv(ENGINEERED_DATA_PATH, index=False)
#             logger.info(f"Data Saved successfully at {ENGINEERED_DATA_PATH}")
#         except Exception as e:
#             logger.error(f"Error while saving data {e}")
#             raise CustomException("Error while saving data", sys)

#     def run(self):
#         try:
#             logger.info("Starting your feature engineering pipeline")
#             self.load_data()
#             self.feature_selection()
#             self.bin_age()
#             self.label_encoding()
#             self.feature_selection()
#             self.save_data()
#             logger.info("Your Feature Engineering successfully Done...")
#         except Exception as e:
#             logger.error(f"Error in Feature Engineering in pipline {e}")
#             raise CustomException("Error in Feature Engineering in pipline", sys)
#         finally:
#             logger.info("End of Feature Engineering pipeline")

# if __name__ == "__main__":
#     feature_engineer=FeatureEngineer()
#     feature_engineer.run()
import os
import sys
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_selection import mutual_info_classif

from src.logger import get_logger
from src.custom_exception import CustomException
from config.paths_config import *
from utils.helpers import label_encode

logger = get_logger(__name__)


class FeatureEngineer:

    def __init__(self):
        self.data_path = PROCESSED_DATA_PATH
        self.df = None
        self.label_mapping = {}

    def load_data(self):
        try:
            logger.info("Loading Data")
            self.df = pd.read_csv(self.data_path)
            logger.info("Data Loaded Successfully")

        except Exception as e:
            logger.exception(e)
            raise CustomException("Error while loading data", sys)

    def feature_construction(self):
        try:
            logger.info("Started Feature Construction")

            self.df["Total Delay"] = (
                self.df["Departure Delay in Minutes"]
                + self.df["Arrival Delay in Minutes"]
            )

            self.df["Delay Ratio"] = (
                self.df["Total Delay"]
                / (self.df["Flight Distance"] + 1)
            )

            logger.info("Feature Construction completed")

        except Exception as e:
            logger.exception(e)
            raise CustomException("Error while feature construction", sys)

    def bin_age(self):
        try:
            logger.info("Starting Age Binning")

            self.df["Age Group"] = pd.cut(
                self.df["Age"],
                bins=[0, 18, 30, 50, 100],
                labels=["Child", "Youngster", "Adult", "Senior"]
            )

            logger.info("Age Binning completed")

        except Exception as e:
            logger.exception(e)
            raise CustomException("Error while age binning", sys)

    def label_encoding(self):
        try:
            columns_to_encode = [
                "Gender",
                "Customer Type",
                "Type of Travel",
                "Class",
                "Age Group",
                "satisfaction"
            ]

            logger.info(f"Encoding columns: {columns_to_encode}")

            self.df, self.label_mapping = label_encode(
                self.df,
                columns_to_encode
            )
            for col,mapping in self.label_mapping.items():
                logger.info(f"Mapping for {col} : {mapping}")

            logger.info("Label Encoding completed")

        except Exception as e:
            logger.exception(e)
            raise CustomException("Error while label encoding", sys)

    def feature_selection(self):
        try:
            logger.info("Starting Feature Selection")

            X = self.df.drop(columns=["satisfaction"])
            y = self.df["satisfaction"]

            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=0.2,
                random_state=42
            )

            mutual_info = mutual_info_classif(
                X_train,
                y_train,
                discrete_features="auto",
                random_state=42
            )

            mutual_info_df = pd.DataFrame({
                "Feature": X.columns,
                "Mutual Information": mutual_info
            })

            mutual_info_df = mutual_info_df.sort_values(
                by="Mutual Information",
                ascending=False
            )

            logger.info(f"\n{mutual_info_df}")

            top_features = mutual_info_df.head(12)["Feature"].tolist()

            self.df = self.df[top_features + ["satisfaction"]]

            logger.info(f"Top Features: {top_features}")
            logger.info("Feature Selection completed")

        except Exception as e:
            logger.exception(e)
            raise CustomException("Error while feature selection", sys)

    def save_data(self):
        try:
            logger.info("Saving engineered data")

            os.makedirs(ENGINEERED_DIR, exist_ok=True)

            self.df.to_csv(
                ENGINEERED_DATA_PATH,
                index=False
            )

            logger.info(
                f"Data saved successfully at {ENGINEERED_DATA_PATH}"
            )

        except Exception as e:
            logger.exception(e)
            raise CustomException("Error while saving data", sys)

    def run(self):
        try:
            logger.info("Starting Feature Engineering Pipeline")

            # 1. Load data
            self.load_data()

            # 2. Create new features
            self.feature_construction()

            # 3. Create Age Group
            self.bin_age()

            # 4. Convert categorical columns to numbers
            self.label_encoding()

            # 5. Select important features
            self.feature_selection()

            # 6. Save dataset
            self.save_data()

            logger.info("Feature Engineering completed successfully")

        except Exception as e:
            logger.exception(e)

        finally:
            logger.info("End of Feature Engineering Pipeline")


if __name__ == "__main__":
    feature_engineer = FeatureEngineer()
    feature_engineer.run()


        
