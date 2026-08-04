import os
import sys
import pandas as pd

from config.paths_config import *
from src.logger import get_logger
from src.custom_exception import CustomException


logger = get_logger(__name__)


class DataProcessor:
    def __init__(self):
        self.train_path = TRAIN_DATA_PATH
        self.process_data_path = PROCESSED_DATA_PATH

    def load_data(self):
        try:
            logger.info("Data Processing Started")
            df = pd.read_csv(self.train_path)
            logger.info(f"Data read successful: Data Shape: {df.shape}")
            return df

        except Exception as e:
            logger.exception(e)
            raise CustomException(f"Error while loading data: {e}", sys)

    def drop_unncessary_columns(self, df, columns):
        try:
            logger.info(f"Dropping unnecessary columns: {columns}")

            df = df.drop(columns=columns)

            logger.info(f"Columns dropped successfully: Shape = {df.shape}")
            return df

        except Exception as e:
            logger.exception(e)
            raise CustomException(f"Error while dropping columns: {e}", sys)

    def handle_outliers(self, df, columns):
        try:
            logger.info(f"Handling outliers: Columns = {columns}")

            for column in columns:
                Q1 = df[column].quantile(0.25)
                Q3 = df[column].quantile(0.75)

                IQR = Q3 - Q1

                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR

                df[column] = df[column].clip(
                    lower=lower_bound,
                    upper=upper_bound
                )

            logger.info(f"Outliers handled successfully: Shape = {df.shape}")
            return df

        except Exception as e:
            logger.exception(e)
            raise CustomException(f"Error while handling outliers: {e}", sys)

    def handle_null_values(self, df, columns):
        try:
            logger.info("Handling null values")

            if isinstance(columns, str):
                columns = [columns]

            df[columns] = df[columns].fillna(df[columns].median())

            logger.info(f"Missing values handled successfully: Shape = {df.shape}")

            return df

        except Exception as e:
            logger.exception(e)
            raise CustomException(f"Error while handling null values: {e}", sys)

    def save_data(self, df):
        try:
            logger.info("Saving processed data...")

            os.makedirs(PROCESSED_DIR, exist_ok=True)

            df.to_csv(self.process_data_path, index=False)

            logger.info(f"Processed data saved successfully at {self.process_data_path}")

        except Exception as e:
            logger.exception(e)
            raise CustomException(f"Error while saving data: {e}", sys)

    def run(self):
        try:
            logger.info("Starting the data processing pipeline")

            df = self.load_data()

            df = self.drop_unncessary_columns(
                df,
                ["MyUnknownColumn", "id"]
            )

            columns_to_handle = [
                "Flight Distance",
                "Departure Delay in Minutes",
                "Arrival Delay in Minutes",
                "Checkin service"
            ]

            df = self.handle_outliers(df, columns_to_handle)

            df = self.handle_null_values(
                df,
                "Arrival Delay in Minutes"
            )

            self.save_data(df)

            logger.info("Data processing pipeline completed successfully.")

        except CustomException as ce:
            logger.error(f"Pipeline failed: {ce}")

        except Exception as e:
            logger.exception(e)


if __name__ == "__main__":
    processor = DataProcessor()
    processor.run()