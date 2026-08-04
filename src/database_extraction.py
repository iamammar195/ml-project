import os
import csv
import mysql.connector
from mysql.connector import Error
from config.db_config import DB_CONFIG
from src.logger import get_logger
from src.custom_exception import CustomException



logger = get_logger(__name__)

class MySQLDatabaseExtractor:
     
    def __init__(self,db_config):
        self.host = db_config["host"]
        self.user = db_config['user']
        self.password= db_config['password']
        self.database= db_config['database']
        self.table_name = db_config['table_name']
        self.connection = None

        logger.info("Your Database configuration has been set up")



    def connect(self):
        try:
            self.connection = mysql.connector.connect(
                host = self.host,
                user= self.user,
                password= self.password,
                database=self.database
            )
            if self.connection.is_connected():
                logger.info("Successfully connect to the Database")
        except Error as e:
            raise CustomException(f"Error while connnecting to the Database : {e}")

    def disconnect(self):
        if self.connection and self.connection.is_connected():
            self.connection.close()
            logger.info("Disconnected to the Database")


    def extract_to_csv(self,output_folder="./artifacts/raw"):
        try:
            if not self.connection or self.connection.is_connected():
                self.connect()

            cursor = self.connection.cursor()
            query = f"SELECT * FROM {self.table_name}"
            cursor.execute(query)

            rows = cursor.fetchall()
            columns = [desc[0] for desc in cursor.description]
            logger.info("Data Fetched Succesfully !!")

            os.makedirs(output_folder,exist_ok=True)
            csv_file_path= os.path.join(output_folder,"data.csv")

            with open(csv_file_path, mode="w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(columns)      # Header
                writer.writerows(rows)        # All records
                logger.info(f"Data successfully saved to {csv_file_path}")

        except Error as e:
            raise CustomException(f"Error in extracting DB due to SQL in : {e}")
        except CustomException as ce:
            logger.error(str(ce))
        finally:
            if "cursor" in locals():
                cursor.close()
            self.disconnect()

if __name__ == "__main__":
    try:
        extractor = MySQLDatabaseExtractor(DB_CONFIG)
        extractor.extract_to_csv()

    except CustomException as cs:
        logger.error(str(ce))










