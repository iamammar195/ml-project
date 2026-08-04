import os
import pandas as pd
import sys
import joblib
import json
from sklearn.model_selection import train_test_split,GridSearchCV
from sklearn.metrics import accuracy_score, precision_score,recall_score,f1_score, confusion_matrix
import lightgbm as lgb
import mlflow
import mlflow.sklearn
from src.logger import get_logger
from src.custom_exception import CustomException
from config.paths_config import *

logger = get_logger(__name__)

class ModelTraining:
    def __init__(self,data_path,params_path,model_save_path,experiment_name="Model_Training_Experiment"):
        self.data_path = data_path
        self.params_path = params_path
        self.model_save_path = model_save_path
        self.experiment_name = experiment_name
        self.best_model = None
        self.metrics = None

    def load_data(self):
        try:
            logger.info(f"Data Loading for model training")
            data = pd.read_csv(self.data_path)
            logger.info(f"Data Loaded successfully for model training")
            return data
        except Exception as e:
            logger.error(f"Error occurred while loading data for model training: {e}")
            raise CustomException(e,sys)
    def split_data(self,data):
        try:
            logger.info("Data  Splitting for model training")
            X = data.drop(columns=["satisfaction"])
            y = data["satisfaction"]

            X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)
            logger.info("Data Splitting Done")

            return X_train, X_test, y_train,y_test
        except Exception as e:
            logger.error(f"Error occurred while splitting data for model training: {e}")
            raise CustomException(e,sys)

    def train_model(self,X_train,y_train,params):
        try:
            logger.info("Training model started")
            lgbm= lgb.LGBMClassifier()
            grid_search = GridSearchCV(lgbm,param_grid=params,cv=3,scoring="accuracy")
            grid_search.fit(X_train,y_train)
            logger.info("Model training completed")

            self.best_model=grid_search.best_estimator_
            return  grid_search.best_params_
        except Exception as e:
            logger.error(f"Error while training model data : {e}")
            raise CustomException(e,sys)


    def evaluate_model(self,X_test,y_test):
        try:
            logger.info("Model evaluation started")
            y_pred= self.best_model.predict(X_test)
            self.metrics={
                "accuracy": accuracy_score(y_test,y_pred),
                "precision": precision_score(y_test,y_pred,average="weighted"),
                "recall": recall_score(y_test,y_pred,average="weighted"),
                "f1_score": f1_score(y_test,y_pred,average="weighted"),
                "confusion_matrix": confusion_matrix(y_test,y_pred).tolist()       
            }
            logger.info(f"Model evaluation completed : {self.metrics}")
            return self.metrics
        except Exception as e:
            logger.error(f"Error while evaluating model data : {e}")
            raise CustomException(e,sys)

    def save_model(self):
        try:
            logger.info("Saving model started")
            os.makedirs(os.path.dirname(self.model_save_path),exist_ok=True)
            joblib.dump(self.best_model,self.model_save_path)
            logger.info(f"Model saved successfully at {self.model_save_path}")
        except Exception as e:
            logger.error(f"Error while saving model data : {e}")
            raise CustomException(e,sys)

    def run(self):
        try:
            mlflow.set_experiment(self.experiment_name)
            with mlflow.start_run():
                data=self.load_data()
                X_train, X_test, y_train, y_test = self.split_data(data)
                with open(self.params_path,"r") as f:
                    params = json.load(f)
                logger.info(f"loaded hyperparameters from {self.params_path}: {params}")
                mlflow.log_params({f"grid_search_{key}": value for key, value in params.items()})
                best_params = self.train_model(X_train,y_train,params)
                logger.info(f"Best hyperparameters found: {best_params}")
                mlflow.log_params({f"best_{key}": value for key, value in best_params.items()})
                metrics = self.evaluate_model(X_test,y_test)

                for metric,value in metrics.items():
                    if metric != "confusion_matrix":
                        mlflow.log_metric(metric,value)

                self.save_model()
                mlflow.sklearn.log_model(
                    sk_model=self.best_model,
                    artifact_path="model",
                    serialization_format="cloudpickle",
                )

        except Exception as e:
            logger.error(f"Error in model training pipeline:", (str(e)))
            mlflow.end_run(status="FAILED")
            raise CustomException(e,sys)


if __name__=="__main__":

    model_training = ModelTraining(data_path=ENGINEERED_DATA_PATH, params_path=PARAMS_PATH, model_save_path=MODEL_SAVE_PATH)
    model_training.run()

        
