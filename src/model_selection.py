from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    AdaBoostClassifier,
)

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier

import lightgbm as lgb
import xgboost as xgb
import pandas as pd
import matplotlib.pyplot as plt
import time
import sys

from torch.utils.tensorboard import SummaryWriter

from config.paths_config import ENGINEERED_DATA_PATH
from src.logger import get_logger
from src.custom_exception import CustomException

logger = get_logger(__name__)


class ModelSelection:
    def __init__(self, data_path):
        self.data_path = data_path

        run_id = time.strftime("%Y%m%d-%H%M%S")
        self.writer = SummaryWriter(log_dir=f"tensorboard_logs/run_{run_id}")

        self.models = {
            "Logistic Regression": LogisticRegression(max_iter=1000),
            "Random Forest": RandomForestClassifier(
                n_estimators=100,
                random_state=42,
                n_jobs=-1,
            ),
            "Gradient Boosting": GradientBoostingClassifier(
                n_estimators=100,
                random_state=42,
            ),
            "AdaBoost": AdaBoostClassifier(
                n_estimators=100,
                random_state=42,
            ),
            "Support Vector Classifier": SVC(),
            "K-Nearest Neighbors": KNeighborsClassifier(),
            "Decision Tree": DecisionTreeClassifier(random_state=42),
            "Naive Bayes": GaussianNB(),
            "LightGBM": lgb.LGBMClassifier(random_state=42),
            "XGBoost": xgb.XGBClassifier(
                eval_metric="mlogloss",
                random_state=42,
            ),
        }

        self.results = {}

    def load_data(self):
        try:
            logger.info("Loading engineered dataset...")

            df = pd.read_csv(self.data_path)

            # Sample 5% for faster experimentation
            df = df.sample(frac=0.1, random_state=42)

            X = df.drop(columns=["satisfaction"])
            y = df["satisfaction"]

            logger.info("Dataset loaded successfully.")

            return X, y

        except Exception:
            raise CustomException("Error while loading data.", sys)

    def split_data(self, X, y):
        try:
            logger.info("Splitting dataset...")

            return train_test_split(
                X,
                y,
                test_size=0.2,
                random_state=42,
                stratify=y,
            )

        except Exception:
            raise CustomException("Error while splitting data.", sys)

    def log_confusion_matrix(self, y_true, y_pred, step, model_name):
        cm = confusion_matrix(y_true, y_pred)

        fig, ax = plt.subplots(figsize=(5, 5))

        ax.imshow(cm, cmap="Blues")

        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center",
                    color="black",
                )

        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"{model_name} Confusion Matrix")

        self.writer.add_figure(
            f"Confusion Matrix/{model_name}",
            fig,
            global_step=step,
        )

        plt.close(fig)

    def train_and_evaluate(self, X_train, X_test, y_train, y_test):
        try:
            logger.info("Training started...")

            for step, (name, model) in enumerate(self.models.items()):

                logger.info(f"Training {name}...")

                model.fit(X_train, y_train)

                y_pred = model.predict(X_test)

                accuracy = accuracy_score(y_test, y_pred)
                precision = precision_score(
                    y_test,
                    y_pred,
                    average="weighted",
                    zero_division=0,
                )
                recall = recall_score(
                    y_test,
                    y_pred,
                    average="weighted",
                    zero_division=0,
                )
                f1 = f1_score(
                    y_test,
                    y_pred,
                    average="weighted",
                    zero_division=0,
                )

                self.results[name] = {
                    "Accuracy": accuracy,
                    "Precision": precision,
                    "Recall": recall,
                    "F1 Score": f1,
                }

                logger.info(
                    f"{name}\n"
                    f"Accuracy : {accuracy:.4f}\n"
                    f"Precision: {precision:.4f}\n"
                    f"Recall   : {recall:.4f}\n"
                    f"F1 Score : {f1:.4f}"
                )

                # TensorBoard Scalars
                self.writer.add_scalar(
                    f"Accuracy/{name}",
                    accuracy,
                    step,
                )

                self.writer.add_scalar(
                    f"Precision/{name}",
                    precision,
                    step,
                )

                self.writer.add_scalar(
                    f"Recall/{name}",
                    recall,
                    step,
                )

                self.writer.add_scalar(
                    f"F1 Score/{name}",
                    f1,
                    step,
                )

                # TensorBoard Text
                self.writer.add_text(
                    f"Metrics/{name}",
                    f"""
Accuracy : {accuracy:.4f}

Precision: {precision:.4f}

Recall   : {recall:.4f}

F1 Score : {f1:.4f}
                    """,
                    step,
                )

                # Confusion Matrix
                self.log_confusion_matrix(
                    y_test,
                    y_pred,
                    step,
                    name,
                )

            logger.info("Training completed.")

            self.writer.close()

        except Exception:
            self.writer.close()
            raise CustomException("Error during training.", sys)

    def display_results(self):
        logger.info("=" * 60)
        logger.info("Model Comparison")
        logger.info("=" * 60)

        result_df = pd.DataFrame(self.results).T

        result_df = result_df.sort_values(
            by="Accuracy",
            ascending=False,
        )

        print("\n")
        print(result_df)
        print("\n")

    def run(self):
        try:
            logger.info("Starting Model Selection Pipeline...")

            X, y = self.load_data()

            X_train, X_test, y_train, y_test = self.split_data(X, y)

            self.train_and_evaluate(
                X_train,
                X_test,
                y_train,
                y_test,
            )

            self.display_results()

            logger.info("Pipeline completed successfully.")

        except Exception:
            logger.error("Pipeline Failed.")
            raise CustomException("Pipeline Error.", sys)


if __name__ == "__main__":
    model_selection = ModelSelection(ENGINEERED_DATA_PATH)
    model_selection.run()