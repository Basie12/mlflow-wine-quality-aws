import sys
import logging
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
from mlflow.models.signature import infer_signature
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import ElasticNet

logging.basicConfig(level=logging.WARN)
logger = logging.getLogger(__name__)


def eval_metrics(actual, pred):
    rmse = np.sqrt(mean_squared_error(actual, pred))
    mae = mean_absolute_error(actual, pred)
    r2 = r2_score(actual, pred)
    return rmse, mae, r2


if __name__ == "__main__":
    # 1. Point at the remote tracking server BEFORE starting a run,
    #    so params, metrics, and the model all go to the same place.
    remote_server_url = "http://ec2-100-54-231-73.compute-1.amazonaws.com:5000"
    mlflow.set_tracking_uri(remote_server_url)
    tracking_url_type_store = urlparse(mlflow.get_tracking_uri()).scheme

    # 2. Load the wine-quality datasets (red + white combined). Fail loudly
    #    if the download breaks instead of leaving `combined` undefined.
    white_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-white.csv"
    red_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"
    try:
        red_df = pd.read_csv(red_url, sep=";")
        white_df = pd.read_csv(white_url, sep=";")
        red_df["type"] = 0
        white_df["type"] = 1
        combined = pd.concat([red_df, white_df], ignore_index=True)
    except Exception:
        logger.exception("Unable to download the wine-quality datasets. Check the URLs / connection.")
        sys.exit(1)

    print(combined.shape)
    print(combined["quality"].value_counts().sort_index())

    # 3. Train/test split, seeded for reproducibility.
    train, test = train_test_split(combined, random_state=42)
    train_x = train.drop(["quality"], axis=1)
    test_x = test.drop(["quality"], axis=1)
    train_y = train["quality"]   # Series, not DataFrame -> no DataConversionWarning
    test_y = test["quality"]

    # Hyperparameters from CLI args, defaulting to 0.5 / 0.5.
    alpha = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
    l1_ratio = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5

    with mlflow.start_run():
        lr = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, random_state=42)
        lr.fit(train_x, train_y)

        pred_quality = lr.predict(test_x)
        rmse, mae, r2 = eval_metrics(test_y, pred_quality)

        print("ElasticNet model (alpha={:f}, l1_ratio={:f}):".format(alpha, l1_ratio))
        print("  RMSE: %s" % rmse)
        print("  MAE:  %s" % mae)
        print("  R2:   %s" % r2)

        mlflow.log_param("alpha", alpha)
        mlflow.log_param("l1_ratio", l1_ratio)
        mlflow.log_metric("RMSE", rmse)
        mlflow.log_metric("MAE", mae)
        mlflow.log_metric("R2", r2)

        # 4. Capture a signature + input example so the registered model is usable.
        signature = infer_signature(train_x, lr.predict(train_x))
        input_example = train_x.iloc[:5]

        # 5. MLflow 3.x: use name= (artifact_path is deprecated).
        if tracking_url_type_store != "file":
            mlflow.sklearn.log_model(
                lr,
                name="model",
                signature=signature,
                input_example=input_example,
                registered_model_name="ElasticNetWineModel",
            )
        else:
            mlflow.sklearn.log_model(
                lr,
                name="model",
                signature=signature,
                input_example=input_example,
            )