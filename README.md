# MLflow Wine Quality Prediction on AWS

End-to-end MLOps project that trains an **ElasticNet** regression model on the
[UCI Wine Quality dataset](https://archive.ics.uci.edu/ml/datasets/wine+quality),
tracks experiments and registers the model on a **remote MLflow server** running on
**AWS EC2**, and stores model artifacts in **Amazon S3**.

**Stack:** MLflow 3.12 · AWS EC2 (Ubuntu) · Amazon S3 · scikit-learn · Python 3.12

---

## Architecture

![Model workflow](images/model_worflow.png)

- **Client** (`app.py`) trains the model and logs to the remote tracking server via `MLFLOW_TRACKING_URI`.
- **Backend store** (parameters, metrics, run metadata, model registry): SQLite (`mlflow.db`) on the EC2 instance.
- **Artifact store** (serialized models, signatures, environment files): Amazon S3.

---

## Results

A single run (`alpha=0.5`, `l1_ratio=0.5`) tracked end to end on the remote server.

### Run overview — parameters, metrics, and the registered model
![MLflow run overview](images/Run_overview.png)

### Logged metrics (RMSE / MAE / R²)
![MLflow logged metrics](images/Logged_metrics.png)

### Model artifacts (MLmodel descriptor pointing to S3)
![MLflow model artifacts](images/Model_artifacts.png)

### Artifacts persisted in the S3 bucket
![S3 artifact objects](images/Artifacts_s3.png)

---

## Setup

### 1. AWS Console preparation

1. Log in to the AWS Console.
2. Create an **IAM user** with programmatic access and permission to read/write the
   bucket. `AdministratorAccess` is the quickest path for a learning project, but for
   anything beyond that scope the user down to `AmazonS3FullAccess` (or a bucket-scoped
   policy).
3. Create an **S3 bucket** (this project uses `mlflowtrackingbuccket`).
4. Launch an **EC2 instance** (Ubuntu, `t3.micro` is sufficient).
5. In the instance's **Security Group**, open inbound:
   - **22 (SSH)** — to connect.
   - **5000 (TCP)** — the MLflow server port. (Restrict the source to your own IP
     rather than `0.0.0.0/0` if you don't want it exposed to the whole internet.)

### 2. EC2 server setup

SSH into the instance and install the tooling:

```bash
sudo apt update
sudo apt install -y python3-pip python3-venv

# pipenv-managed environment
pip3 install --user pipenv

mkdir -p ~/mlflow && cd ~/mlflow
pipenv install mlflow boto3 awscli
```

`boto3` is required for the S3 artifact store; `awscli` is used to configure credentials.

### 3. Add swap (important on t3.micro)

A `t3.micro` has only **1 GiB of RAM**, and the MLflow 3.x server gets killed by the
OOM killer on startup without headroom. Add a swap file once:

```bash
sudo fallocate -l 2G /swapfile
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
free -h   # confirm ~2.0Gi of swap
```

### 4. Configure AWS credentials (on the machine that uploads artifacts)

```bash
pipenv run aws configure
# AWS Access Key ID:     <your key>
# AWS Secret Access Key: <your secret>
# Default region name:   us-east-1
```

> Alternatively, attach an **IAM role** with S3 access to the EC2 instance instead of
> using static keys.

### 5. Launch the MLflow tracking server

```bash
pipenv shell   # or: source <your-venv>/bin/activate

mlflow server \
  --host 0.0.0.0 \
  --port 5000 \
  --workers 1 \
  --allowed-hosts "ec2-100-54-231-73.compute-1.amazonaws.com:5000,localhost:5000,127.0.0.1:5000" \
  --cors-allowed-origins "http://ec2-100-54-231-73.compute-1.amazonaws.com:5000" \
  --backend-store-uri sqlite:///mlflow.db \
  --default-artifact-root s3://mlflowtrackingbuccket
```

Flag notes:
- `--workers 1` keeps memory low enough for a `t3.micro`.
- `--allowed-hosts` and `--cors-allowed-origins` are **required on MLflow 3.5+** — the
  server now validates the `Host` and `Origin` headers to block DNS-rebinding attacks
  (CVE-2025-14279). Without them the UI returns *"Invalid Host header"* and the API
  calls are rejected with `403 Forbidden`.
- Replace the EC2 DNS name with your own. It changes every time the instance is
  stopped/started unless you attach an **Elastic IP**.

The UI is then available at `http://<your-ec2-public-dns>:5000`.

---

## Running the training job (client side)

On your local machine, point MLflow at the remote server and run the script:

```bash
export MLFLOW_TRACKING_URI=http://ec2-100-54-231-73.compute-1.amazonaws.com:5000
python app.py 0.5 0.5     # args: alpha l1_ratio
```

The run's parameters, metrics, and the `ElasticNetWineModel` registry entry appear in
the MLflow UI; the serialized model and its environment files land in the S3 bucket.

---

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `Invalid Host header - possible DNS rebinding attack detected` | MLflow 3.5+ rejects unknown `Host` headers | Add `--allowed-hosts "<dns>:5000,localhost:5000,127.0.0.1:5000"` |
| `403 Forbidden` / *Blocked cross-origin request* in the server log; UI panels fail to load | `Origin` header not allowlisted | Add `--cors-allowed-origins "http://<dns>:5000"` |
| Server prints `Killed` during startup | Out of memory on `t3.micro` (1 GiB) | Add swap + run with `--workers 1` |
| `0.0.0.0 refused to connect` in the browser | `0.0.0.0` is a bind address, not a browsable URL | Use `http://<ec2-public-dns>:5000` |
| `RESOURCE_DOES_NOT_EXIST: Run with id=... not found` | `set_tracking_uri()` called *after* the run started | Set the tracking URI **before** `mlflow.start_run()` |
| `AccessDenied` / `NoCredentialsError` when logging the model | No S3 credentials on the uploading machine | `aws configure` or attach an IAM role with S3 access |

---

## Notes

- The auto-assigned EC2 public DNS/IP **changes on every stop/start**. Update the URL,
  `--allowed-hosts`, `--cors-allowed-origins`, and `MLFLOW_TRACKING_URI` accordingly, or
  attach an Elastic IP for a stable address.
- Stop the instance when not in use to avoid compute and public-IPv4 charges; the small
  EBS storage cost continues while stopped.