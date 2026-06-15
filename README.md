# Hotel Reservation Project

A complete end-to-end machine learning project for hotel reservation prediction with full MLOps implementation, including cloud-based data management, experiment tracking, automated CI/CD pipeline, and production deployment on Google Cloud Platform.

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Tech Stack](#tech-stack)
- [Prerequisites](#prerequisites)
- [Project Setup](#project-setup)
  - [1. Initial Setup](#1-initial-setup)
  - [2. Database Setup with GCP Buckets](#2-database-setup-with-gcp-buckets)
  - [3. Project Installation](#3-project-installation)
  - [4. Data Ingestion with GCP](#4-data-ingestion-with-gcp)
  - [5. Jupyter Notebook Testing](#5-jupyter-notebook-testing)
  - [6. Data Processing](#6-data-processing)
  - [7. Model Training and Experiment Tracking](#7-model-training-and-experiment-tracking)
  - [8. Training Pipeline and Versioning](#8-training-pipeline-and-versioning)
  - [9. User Application Building](#9-user-application-building)
  - [10. CI/CD Deployment](#10-cicd-deployment)
- [Usage](#usage)
- [Contributing](#contributing)

---

## Overview

This project implements a production-ready machine learning pipeline for predicting hotel reservation cancellations. The system leverages Google Cloud Platform for data storage, MLflow for experiment tracking, Flask for the web interface, and Jenkins with Google Cloud Run for automated deployment.

The project demonstrates modern MLOps practices including:
- Cloud-based data management
- Automated data ingestion
- Handling imbalanced datasets
- Experiment tracking and model versioning
- Containerized deployment
- CI/CD automation

---

## Features

- ☁️ **Cloud Storage**: Dataset managed in Google Cloud Platform buckets
- 🔄 **Automated Data Ingestion**: Seamless data retrieval from GCP
- ⚖️ **Imbalanced Data Handling**: Uses `imbalanced-learn` for robust training
- 📊 **Experiment Tracking**: MLflow integration for model versioning and metrics
- 🌐 **Web Application**: Flask-based user interface for predictions
- 🚀 **CI/CD Pipeline**: Automated deployment using Jenkins and Google Cloud Run
- 🐳 **Containerization**: Docker-based deployment for consistency
- 📈 **Model Selection**: XGBoost and LightGBM implementations
- 🔍 **Statistical Analysis**: Multicollinearity detection with statsmodels

---

## Tech Stack

| Category | Technologies |
|----------|-------------|
| **Cloud Platform** | Google Cloud Platform (GCP), GCP Buckets, Google Cloud Run, Google Container Registry (GCR) |
| **ML Libraries** | XGBoost, LightGBM, imbalanced-learn, statsmodels |
| **Experiment Tracking** | MLflow |
| **Web Framework** | Flask |
| **CI/CD** | Jenkins, Docker |
| **Version Control** | GitHub |
| **Development** | Python 3.x, Jupyter Notebooks, VS Code |
| **CLI Tools** | Google Cloud CLI |

---

## Prerequisites

Before starting, ensure you have:

- Python 3.x installed
- Google Cloud Platform account
- Docker installed and running
- Git installed
- VS Code (recommended for development)
- GitHub account

---

## Project Setup

### 1. Initial Setup

**All commands should be run in VS Code terminal.**

Clone the repository:
```bash
git clone <repository-url>
cd hotel-reservation-project
```
---

### 2. Database Setup with GCP Buckets

#### Step 2.1: Create GCP Account and Bucket

1. Create an account on [Google Cloud Platform](https://cloud.google.com/)
2. Navigate to **Buckets** → **Create**
3. Name your bucket
4. **Remove the checkmark** from:
   - `Enforce public access prevention on this bucket`
5. Click **Create**

#### Step 2.2: Upload Dataset

1. Upload your CSV dataset file to the bucket
2. **Rename the dataset** to: `Hotel_Rservations.csv`

---

### 3. Project Installation

Install the project in editable mode:

bash
pip install -e .

This command installs all dependencies defined in `setup.py`.

---

### 4. Data Ingestion with GCP

#### Step 4.1: Install Google Cloud CLI

Install the Google Cloud CLI and verify installation:

bash
gcloud --version

#### Step 4.2: Create Service Account

1. Go to your GCP account
2. Navigate to: **Navigation Menu** → **IAM & Admin** → **Service Accounts**
3. Click **Create Service Account**
4. In the role selection, add:
   - `Storage Admin`
   - `Storage Object Viewer` (click **Add Another Role**)
5. Click **Continue**

#### Step 4.3: Grant Bucket Access

1. Go to **Buckets**
2. Click the **⋮** (three dots) menu of your bucket
3. Select **Edit Access**
4. Click **Add Principal**
5. Select your Service Account principal
6. Assign the same roles:
   - `Storage Admin`
   - `Storage Object Viewer`
7. Click **Save**

#### Step 4.4: Generate Service Account Key

1. Go to **IAM & Admin** → **Service Accounts**
2. Click the **⋮** menu of your Service Account
3. Select **Manage Keys**
4. Click **Add KEY** → **Create new key**
5. Select **JSON** format
6. Download the JSON key file

#### Step 4.5: Set Environment Variable

Set the path to your service account key:

bash
set GOOGLE_APPLICATION_CREDENTIALS=<path-to-service-account-key.json>

**Example:**
bash
set GOOGLE_APPLICATION_CREDENTIALS=C:\Users\YourName\Downloads\service-account-key.json

#### Step 4.6: Configure Bucket Name

Open `config.yaml` and set your bucket name:

yaml
bucket_name: your-bucket-name

---

### 5. Jupyter Notebook Testing

Install the Jupyter extension in VS Code for notebook-based experimentation.

#### Install Required Packages

**For multicollinearity checking:**
bash
pip install statsmodels

**For handling imbalanced learning:**
bash
pip install imbalanced-learn

**For model selection:**
bash
pip install xgboost lightgbm

---

### 6. Data Processing

Install imbalanced-learn for data preprocessing:

bash
pip install imbalanced-learn

This library provides tools for handling imbalanced datasets using techniques like SMOTE, undersampling, and oversampling.

---

### 7. Model Training and Experiment Tracking

#### Using MLflow

To track experiments and compare models, run the MLflow UI:

bash
mlflow ui

Then open your browser and navigate to the link provided (typically `http://localhost:5000`).

MLflow will track:
- Model parameters
- Metrics (accuracy, precision, recall, F1-score, etc.)
- Artifacts (model files, plots, etc.)
- Experiment runs

---

### 8. Training Pipeline and Versioning

#### Create GitHub Repository

1. Create a new repository on [GitHub](https://github.com/)
2. Initialize your local repository:

bash
git init
git add .
git commit -m "Initial commit"
git branch -M main
git remote add origin <your-repo-url>
git push -u origin main

This enables data and code versioning throughout the project lifecycle.

---

### 9. User Application Building

The user-facing application is built using **Flask** and **ChatGPT** for enhanced user interaction.

#### Run the Application

bash
python application.py

The Flask app will start, and you can access it at `http://localhost:5000` (or the configured port).

---

### 10. CI/CD Deployment

This section covers the complete CI/CD pipeline using Jenkins and Google Cloud Run.

---

#### 10.1. Setup Jenkins Container

##### Step 10.1.1: Build Jenkins Docker Image

Navigate to the Jenkins directory:

bash
cd custom_jenkins/

Login to Docker:

bash
docker login

Build the Jenkins Docker image:

bash
docker build -t jenkins-dind .

Verify the image:

bash
docker images

##### Step 10.1.2: Run Jenkins Container

Run the Jenkins container with Docker-in-Docker support:

bash
docker run -d --name jenkins-dind ^
--privileged ^
-p 8080:8080 -p 50000:50000 ^
-v //var/run/docker.sock:/var/run/docker.sock ^
-v jenkins_home:/var/jenkins_home ^
jenkins-dind

Check if the container is running:

bash
docker ps

##### Step 10.1.3: Initial Jenkins Setup

Get the initial admin password:

bash
docker logs jenkins-dind

Copy the password and navigate to `http://localhost:8080/` in your browser.

1. Paste the password
2. **Install suggested plugins**
3. **Create first admin user**
4. **Do not change Jenkins URL**
5. Click **Start using Jenkins**

##### Step 10.1.4: Install Dependencies in Jenkins Container

Execute commands inside the Jenkins container:

bash
docker exec -u root -it jenkins-dind bash

Inside the container, run:

bash
apt update -y
apt install -y python3
python3 --version
ln -s /usr/bin/python3 /usr/bin/python
python --version
apt install -y python3-pip
apt install -y python3-venv
exit

##### Step 10.1.5: Restart Jenkins Container

bash
docker restart jenkins-dind

---

#### 10.2. GitHub Integration

##### Step 10.2.1: Create GitHub Personal Access Token

1. Go to **GitHub** → **Settings** → **Developer settings**
2. Select **Personal access tokens** → **Tokens (classic)**
3. Click **Generate new token (classic)**
4. **Note**: `jenkins-github-token`
5. **Permissions**: Select:
   - `repo`
   - `admin:repo_hook`
6. Click **Generate token**
7. **Copy the personal access token**

##### Step 10.2.2: Add GitHub Credentials in Jenkins

1. In Jenkins Dashboard, go to **Manage Jenkins** → **Credentials**
2. Click **Global** → **Add Credentials**
3. Fill in:
   - **Username**: Your GitHub account name
   - **Password**: Paste the access token
   - **ID**: `github-token`
   - **Description**: `github-token`
4. Click **Create**

##### Step 10.2.3: Create Jenkins Pipeline

1. In Jenkins, click **New Item**
2. Enter item name
3. Select **Pipeline**
4. In the **Pipeline** section:
   - **Definition**: `Pipeline script from SCM`
   - **SCM**: `Git`
   - **Repository URL**: Your GitHub repository URL
   - **Credentials**: Select `github-token`
   - **Branch**: `main`
5. Click **Apply** → **Save**

##### Step 10.2.4: Generate Pipeline Script

1. In Jenkins, go to **Pipeline Syntax**
2. **Sample Step**: `checkout`
3. Set repository URL
4. Select credentials
5. Set branch to `main`
6. Click **Generate Pipeline Script**
7. **Copy the generated script**

##### Step 10.2.5: Add Script to Jenkinsfile

Paste the pipeline script into your `Jenkinsfile` in the script section.

##### Step 10.2.6: Push Code and Build

Push your code to GitHub:

bash
git add .
git commit -m "Add Jenkinsfile"
git push origin main

In Jenkins:
1. Click on your pipeline name
2. Click **Build Now**

---

#### 10.3. Dockerization of Project

Ensure your project includes a `Dockerfile` for containerization.

Push the project to GitHub:

bash
git add .
git commit -m "Add Dockerfile"
git push origin main

---

#### 10.4. Create a Virtual Environment in Jenkins

Push your project to GitHub:

bash
git add .
git commit -m "Update project"
git push origin main

In Jenkins:
1. Click on your pipeline name
2. Click **Build Now**

---

#### 10.5. Build Docker Image and Push to GCR

##### Step 10.5.1: Install Google Cloud CLI in Jenkins Container

Navigate to the Jenkins directory:

bash
cd custom_jenkins/

Execute commands inside the Jenkins container:

bash
docker exec -u root -it jenkins-dind bash

Inside the container, run:

bash
apt-get update
apt-get install -y curl apt-transport-https ca-certificates gnupg
curl https://packages.cloud.google.com/apt/doc/apt-key.gpg | apt-key add -
echo "deb https://packages.cloud.google.com/apt cloud-sdk main" | tee -a /etc/apt/sources.list.d/google-cloud-sdk.list
apt-get update && apt-get install -y google-cloud-sdk
gcloud --version

##### Step 10.5.2: Grant Docker Permissions to Jenkins User

Still inside the container:

bash
groupadd docker
usermod -aG docker jenkins
usermod -aG root jenkins
exit

##### Step 10.5.3: Restart Jenkins Container

bash
docker restart jenkins-dind

##### Step 10.5.4: Add GCP Service Key to Jenkins

1. In Jenkins Dashboard, go to **Manage Jenkins** → **Credentials**
2. Click **Stores scoped to Jenkins (global)** → **Add Credentials**
3. Fill in:
   - **Kind**: `Secret file`
   - **File**: Upload your service account JSON key file
   - **ID**: `gcp-key`
   - **Description**: `gcp-key`
4. Click **Create**

##### Step 10.5.5: Enable Required GCP APIs

1. In GCP, go to **APIs & Services** → **Library**
2. Search and enable:
   - **Google Container Registry**
   - **Artifact Registry API**
   - **Cloud Resource Manager API**

##### Step 10.5.6: Grant Owner Role to Service Account

1. In GCP, go to **IAM & Admin**
2. Find your service account
3. Click **Edit**
4. **Add role**: `Owner`
5. Click **Save**

##### Step 10.5.7: Set GCP Project ID in Jenkinsfile

1. In GCP, click on your project name at the top
2. **Copy the Project ID**
3. Open your `Jenkinsfile`
4. Set the `GCP_PROJECT` variable:

groovy
environment {
GCP_PROJECT = 'your-project-id'
}

##### Step 10.5.8: Push and Build

Push your project to GitHub:

bash
git add .
git commit -m "Add GCP configuration"
git push origin main

In Jenkins:
1. Click on your pipeline name
2. Click **Build Now**

##### Step 10.5.9: Verify Image in GCR

1. In GCP, search for **GCR** (Container Registry)
2. Open **Container Registry**
3. Navigate to **Images** → **gcr.io**
4. You should see your Docker image listed

---

#### 10.6. Deploy to Google Cloud Run

##### Step 10.6.1: Push and Build

Push your project to GitHub:

bash
git add .
git commit -m "Deploy to Cloud Run"
git push origin main

In Jenkins:
1. Click on your pipeline name
2. Click **Build Now**

##### Step 10.6.2: Access Deployed Application

1. In GCP, search for **Cloud Run**
2. Open your deployed service
3. Click on the **URL** to access your live application

---

## Usage

### Training Models

1. Ensure data is ingested from GCP
2. Run training scripts or notebooks
3. Track experiments with MLflow:

bash
mlflow ui

4. Access MLflow at `http://localhost:5000`

### Running the Web Application

Start the Flask application:

bash
python application.py

Access the application at `http://localhost:5000` (or configured port).

### Deploying Updates

1. Make changes to your code
2. Commit and push to GitHub:

bash
git add .
git commit -m "Your commit message"
git push origin main

3. Jenkins will automatically:
   - Pull the latest code
   - Build a Docker image
   - Push to Google Container Registry
   - Deploy to Google Cloud Run

---

## Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/YourFeature`)
3. Commit your changes (`git commit -m 'Add YourFeature'`)
4. Push to the branch (`git push origin feature/YourFeature`)
5. Open a Pull Request

---


Here is the complete continuation of the README from where it left off:

---

## License

This project is licensed under the **MIT License**.

MIT License

Copyright (c) 2026 Hotel Reservation Project

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.

---

## Environment Variables

| Variable | Description | Example |
|----------|-------------|---------|
| `GOOGLE_APPLICATION_CREDENTIALS` | Path to GCP service account JSON key | `C:\Users\Name\key.json` |
| `GCP_PROJECT` | Your GCP project ID (set in `Jenkinsfile`) | `my-gcp-project-123` |

---

## Troubleshooting

### Common Issues

**`gcloud` command not found**
- Ensure Google Cloud CLI is installed and added to your system PATH
- Restart VS Code terminal after installation

**GCP authentication error**
- Verify `GOOGLE_APPLICATION_CREDENTIALS` points to the correct JSON key file
- Ensure the service account has `Storage Admin` and `Storage Object Viewer` roles

**Jenkins container not starting**
- Run `docker ps -a` to check the container status
- Run `docker logs jenkins-dind` to inspect error messages

**MLflow UI not opening**
- Ensure you are in the project root directory before running `mlflow ui`
- Check that port `5000` is not already in use

**Docker image push to GCR fails**
- Verify that `Google Container Registry`, `Artifact Registry API`, and `Cloud Resource Manager API` are enabled
- Ensure the service account has the `Owner` role in GCP IAM

**Flask app not accessible**
- Confirm `python application.py` ran without errors
- Check that the correct port is open and not blocked by firewall

---

## Acknowledgments

- [Google Cloud Platform](https://cloud.google.com/) for cloud infrastructure and container registry
- [MLflow](https://mlflow.org/) for experiment tracking and model management
- [XGBoost](https://xgboost.readthedocs.io/) and [LightGBM](https://lightgbm.readthedocs.io/) for gradient boosting implementations
- [imbalanced-learn](https://imbalanced-learn.org/) for handling class imbalance
- [statsmodels](https://www.statsmodels.org/) for statistical analysis and multicollinearity checks
- [Flask](https://flask.palletsprojects.com/) for the lightweight web framework
- [Jenkins](https://www.jenkins.io/) for CI/CD automation
- [Docker](https://www.docker.com/) for containerization

---

> **Note:** This project was developed and tested with all commands executed in the **VS Code integrated terminal**. It is recommended to use VS Code for the best development experience.

---