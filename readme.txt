OLIST E-COMMERCE DATA ANALYSIS AND INTERACTIVE DASHBOARD

CS/STAT 3654 - Introduction to Data Analytics & Visualization
Fall 2026

AUTHORS
- Kate Pierce - Front End [FE]
- Martina Garcia - Back End [BE]

PROJECT DESCRIPTION

This project analyzes the Brazilian Olist e-commerce dataset to better understand customer behavior, purchasing patterns, and business performance. Our analysis includes exploratory data analysis, hypothesis testing, classification, regression, PCA, clustering, and anomaly detection.

The interactive dashboard has six tabs: Overview, Explore, Over Time, Tests, Models, and Segments.

DATASET

Brazilian E-Commerce Public Dataset by Olist

https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce

SOFTWARE REQUIREMENTS

- Python 3.12.4
- Python libraries listed in requirements.txt
- PyCharm (recommended)
- Docker (for containerization)

PROJECT FILES

- app.py - Main dashboard [FE]
- data_loader.py - Loads cleaned data and backend results [FE]
- tabs/ - Dashboard layouts and callbacks [FE]
- assets/ - Dashboard images [FE]
- static_figures.py - Generates static figures and tables [FE]
- figures/ - Static figures, tables, and observations [FE]
- data/final/ - Cleaned data and analytical results [BE]
- requirements.txt - Required Python libraries
- Dockerfile - Docker container setup [FE]
- .dockerignore - Files excluded from the Docker build [FE]

INSTALLATION

1. Clone or download the GitHub repository.
2. Open the project in PyCharm.
3. Set up a Python 3.12 virtual environment.
4. Open the terminal in the project root directory.
5. Install the required libraries:

   pip install -r requirements.txt

RUNNING THE DASHBOARD

1. Run app.py in PyCharm or enter:

   python app.py

2. Open the following URL in a web browser:

   http://127.0.0.1:8050/

GENERATING STATIC FIGURES

1. Make sure the figures folder exists.
2. Run static_figures.py in PyCharm or enter:

   python static_figures.py

3. The 46 static figures, 11 summary tables, and written observations will be saved in the figures folder.

DEPLOYMENT

The dashboard will be deployed to Google Cloud Platform using Docker.

Public Dashboard URL: https://test-service-331708402518.us-central1.run.app

GITHUB REPOSITORY

https://github.com/martinagg7/CMDA3654_Olistic

TEAM CONTRIBUTIONS

[FE] Kate Pierce: Static figures, dashboard design, interactive graphs, Bootstrap components, callbacks, user controls, and deployment.

[BE] Martina Garcia: Data cleaning, statistical analysis, classification, regression, PCA, clustering, anomaly detection, and analytical result tables.