OLIST E-COMMERCE DATA ANALYSIS AND INTERACTIVE DASHBOARD

CS/STAT 3654 - Introduction to Data Analytics & Visualization
Fall 2026

AUTHORS
- Kate Pierce - Front End [FE]
- Martina Garcia - Back End [BE]

PROJECT DESCRIPTION

This project analyzes the Brazilian Olist e-commerce dataset using exploratory data analysis, statistical methods,
classification, regression, dimensionality reduction, clustering, and interactive visualization.

The interactive dashboard contains six tabs: Overview, Explore, Over Time, Tests, Models, and Segments.

DATASET

Brazilian E-Commerce Public Dataset by Olist

Source:
https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce

SOFTWARE REQUIREMENTS

- Python 3.12.4
- PyCharm
- Required Python packages listed in requirements.txt
- Docker for containerization

PROJECT FILES

- app.py - Main interactive dashboard [FE]
- data_loader.py - Loads cleaned datasets and analytical results [FE]
- tabs/ - Dashboard layouts and interactive callbacks [FE]
- assets/ - Dashboard images [FE]
- static_figures.py - Static graphs and summary tables [FE]
- figures/ - Generated static figures, tables, and observations [FE]
- data/final/ - Cleaned datasets and analytical results [BE]
- requirements.txt - Required Python libraries

INSTALLATION

1. Clone or download the GitHub repository.
2. Open the project in PyCharm.
3. Configure a Python 3.12 virtual environment.
4. Open the terminal in the project root directory.
5. Install the required libraries:

   pip install -r requirements.txt

RUNNING THE DASHBOARD LOCALLY

1. Open app.py.
2. Run the file in PyCharm or enter:

   python app.py

3. Open the following address in a web browser:

   http://127.0.0.1:8050/

GENERATING STATIC FIGURES

1. Ensure the figures directory exists.
2. Run static_figures.py in PyCharm or enter:

   python static_figures.py

3. The generated figures, formatted summary tables, and written observations will be saved in the figures directory.

DEPLOYMENT

The dashboard will be containerized using Docker and deployed to Google Cloud Platform.

Public Dashboard URL: To be added after deployment.

GITHUB REPOSITORY

https://github.com/martinagg7/CMDA3654_Olistic

TEAM CONTRIBUTIONS

[FE] Kate Pierce: Static visualizations, dashboard design, interactive plots, Bootstrap components, callbacks,
user controls, and deployment.

[BE] Martina Garcia: Data cleaning, statistical analysis, machine learning models, dimensionality reduction,
clustering, and analytical result tables.