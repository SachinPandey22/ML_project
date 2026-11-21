# Project Proposal Title: Mars Express Thermal Power-Line Current Prediction Using Machine Learning

## Teammates

- **Sachin Pandey (ihn10):** Data preparation, exploration, and baseline model
- **Misan Parajuli (bgg66):** Model improvements, feature selection, and evaluation

## Project Abstract

For this project, we want to use machine learning to predict the electrical current in one of the thermal power lines of the Mars Express spacecraft. We will use data about sunlight, spacecraft operations, and previous current readings. We plan to compare a simple baseline with Linear Regression and Random Forest to see which approach works better.

## Problem Statement

Mars Express has a thermal system that helps keep its equipment at suitable temperatures. The current used by this system changes depending on the spacecraft's conditions. We want to estimate the current in power line **`NPWD2372`** using information recorded at the same hour and the previous hour's current. Since current is a numerical value, this is a **regression problem**.

We will compare our models with two basic predictions: the median current from the training data and the previous hour's current. We will use **MAE** and **RMSE** to measure errors. Our goal is to get lower prediction errors and find out which features are useful. This is an estimate using same-hour data, not a one-hour-ahead forecast.

## Dataset

We will use **ThermalPowerConsumptionMarsExpress60** from [OpenML (#45716)](https://www.openml.org/d/45716). The data originally comes from the European Space Agency's Mars Express mission and was released through [Figshare](https://www.nature.com/articles/s41597-022-01336-z), rather than UCI.

The dataset is a single ARFF file with **65,952 hourly records and 518 numeric columns**. It includes 484 spacecraft context features, one timestamp, and 33 electrical-current measurements.

The main feature groups are solar energy (77 columns), flight activities (23), mission operations (380), orbital events (2), and long-term solar conditions (2). We will predict **`NPWD2372`** (amperes). To start, we will use seven solar-influx measurements, Sun–Mars distance, solar constant, and the previous hour's current. We may add more features later to compare results.


## Methodology

1. **Prepare the data:** Load the ARFF file in Python, check missing values, and keep the records in time order. We will handle missing input values using the training data.
2. **Split the data:** Use the first 60% for training, the next 20% for validation, and the last 20% for testing.
3. **Build baselines:** Compare the training median and previous-hour current with a Linear Regression model.
4. **Improve the model:** Try Random Forest and test whether using more features or selecting fewer useful features improves the results. We may also try PCA if appropriate.
5. **Compare results:** Use MAE, RMSE, and graphs of actual versus predicted current to compare the models.


We plan to use **Python, Pandas, NumPy, scikit-learn, and Matplotlib**.

## Teaming Strategy

We will use GitHub to share code and meet about twice a week to review our progress. We will help each other when needed and work together on the report and presentation.

### Role Assignments and Commitment Matrix

| Team member | Main work | Planned deliverable |
|---|---|---|
| Sachin Pandey | Data cleaning, exploration, and baseline models | Cleaned data workflow, graphs, baseline results |
| Misan Parajuli | Random Forest, feature selection, and evaluation | Improved model and comparison results |
| Both | Review experiments, write report, prepare presentation | Final code, report, and presentation |

## Mitigation Plan

If some features are hard to understand or have too many missing values, we will begin with a smaller set of solar and orbital features. If the models perform poorly, we will check the data and compare results with our basic benchmarks before trying another method. If Random Forest takes too long, we will reduce the number of features or use a simpler model. We can also choose another `NPWD` target if needed. We will keep our work updated on GitHub so either teammate can continue if the other is unavailable.
