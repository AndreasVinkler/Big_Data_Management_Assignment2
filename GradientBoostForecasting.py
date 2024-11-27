# You absolutely need these
from influxdb import InfluxDBClient
import mlflow

# You will probably need these
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline

# This are for example purposes. You may discard them if you don't use them.
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.metrics import mean_absolute_error
from mlflow.models import infer_signature
from urllib.parse import urlparse

### TODO -> HERE YOU CAN ADD ANY OTHER LIBRARIES YOU MAY NEED ###
from numpy import sin, cos
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import r2_score
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.compose import make_column_transformer

import sys
import mlflow.tracking
import mlflow.pyfunc
import sklearn.metrics as skm



# Set the needed parameters to connect to the database
### THIS SHOULD NOT BE CHANGED ###
settings = {
    'host': 'influxus.itu.dk',
    'port': 8086,
    'username': 'lsda',
    'password': 'icanonlyread'
    }

# Create an InfluxDB Client instance and select the orkney database
### YOU DON'T NEED TO CHANGE ANYTHING HERE ###
client = InfluxDBClient(host=settings['host'], port=settings['port'], username=settings['username'], password=settings['password'])
client.switch_database('orkney')

## Function to tranform the InfluxDB resulting set into a Dataframe
### YOU DON'T NEED TO CHANGE ANYTHING HERE ###
def set_to_dataframe(resulting_set):
    
    values = resulting_set.raw["series"][0]["values"]
    columns = resulting_set.raw["series"][0]["columns"]
    df = pd.DataFrame(values, columns=columns).set_index("time")
    df.index = pd.to_datetime(df.index) # Convert to datetime-index

    return df


days = 365 # -> You can change this to get any other range of days

### YOU DON'T NEED TO CHANGE ANYTHING HERE ###
power_set = client.query(
    "SELECT * FROM Generation where time > now()-"+str(days)+"d"
    ) # Query written in InfluxQL. We are retrieving all generation data from 365 days back.

# Get the last 90 days of weather forecasts with the shortest lead time
wind_set  = client.query(
    "SELECT * FROM MetForecasts where time > now()-"+str(days)+"d and time <= now() and Lead_hours = '1'"
    ) # Query written in InfluxQL. We are retrieving all weather forecast data from 90 days back and with 1 lead hour.

power_df = set_to_dataframe(power_set)
wind_df = set_to_dataframe(wind_set)

#Drop columns that are not used in the project
power_df = power_df.drop(["ANM", "Non-ANM"], axis=1)
wind_df = wind_df.drop(["Lead_hours", "Source_time"], axis=1)

def windDirectionToDegrees(df):
    df["Direction"] = df["Direction"].apply(lambda x: 0 if x == "N"\
                                                        else 22.5 if x == "NNE"\
                                                        else 45 if x == "NE"\
                                                        else 67.5 if x == "ENE"\
                                                        else 90 if x == "E"\
                                                        else 112.5 if x == "ESE"\
                                                        else 135 if x == "SE"\
                                                        else 157.5 if x == "SSE"\
                                                        else 180 if x == "S"\
                                                        else 202.5 if x == "SSW"\
                                                        else 225 if x == "SW"\
                                                        else 247.5 if x == "WSW"\
                                                        else 270 if x == "W"\
                                                        else 292.5 if x == "WNW"\
                                                        else 315 if x == "NW"\
                                                        else 337.5)
    return df
    
# #Create table with all minute values between start and end of power_df
wind_df = windDirectionToDegrees(wind_df)

#We simply interpolate the wind_df table
# wind_df = wind_df.resample("3h").interpolate()

#Convert speed column into meter per minute instead of meter per second
# wind_df["Speed"] = wind_df["Speed"].apply(lambda x: x*60)

def convert_Wind_df(wind_df):
    wind_df = windDirectionToDegrees(wind_df)
    wind_df = wind_df = wind_df.resample("3h").interpolate()
    return wind_df
    

def mergeToThreeHour(power_df, wind_df):
    power_df = power_df.resample("3h").interpolate()

    joined_dfs = pd.merge(power_df, wind_df, how="outer", left_index=True, right_index=True)

    joined_dfs = joined_dfs.interpolate(method='linear', axis=0, inplace=False, limit=None, limit_direction='forward')

    #Drop first value if needed
    joined_dfs = joined_dfs.dropna()
    return joined_dfs

# #Create table with all minute values between start and end of power_df
wind_df = convert_Wind_df(wind_df)

joined_dfs = mergeToThreeHour(power_df, wind_df)

joined_dfs.info()
        
    #Takes a dataframe and creates the columns day, hour and month
class splitDays(BaseEstimator, TransformerMixin):
    def __init__(self):
        pass
    
    def fit(self, X, y=None):
        return self

    #Only takes df´s with indexes as input
    def transform(self, X, y=None):
        X = X.copy()
        X["Month"] = X.index.month
        X["Day of year"] = X.index.dayofyear
        X["Quarter"] = X.index.quarter
        return X    
        
# Use above method to split time series
splitter = splitDays()
joined_dfs = splitter.transform(joined_dfs)

joined_dfs.info()


class applySinAndCosDirection(BaseEstimator, TransformerMixin):
    
    def __init__(self):
        pass
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X, y=None):
        X = pd.DataFrame(X, columns=self.feature_names_in_) if not isinstance(X, pd.DataFrame) else X.copy()
        X["Direction"] = X["Direction"].apply(lambda x: (x*np.pi)/180)
        X["Direction_sinusColumn"] = X["Direction"].apply(lambda x: sin(x))
        X["Direction_cosineColumn"] = X["Direction"].apply(lambda x: cos(x))
        
        X["Direction_max_sin_value"] = X.groupby("Direction")["Direction_sinusColumn"].transform("max")
        X["Direction_max_cos_value"] = X.groupby("Direction")["Direction_cosineColumn"].transform("max")
        
        return X
    
    def get_feature_names_out(self, input_features=None):
        return [
            "Direction_sinusColumn", "Direction_cosineColumn", 
            "Direction_max_sin_value", "Direction_max_cos_value"
        ]
    
    
#ColumnTransformer for making wind Direction into sin and cos values and creating these columns in a df
transformerTest2SinCos = make_column_transformer(
        (applySinAndCosDirection(),["Direction"]),
        remainder="passthrough"
        )

#The best experiment
experiment2_SinAndCos_GradientBoost = Pipeline(
    [
        ("DirectionSinCos", transformerTest2SinCos),
        ("scaler", StandardScaler(with_mean=False)),
        ("experiment2_SinAndCos_GradientBoost", GradientBoostingRegressor()) 
    ]
)

class PipelineWrapper(mlflow.pyfunc.PythonModel):
    def __init__(self, pipeline: Pipeline):
        self.pipeline = pipeline
    
    def predict(self, context, model_input):
        return self.pipeline.predict(model_input)

X = joined_dfs.drop("Total", axis=1)
y= joined_dfs["Total"]

X.head()

# Start an MLflow run
mlflow.sklearn.autolog() # This is to help us track scikit learn metrics.
mlflow.set_tracking_uri("http://127.0.0.1:5000") # We set the MLFlow UI to display in our local host.


timeSplit = TimeSeriesSplit(n_splits=4, test_size=8*30, gap=8)


# Set the two additional experiments to further the experiments

final_step_name, final_model = experiment2_SinAndCos_GradientBoost.steps[-1]  
experiment_name = f"FinalModel3_{experiment2_SinAndCos_GradientBoost.steps[0][0]}" # I suggest using a different experiment for each model
run_name = f"{final_step_name}" # I suggest using a different run name for each tried parameter

mlflow.set_experiment(experiment_name)

with mlflow.start_run(run_name=run_name) as run:
    counter = 0
    mae = 0
    r2_value = 0
    for train_index, test_index in timeSplit.split(X):
        X_train, X_test = X.iloc[train_index], X.iloc[test_index]
        y_train, y_test = y.iloc[train_index], y.iloc[test_index]
        
    
        # Train our model
        experiment2_SinAndCos_GradientBoost.fit(X_train, y_train)
        
        #Log the transformations made by the pipeline
        X_transformed = experiment2_SinAndCos_GradientBoost[:-1].transform(X)

        preprocessor = experiment2_SinAndCos_GradientBoost.named_steps[experiment2_SinAndCos_GradientBoost.steps[0][0]]

        feature_names = preprocessor.get_feature_names_out()
        feature_names_string = ", ".join(feature_names)
        mlflow.set_tag("Transformations made", feature_names_string)

        # Evaluate the model, using MAE and R^2 as a metric
        predictions = experiment2_SinAndCos_GradientBoost.predict(X_test)
        mae += mean_absolute_error(y_test, predictions)/y_test.mean()*100
        r2_value += r2_score(y_test, predictions)
        counter +=1

    mlflow.log_metric("MAE", (mae/counter))
    mlflow.log_metric("R2_score", r2_value/counter)
    print(f"MAE in percent = {mae/counter}")
    print(f"R^2 = {r2_value/counter}")
    wrapped_model = PipelineWrapper(experiment2_SinAndCos_GradientBoost)
    mlflow.pyfunc.log_model("model", python_model=wrapped_model)