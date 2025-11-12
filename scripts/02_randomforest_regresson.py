import os
os.getcwd()
os.chdir("D:/regression_project_1")
os.listdir()

import pandas as pd
import numpy as np
import seaborn as sns
from matplotlib import pyplot as plt
import pylab
from scipy.stats.mstats import winsorize
from sklearn.preprocessing import LabelEncoder 
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error, r2_score

data = pd.read_excel(r"D:/regression_project_1/data/housing_V1.xlsx")
pd.set_option("display.max_columns", None)
data.head()

data.info()

data.describe()

data.isnull().sum()


#filling the missing  values----------------------------------------
data['total_bedrooms'].hist()
plt.show()

median_value = data['total_bedrooms'].median()
data['total_bedrooms'].fillna(median_value, inplace = True)
data.isnull().sum()
data['total_bedrooms'].skew()


#handeling the duplicated values-----------------------------------
data.duplicated().sum()


#Handling the outliers---------------------------------------------

#for totl bedrooms

data['total_bedrooms'].hist()
plt.show()

data["total_bedrooms"] = winsorize(data["total_bedrooms"], limits=(0.00, 0.10))

data['total_bedrooms'] = data["total_bedrooms"]

data["total_bedrooms"].skew()

data['total_bedrooms'].hist()
plt.show()


#for "housing_median_age"
sns.boxplot(x=data['housing_median_age'])
plt.show()

data['housing_median_age'].skew() #NO outliers found

#for "total_rooms"

sns.boxplot(x=data['total_rooms'])
plt.show()

data['total_rooms'].skew()

q1 = data["total_rooms"].quantile(0.25)
q3 = data["total_rooms"].quantile(0.75)
IQR = q3-q1

lower_limit = q1-1.5*IQR
upper_limit = q3+1.5*IQR


outliers = data[(data["total_rooms"]< lower_limit) | (data["total_rooms"]> upper_limit)]["total_rooms"]
print(outliers)

data["total_rooms"] = np.where(data["total_rooms"]> upper_limit, upper_limit, data["total_rooms"])

data.head()

data["total_rooms"].skew()

# for popuation

sns.boxplot(x=data['population'])
plt.show()

data['population'].skew()


data["population_data"] = winsorize(data["population"], limits=(0.00, 0.10))

data['population'] = data["population_data"]

data['population'].skew()


# for households

sns.boxplot(x=data['households'])
plt.show()

data['households'].skew()


data["households_data"] = winsorize(data["households"], limits=(0.00, 0.10))

data['households'] = data["households_data"]

data['households'].skew() 


#for median income

sns.boxplot(x=data['median_income'])
plt.show()

data['median_income'].skew()

q1 = data["median_income"].quantile(0.25)
q3 = data["median_income"].quantile(0.75)
IQR = q3-q1

lower_limit = q1-1.5*IQR
upper_limit = q3+1.5*IQR


outliers = data[(data["median_income"]< lower_limit) | (data["median_income"]> upper_limit)]["median_income"]
print(len(outliers))

data["median_income"] = np.where(data["median_income"] < lower_limit, lower_limit, 
                      np.where(data["median_income"]> upper_limit, upper_limit, data["median_income"]))

data['median_income'].skew()


#checking the target variable

data["median_house_value"].hist()

data["median_house_value"].skew() #since the target varaible is having but not having much outlier, protecting those original values by not capping them.


#splitting the data--------------------------------------------------------

x= data.drop(["median_house_value"], axis = 1)
y = data["median_house_value"]

#seperating the train, test from x and y variables

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.2, random_state = 42)



#feature engineering(combining the lattitude, longitude column in the form of location)
cols =["latitude", "longitude"]

scaling = StandardScaler()

x_train_scaled = scaling.fit_transform(x_train[cols])
pca = PCA(n_components = 1)
x_train_pca = pca.fit_transform(x_train[cols])
x_train["location"] = x_train_pca

x_test_scaled = scaling.transform(x_test[cols])
x_test_pca = pca.transform(x_test[cols])
x_test["location"] = x_test_pca

#here encoding the catagorical values of ocean proximity
label_encoder = LabelEncoder()

x_train['ocean_proximity'] = label_encoder.fit_transform(x_train['ocean_proximity'])
x_test['ocean_proximity'] = label_encoder.transform(x_test['ocean_proximity'])


"""since using non-liner/tree-based-model because the relationship between targer variable
and the feature variable is not linear, and also skipping transformations like log-transfromation
and model based transformations which even includes scaling and PCA. The tree based models can 
perform better on raw and also if there is a correlation between the features."""


#selecting the numeric columns

x_train.head()

numeric_columns = ["housing_median_age", "total_rooms", "population", "households",
                   "median_income", "ocean_proximity", "location"]


x_train_final = x_train[numeric_columns]
x_test_final = x_test[numeric_columns]


#selecting the models----------------------------------------------

# Step 1: Define the base model
model = RandomForestRegressor(random_state=42)

# Step 2: Define a small parameter grid
param_grid = {
    'n_estimators': [100, 200, 300],     # number of trees
    'max_depth': [10, 20, None],         # tree depth
    'min_samples_split': [2, 5, 10],     # minimum samples to split a node
    'min_samples_leaf': [1, 2, 4],       # minimum samples in a leaf node
}

# Step 3: Create the GridSearchCV object
grid_search = GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    scoring='r2',        # metric to optimize
    cv=3,                # 3-fold cross-validation
    n_jobs=-1,           # use all CPU cores
    verbose=2            # show progress
)

# Step 4: Fit on training data
grid_search.fit(x_train_final, y_train)

# Step 5: Get the best parameters and best score
print("Best Parameters:", grid_search.best_params_)
print("Best Cross-Validation R²:", grid_search.best_score_)

# Step 6: Use the best model to predict test data
best_model = grid_search.best_estimator_
y_pred = best_model.predict(x_test_final)

model.fit(x_train_final, y_train)

y_prediction = model.predict(x_test_final)


#model evaluation-------------------------------------------------

mse = mean_squared_error(y_test, y_pred)

r2 = r2_score(y_test, y_pred)

rmse = np.sqrt(mse)

print(f"mse: {mse}, \n, r2: {r2}, \n,rmse: {rmse}")





# saving this to a pickle file-------------------------------------

import os
import joblib

# to keep pkl files in artifacts folder
os.makedirs('artifacts', exist_ok=True)

joblib.dump(best_model, 'artifacts/model.pkl')
joblib.dump(label_encoder, 'artifacts/encoder.pkl')
joblib.dump(scaling, 'artifacts/scaler.pkl')
joblib.dump(pca, 'artifacts/pca.pkl')
 
print("✅ All artifacts saved successfully in the 'artifacts/' folder!")



print("\n✅ Files saved successfully in:", os.path.abspath('artifacts'))
print("📂 Contents of artifacts folder:")
print(os.listdir('artifacts'))




import shutil
shutil.make_archive('artifacts', 'zip', 'artifacts')
print("✅ artifacts.zip recreated successfully!")




#