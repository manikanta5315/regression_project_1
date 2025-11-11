import os
os.getcwd()
os.chdir("D:/learning_python")
os.listdir()



import pandas as pd
import numpy as np
import seaborn as sns
from matplotlib import pyplot as plt
import pylab
from scipy.stats.mstats import winsorize
from sklearn.preprocessing import OneHotEncoder 
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
#importing theese model based transformations for getting good relationship between feature and target variables 

from sklearn.preprocessing import PolynomialFeatures, PowerTransformer, QuantileTransformer


data = pd.read_excel(r"housing_V1.xlsx")
pd.set_option("display.max_columns", None)
data.head()

data.info()

data.describe()

data.isnull().sum()

#filling the missing  values

data['total_bedrooms'].hist()
plt.show()

median_value = data['total_bedrooms'].median()
data['total_bedrooms'].fillna(median_value, inplace = True)
data.isnull().sum()
data['total_bedrooms'].skew()

#handling the duplicated values

data.duplicated().sum()


#Handling the outliers-----------------------------------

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

data["total_rooms"] = np.where(data["total_rooms"] < lower_limit, lower_limit, 
                      np.where(data["total_rooms"]> upper_limit, upper_limit, data["total_rooms"]))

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
print(outliers)

data["median_income"] = np.where(data["median_income"] < lower_limit, lower_limit, 
                      np.where(data["median_income"]> upper_limit, upper_limit, data["median_income"]))

data['median_income'].skew()

data.head()
   


#log transformation
"""# Applying log-transfromation on the target varibale because it is slightly right skewed

#here did not applied log transfromation target varaible because it is perfectly symmetrical 
#data["median_house_value"].skew()

# Appling log-transformation on feature variables

#here checked the log for features and they went negetive after Applying because they are moderately skewed after cpping them, if they hightly skewed then log may requires here. 
data['population'] = np.log(data["population"])

data['households'] = np.log(data["households"])

data['median_income'] = np.log(data['median_income'])

data["total_rooms"] = np.log(data['total_rooms'])"""

    # here most of the features did not form a linear relation with the target variable even after apply log, but redused skewness by capping




#feature engineering # Global (dataset-level) operations → done before splitting
#can add new columns or  remove unwanted the columns(nothing done here as for now because not required)



#----Seperating the features x and the Target vaiable y----------
 
x = data.drop("median_house_value", axis = 1)
y = data["median_house_value"]

#cheking the distribution of the target variable
sns.histplot(y,kde= True)
plt.title("distribution of the target variable")
plt.show()
y.skew()


#---splitting the data into x_train, x_test and y_train, y_test
data.info()

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.2, random_state = 42)


#feature engineering(Model-dependent (train-only) operations → done after splitting)

"""#here applying model based transfromation on the features that are still not forming a relation with the target variable

MBT_columns= ["housing_median_age", "total_rooms", "median_income", "households"]

from sklearn.preprocessing import PolynomialFeatures, PowerTransformer, QuantileTransformer

PF = PolynomialFeatures(degree = 2, include_bias= False)
x_train_pf = PF.fit_transform(x_train[MBT_columns])
x_train_pf = pd.DataFrame(x_train_pf, columns = PF.get_feature_names_out(MBT_columns), index = x_train.index)
x_train_pf.skew()

for col in MBT_columns:
    plt.figure(figsize=(12, 5))

    # Plot before transformation
    plt.subplot(1, 2, 1)
    sns.scatterplot(x=x_train[col], y=y_train)
    plt.title(f'{col} — Before Transformation')

    # Plot after PowerTransformer
    plt.subplot(1, 2, 2)
    sns.scatterplot(x=x_train_pf[col], y=y_train)
    plt.title(f'{col} — After Power Transformation')

    plt.tight_layout()
    plt.show()
    
corr_before = x_train[MBT_columns].corrwith(y_train)
corr_after_pf = x_train_pf.corrwith(y_train)

pd.DataFrame({'Before': corr_before, 'After_pf': corr_after_pf})    


    
    



PT = PowerTransformer(method = "yeo-johnson")
x_train_PT = PT.fit_transform(x_train[MBT_columns])
x_train_PT = pd.DataFrame(x_train_PT, columns = PT.get_feature_names_out(MBT_columns), index = x_train.index)
x_train_PT.skew()



for col in MBT_columns:
    plt.figure(figsize=(12, 5))

    # Plot before transformation
    plt.subplot(1, 2, 1)
    sns.scatterplot(x=x_train[col], y=y_train)
    plt.title(f'{col} — Before Transformation')

    # Plot after PowerTransformer
    plt.subplot(1, 2, 2)
    sns.scatterplot(x=x_train_PT[col], y=y_train)
    plt.title(f'{col} — After Power Transformation')

    plt.tight_layout()
    plt.show()

corr_before = x_train[MBT_columns].corrwith(y_train)
corr_after_PT = x_train_PT.corrwith(y_train)

pd.DataFrame({'Before': corr_before, 'After_PT': corr_after_PT})





QT = QuantileTransformer(output_distribution = 'normal', random_state= 42)
x_train_QT = QT.fit_transform(x_train[MBT_columns])
x_train_QT = pd.DataFrame(x_train_QT, columns = QT.get_feature_names_out(MBT_columns), index = x_train.index)
x_train_QT.skew()

for col in MBT_columns:
    plt.figure(figsize=(12, 5))

    # Plot before transformation
    plt.subplot(1, 2, 1)
    sns.scatterplot(x=x_train[col], y=y_train)
    plt.title(f'{col} — Before Transformation')

    # Plot after PowerTransformer
    plt.subplot(1, 2, 2)
    sns.scatterplot(x=x_train_QT[col], y=y_train)
    plt.title(f'{col} — After Power Transformation')

    plt.tight_layout()
    plt.show()

corr_before = x_train[MBT_columns].corrwith(y_train)
corr_after_QT = x_train_QT.corrwith(y_train)

pd.DataFrame({'Before': corr_before, 'After_QT': corr_after_QT})"""







#one hot encoding-------------------------------------------------
x_train["ocean_proximity"].nunique()

encoder = OneHotEncoder(sparse_output=False, drop = 'first')

encoded_train = encoder.fit_transform(x_train[["ocean_proximity"]])
encoded_train_df = pd.DataFrame(encoded_train, columns = encoder.get_feature_names_out(["ocean_proximity"]), index =x_train.index)
x_train = pd.concat([x_train.drop("ocean_proximity", axis=1), encoded_train_df], axis = 1)

encoded_test = encoder.transform(x_test[["ocean_proximity"]])
encoded_test_df = pd.DataFrame(encoded_test, columns = encoder.get_feature_names_out(["ocean_proximity"]), index =x_test.index)
x_test = pd.concat([x_test.drop("ocean_proximity", axis=1), encoded_test_df], axis = 1)

# converting the longitude and lattitude column into the single locatio column will scale first and the do  PCA for that

cols = ["longitude", "latitude"]

scaling = StandardScaler()

scaled_x_train = scaling.fit_transform(x_train[cols])
pca = PCA(n_components = 1)
x_train["location"] =pca.fit_transform(scaled_x_train)
x_train.drop(cols, axis = 1, inplace = True)

scaled_x_test = scaling.transform(x_test[cols])
x_test["location"] = pca.transform(scaled_x_test)
x_test.drop(cols, axis=1, inplace = True)

x_train["location"].skew() 



#--checking the correlation between the feature columns ---

corr_matrix = x_train.corr()

plt.figure(figsize=(10,8))

sns.heatmap(corr_matrix, annot = True, fmt = ".2g")

plt.title("feature to feature correlation map")

plt.show()

x_train.head()

#------scaling which is also a transformation technique but differ from log transformation types
#using the StandardScaler
numeric_columns = ["housing_median_age", "total_rooms", "median_income", "households", "location"]

x_train_numeric = x_train[numeric_columns]

x_test_numeric = x_test[numeric_columns]

scaler = MinMaxScaler()

x_train[numeric_columns] = scaler.fit_transform(x_train[numeric_columns])
x_test[numeric_columns] = scaler.transform(x_test[numeric_columns])

x_train.info()
x_test.info()

#here checking weather the selected columns are forming straight line or not because model needs to predict good.

sns.pairplot(x_train[numeric_columns])
plt.show()



#-----PCA(principle component analysis) used for dimentionality reduction-----

pca_numeric = PCA(n_components = 5)

x_train_pca = pd.DataFrame(pca_numeric.fit_transform(x_train[numeric_columns]), index = x_train.index)
x_test_pca = pd.DataFrame(pca_numeric.transform(x_test[numeric_columns]), index = x_test.index)




#---combining the PCA column and encoded columns------

encoded_cols_train = x_train.filter(like= "ocean_proximity").copy()
x_train_final = pd.concat([x_train_pca, encoded_cols_train], axis = 1)
x_train_final.columns = x_train_final.columns.astype(str)


encoded_cols_test = x_test.filter(like= "ocean_proximity").copy()
x_test_final = pd.concat([x_test_pca, encoded_cols_test], axis=1)
x_test_final.columns = x_test_final.columns.astype(str)
 


#------------completed the data preprocessing----------------------

#------------Data modeling-----------------------------------------

model = LinearRegression()

model.fit(x_train_final, y_train) #fitting on the trained data

y_prediction = model.predict(x_test_final) #predicting on the test data


#model evaluation-----

mse = mean_squared_error(y_test, y_prediction)

r2 = r2_score(y_test, y_prediction)


print(f"mse: {mse}, \n, r2: {r2}")


