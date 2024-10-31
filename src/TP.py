#!/usr/bin/env python
# coding: utf-8

# ##  TP But : Prédire le prix de vente d'une maison 

# #### Données dans Kaggle  : https://www.kaggle.com/c/house-prices-advanced-regression-techniques

# In[105]:


# importation des bibliothèques

import pandas as pd
import numpy as np
import seaborn as sns
from math import sqrt
from pylab import rcParams
import os
import matplotlib.pyplot as plt
import sklearn.linear_model
from scipy import stats
from scipy.stats import skew,norm
from sklearn.linear_model import LinearRegression
from sklearn import metrics
from sklearn.pipeline import make_pipeline 
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Lasso
from sklearn.preprocessing import RobustScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.base import BaseEstimator, TransformerMixin, RegressorMixin, clone
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import RidgeCV
from sklearn.linear_model import LassoCV
from sklearn.ensemble import RandomForestRegressor


# ## 1. Chargement des données

# In[106]:


# load dataset 
train_data_path = os.path.join('data', 'train.csv')
df_train = pd.read_csv(train_data_path, sep = ',')  


test_data_path = os.path.join('data', 'test.csv')
df_test = pd.read_csv(test_data_path, sep = ',') 


# In[107]:


# check shape
print(df_train.shape)
print(df_test.shape)


# -L'ensemble de données sur le logement est disponible sur Kaggle sous « House Prices - Advanced Regression Techniques
#  ». Le fichier « train.csv » contient les données d'entraînement et « test.csv » contient les données de test. Les données d'entraînement contiennent 1460 lignes qui correspondent aux données de 1460 maisons 81 colonnes qui correspondent aux caractéristiques de ces maisons. De même, les données de test contiennent des données 1459 maisons et de leur 80 caractéristiques des maisons.

# In[108]:


# les 10 premières lignes de données d'entraînement 
df_train.head(10)


# In[109]:


# les 10 premières lignes de données de test 
df_test.head(10)


# In[110]:


# les colonnes d'entraînement 
df_train.columns


# In[111]:


df_train.info()


# In[112]:


# les colonnes de test 
df_test.columns


# In[113]:


df_test.info()


# #### Caractéristique 'SalePrice' à prédire

# In[114]:


df_train['SalePrice'].describe()


# - Le prix de vente moyen d'une maison est de 180 921
# - Le prix de vente maximum d'une maison est de 755 000 et le minimum de 34 900

# In[115]:


#correlation matrix
numeric_df = df_train.select_dtypes(include=['number'])
corr_mat = numeric_df.corr()
f, ax = plt.subplots(figsize=(12, 9))

sns.heatmap(corr_mat, vmax=.8,square=True)

plt.suptitle("Corrélatation HeatMap")
plt.xlabel("Caractéristiques")
plt.ylabel("Caractéristiques")


# In[116]:


print("Valeurs de corrélation")
numeric_df = df_train.select_dtypes(include=['number'])
corr = numeric_df.corr().drop('SalePrice')
corr.sort_values(["SalePrice"], ascending = False, inplace = True)
print(corr.SalePrice)


# In[117]:


import warnings
warnings.filterwarnings("ignore", "use_inf_as_na")

rcParams['figure.figsize'] = 5,5
cols = ['SalePrice', 'OverallQual', 'GrLivArea', 'GarageCars','GarageArea', 'TotalBsmtSF','1stFlrSF','FullBath','YearBuilt']
sns_plot = sns.pairplot(df_train[cols])

plt.suptitle('Diagrammes de dispersion entre les 9 caractéristiques les plus corrélées', y=1.04, size=25)
plt.tight_layout()
plt.show()


# ## 2.Traitement des données

# In[118]:


#on supprimer ID pas nécessaire pour l'entrainement du modèle 
train_ID = df_train['Id']
test_ID = df_test['Id']
display(test_ID)


df_train.drop(['Id'], axis=1, inplace=True)
df_test.drop(['Id'], axis=1, inplace=True)

df_train.shape, df_test.shape



# #### Vérification des valeurs aberrantes

# In[119]:


sns.set_style('whitegrid')
edgecolor = 'black'

fig = plt.figure(figsize=(12,12))

#fonction permettant de tracer un nuage de points entre une fonctionnalité et le prix de vente
def scatter_plot(a):
    fig, ax = plt.subplots()
    ax.scatter(x = df_train[a], y = df_train['SalePrice'], edgecolor=edgecolor)
    plt.ylabel('SalePrice', fontsize=12)
    plt.xlabel(a, fontsize=12)
    plt.suptitle("Scatter Plot de "+ a + " et SalePrice")
    plt.show()

scatter_plot('GrLivArea')


# * On peut observer qu'il existe de grandes valeurs aberrantes qui peuvent avoir un impact négatif important sur la prévision du prix de vente.
# * Les valeurs aberrantes doivent donc être supprimées

# In[120]:


#Suppresionn des valeurs aberrantes
df_train =  df_train.drop( df_train[( df_train['GrLivArea'] > 4000) & ( df_train['SalePrice']<300000)].index)

scatter_plot('GrLivArea')


# In[121]:


scatter_plot('TotalBsmtSF')


# * Il n'y a pas de valeurs aberrantes trop importantes, nous n'avons pas besoin de supprimer de points

# In[122]:


scatter_plot('EnclosedPorch')


# * Il y a quelques valeurs aberrantes qui devraient être supprimées afin qu'elles n'affectent pas trop nos prévisions

# In[123]:


#Suppresionn des valeurs aberrantes
df_train =  df_train.drop( df_train[( df_train['EnclosedPorch']>400)].index)

#Suppresionn des valeurs aberrantes
df_train =  df_train.drop( df_train[( df_train['SalePrice']>700000)].index)

scatter_plot('EnclosedPorch')


# ### Exploration des relations pour les caractéristiques catégorielles

# In[124]:


# tracer un diagramme en boîte pour une caractéristique catégorielle : OverallQual

fig = plt.figure(figsize=(7,7))
data = pd.concat([df_train['SalePrice'], df_train['OverallQual']], axis=1)
sns.boxplot(x = df_train['OverallQual'], y="SalePrice", data = data)


# In[125]:


# tracer un diagramme en boîte pour une caractéristique catégorielle : YearBuilt
fig = plt.figure(figsize=(18,8))

data = pd.concat([df_train['SalePrice'], df_train['YearBuilt']], axis=1)
sns.boxplot(x= df_train['YearBuilt'], y="SalePrice", data=data)
plt.xticks(rotation=90,fontsize= 9)


# ### Asymétrie et aplatissement

# In[126]:


sns.histplot(df_train['SalePrice'])
plt.suptitle( "Prix de vente")

print("Skewness: %f" % df_train['SalePrice'].skew())
print("Kurtosis: %f" % df_train['SalePrice'].kurt())


# In[127]:


df_train['SalePrice'].describe()


# In[128]:


df_train['SalePrice']


# In[129]:


df_train.shape


# #### Gestion des données manquantes

# In[130]:


#fonction permettant de voir les données manquantes dans un dataframe
def missing_data(df,n):    
    total = df.isnull().sum().sort_values(ascending=False)          
    percentage = (df.isnull().sum() / df.isnull().count()).sort_values(ascending=False)*100 
    No_unique_val = df.nunique()
    missing_data = pd.concat([total, percentage, No_unique_val], axis=1, 
                             keys=['Nombre total de valeurs manquantes', '% valeurs manquantes','Nombre de valeurs uniques'], sort = False)
    
    print(missing_data.head(n))

   
missing_data(df_train,20)


# In[131]:


df_train['PoolQC'].unique()


# * PoolQC, Alley n'ont que 2 valeurs uniques
# * PoolQC a 99,7 % de données manquantes, ce qui signifie que la plupart des valeurs sont NA : Pas de piscine, c'est-à-dire que la plupart des maisons n'ont pas de piscine
# * PoolQC, Alley, MiscFeature sera supprimé en raison du grand nombre de valeurs manquantes

# In[132]:


#données test
missing_data(df_test,34)


# In[133]:


df_test['Utilities'].unique()


# * PoolQC, Alley, MiscFeature seront supprimés en raison d'un grand nombre de valeurs manquantes
# * Utilities n'a qu'une seule valeur unique
# * Utilities sera également supprimé

# In[134]:


# calculer le nombre total de valeurs nulles dans les données d'entraînement
null_train = df_train.isnull().sum().sum()
print(null_train)

# calculer le nombre total de valeurs nulles dans les données de test
null_test = df_test.isnull().sum().sum()
print(null_test)


# In[135]:


# save the 'SalePrice'column as train_label
train_label = df_train['SalePrice'].reset_index(drop=True)

# # drop 'SalePrice' column from df_train 
#df_train = df_train.drop(['SalePrice'], axis=1)
# # now df_train contains all training features


# In[136]:


# les colonnes d'entraînement 
df_train.columns


# In[137]:


all_data = pd.concat((df_train.loc[:, 'MSSubClass': 'SaleCondition'],
                     df_test.loc[:,'MSSubClass':'SaleCondition']))
print("taille des données est : {} ".format(all_data.shape))
all_data_na = (all_data.isnull().sum()/ len(all_data)) * 100
all_data_na = all_data_na.drop(all_data_na[all_data_na == 0].index).sort_values(ascending = False)
# [:30]
missing_data =pd.DataFrame({'Ratio données manquantes':all_data_na})
missing_data.head(20)


# ### saisie des valeurs manquantes

# ###### D'après la description des fonctionnalités fournies, une fonctionnalité qui a NA signifie qu'elle est absente

# In[138]:


for col in ('PoolQC','MiscFeature','GarageType','Alley','Fence','FireplaceQu','GarageFinish',
           'GarageQual','GarageCond','MasVnrType','MSSubClass'):
    all_data[col] = all_data[col].fillna('None')


# In[139]:


#Remplacement de la valeur manquante par 0 (puisque pas de garage = pas de voiture dans ce garage)
for col in ('GarageYrBlt','GarageArea', 'GarageCars'):
    all_data[col] = all_data[col].fillna(0)

#les valeurs manquantes sont probablement nulles pour aucun sous-sol
for col in ('BsmtFinSF1','BsmtFinSF2', 'BsmtUnfSF','TotalBsmtSF','BsmtFullBath',
            'BsmtHalfBath'):
    all_data[col] = all_data[col].fillna(0)


all_data["MasVnrArea"] = all_data["MasVnrArea"].fillna(0)

#pour la caractéristique liée au sous-sol de catégorie inférieure NaN signifie qu'il n'y a pas de sous-sol
for col in ('BsmtQual', 'BsmtCond','BsmtExposure','BsmtFinType1','BsmtFinType2'):
    all_data[col] = all_data[col].fillna('None')
    
#regrouper par quartier et remplir la valeur manquante avec la façade médiane du lot de tout le quartier
all_data["LotFrontage"] = all_data.groupby("Neighborhood")["LotFrontage"].transform(
lambda x: x.fillna(x.median()))


# ### Définition des valeurs du mode pour les entrées manquantes

# In[140]:


#Classification msZoning : « RL » est commun
all_data ['MSZoning'] = all_data['MSZoning'].fillna(all_data['MSZoning'].mode()[0])

#functional: NA est typique
all_data["Functional"] = all_data["Functional"].fillna('Typ')

#Electrical
all_data['Electrical'] = all_data['Electrical'].fillna(all_data['Electrical'].mode()[0])

#KitchenQual
all_data['KitchenQual'] =all_data['KitchenQual'].fillna(all_data['KitchenQual'].mode()[0])

#Extrerior1st et Exterior2nd
all_data ['Exterior1st']= all_data['Exterior1st'].fillna(all_data['Exterior1st'].mode()[0])
all_data['Exterior2nd']= all_data['Exterior2nd'].fillna(all_data['Exterior2nd'].mode()[0])

#sale type
all_data['SaleType'] = all_data['SaleType'].fillna(all_data['SaleType'].mode()[0])


# In[141]:


#suppression de la même valeur « AllPub » pour tous les enregistrements sauf 2NA et 1 « NoSeWa »
all_data = all_data.drop(['Utilities'], axis=1)


# In[142]:


#Transformation des caractéristiques numériques requises en caractéristiques catégorielles
all_data['MSSubClass']= all_data['MSSubClass'].apply(str)
all_data['OverallCond'] =all_data['OverallCond'].astype(str)
all_data['YrSold'] = all_data['YrSold'].astype(str)
all_data['MoSold'] = all_data['MoSold'].astype(str)


# In[143]:


#Label Encodage de certaines variables catégorielles

from sklearn.preprocessing import LabelEncoder
cols = ('FireplaceQu', 'BsmtQual', 'BsmtCond', 'GarageQual', 'GarageCond',
'ExterQual', 'ExterCond','HeatingQC', 'PoolQC', 'KitchenQual', 'BsmtFinType1',
'BsmtFinType2', 'Functional', 'Fence', 'BsmtExposure', 'GarageFinish', 'LandSlope',
'LotShape', 'PavedDrive', 'Street', 'Alley', 'CentralAir', 'MSSubClass', 'OverallCond',
'YrSold', 'MoSold')
#appliquer LabelEncoder aux fonctions catégorielles
for c in cols :
    lbl = LabelEncoder()
    lbl.fit(list(all_data[c].values))
    all_data[c] = lbl.transform(list(all_data[c].values))

print('Forme du all_data : {}'.format(all_data.shape))


# In[144]:


#ajouter la surface totale comme TotalSf = sous-sol + premier étage + deuxième étage
all_data['TotalSF'] = all_data['TotalBsmtSF'] + all_data['1stFlrSF'] + all_data['2ndFlrSF']


# In[145]:


#Sauvegarder des caractéristiques numériques (skewed_features)
numeric_features = all_data.dtypes[all_data.dtypes != "object"].index

skewed_features = all_data[numeric_features].apply(lambda x : skew (x.dropna())).sort_values(ascending=False)
#compute skewness
print ("\skew dans les caractéristiques numériques : \n")
skewness = pd.DataFrame({'Skew' :skewed_features})   
skewness.head(7)     


# ### obtenir des valeurs dummies pour les données catégorielles 
# 

# In[146]:


df_train.fillna(0, inplace=True)
df_train = pd.get_dummies(df_train)
df_test = pd.get_dummies(df_test)
ntrain = df_train.shape[0]
ntest = df_test.shape[0]
y_train= df_train.SalePrice.values
train = pd.DataFrame(all_data[:ntrain])
test = pd.DataFrame(all_data[ntrain:])


# In[147]:


train_set, valid_set = train_test_split(df_train,train_size= 0.7, shuffle=False)

X_train = train_set.drop(["SalePrice"], axis=1)  
y_train = train_set["SalePrice"].copy()           

X_valid = valid_set.drop(["SalePrice"], axis=1) 
y_valid = valid_set["SalePrice"].copy()

print("X_train : {}".format(X_train.shape))
print("y_train : {}".format(y_train.shape))
print()
print("X_valid : {}".format(X_valid.shape))
print("y_valid : {}".format(y_valid.shape))
print()
print("X_test : {}".format(df_test.shape))




# #### Linear regression Modeling
# Nous allons implémenter : 
# 1. Lasso Regression
# 2. Gradient Boosting Regression 

# In[148]:


#validation function
n_folds = 5

def RMSLE_cv(model):
    kf = KFold(n_folds, shuffle=True, random_state=42).get_n_splits(df_train.values)
    rmse= np.sqrt(-cross_val_score(model, df_train.values, y_train, scoring="neg_mean_squared_error",cv = kf))
    return(rmse)

# calculating cross validation score with scoring set to negative mean absolute error
def cross_validation(model):
    
    scores = np.sqrt(-cross_val_score(model, X_train, y_train, cv = 12, scoring = "neg_mean_squared_error"))
    mean = np.mean(scores)
    print("Mean Squared error score: ",mean)

# function to calculate Root mean square error (RMSE)
def rmse(y_pred, y_train): 
    
    rmse_ = np.sqrt(metrics.mean_squared_error(y_pred,y_train))
    print("RMSE: ", rmse_)

# function to plot actual vs predicited label
def actual_vs_pred_plot(y_train,y_pred):
    
    fig = plt.figure(figsize=(12,12))
    fig, ax = plt.subplots()
    
    ax.scatter(y_train, y_pred,color = "teal",edgecolor = 'lightblue')
    ax.plot([y_train.min(),y_train.max()], [y_train.min(), y_train.max()], 'k--',lw=0.2)
    ax.set_xlabel('Actuel')
    ax.set_ylabel('Prédit')
    plt.suptitle("Diagramme de dispersion Actuel vs Prédit",size=14)
    plt.show()


# ### MODÉLISATION DES DONNÉES

# #### Modèle Regression linéaire

# In[149]:


reg = LinearRegression()
model_reg = reg.fit(X_train, y_train)

#prédire la valeur du prix de vente sur l'ensemble d'entraînement
y1_pred = reg.predict(X_train)

#calculer rmse
rmse(y1_pred,y_train)

#predict value of sale price on the validation set
y1_pred_v = reg.predict(X_valid)

#caculate root mean square error
rmse(y1_pred_v, y_valid)

#plot
actual_vs_pred_plot(y_valid,y1_pred_v)


# #### Modèle Ridge

# In[150]:


# pour trouver la meilleure valeur des alphas de cette liste on utilise RidgeCV
alphas_ = [ 7e-4, 5e-4, 3e-4, 1e-4, 1e-3, 5e-2, 1e-2, 0.1, 0.3, 1, 3, 5, 10, 15, 18, 20]

ridge = make_pipeline(MinMaxScaler(), RidgeCV(alphas = alphas_, cv = 10))
#fit
model_ridge = ridge.fit(X_train, y_train)

#prédire la valeur du prix de vente sur l'ensemble d'entraînement
y2_pred = ridge.predict(X_train)

#calculer rmse
rmse(y2_pred,y_train)
#predict value of sale price on the valid set
y2_pred_v = ridge.predict(X_valid)

#calculer rmse
rmse(y2_pred_v, y_valid)

#plot
actual_vs_pred_plot(y_train,y2_pred)


# #### Modèle KNN

# In[151]:


from sklearn.neighbors import KNeighborsRegressor

# N = 5 #
neigh = KNeighborsRegressor(n_neighbors = 5,
                            weights = 'uniform',
                            algorithm = 'auto',
                            leaf_size=25)
neigh.fit(X_train,y_train)

#prédire la valeur du prix de vente sur l'ensemble d'entraînement
y4_pred = neigh.predict(X_train)

#calculer rmse
rmse(y4_pred,y_train)


# In[152]:


# N = 7 #
neigh1 = KNeighborsRegressor(n_neighbors = 7,
                             weights = 'uniform',
                             leaf_size=25)
neigh1.fit(X_train,y_train)

#prédire la valeur de la qualité sur l'ensemble d'entraînement
y_pred = neigh1.predict(X_train)

#calculer rmse
rmse(y_pred,y_train)


# In[153]:


# N = 9 #
neigh2 = KNeighborsRegressor(n_neighbors = 9,
                             weights = 'uniform',
                             leaf_size=25)
neigh2.fit(X_train,y_train)

#prédire la valeur de la qualité sur l'ensemble d'entraînement
y_pred = neigh2.predict(X_train)

#calculer rmse
rmse(y_pred,y_train)

#prédire la valeur du prix de vente sur l'ensemble d'entraînement
y4_pred_v = neigh.predict(X_valid)

#calculer rmse
rmse(y4_pred_v, y_valid)


# Remarque : la RMSE augmente lorsque les valeurs de k(nombre deS voisins) augmentent

# In[154]:


actual_vs_pred_plot(y_valid,y4_pred_v)


# #### Modèle  Decision Tree

# In[155]:


from sklearn import tree
# max_depth = 5
tree_regr1 = tree.DecisionTreeRegressor(max_depth = 7, min_samples_leaf=5,random_state=42)

# max_depth = 9
tree_regr2 = tree.DecisionTreeRegressor(max_depth = 9,min_samples_leaf=9,random_state=42)

tree_regr11 = tree_regr1.fit(X_train,y_train)
tree_regr12 = tree_regr2.fit(X_train,y_train)

#prédire la valeur du prix de vente sur l'ensemble d'entraînement
y1 = tree_regr1.predict(X_train)
y2 = tree_regr2.predict(X_train)

#calculer rmse
rmse(y1,y_train)
rmse(y2,y_train)

#prédire la valeur du prix de vente sur l'ensemble de validation
y5_pred_v = tree_regr2.predict(X_valid)

#caculate root mean square error
rmse(y5_pred_v, y_valid)


# In[156]:


#plot
actual_vs_pred_plot(y_valid,y5_pred_v)


# #### Modèle Random Forest

# In[ ]:


# rforest = RandomForestRegressor(n_estimators=200,max_depth=13,random_state=42)
# param_grid  = {'n_estimators': [100,150,200,250,300,350,400],
#                'max_depth': [5,7,9,11,13,15,17], 
#                'min_samples_leaf': [3,5,7,9,11,13,15]}

# from sklearn.model_selection import GridSearchCV
# clf = GridSearchCV(rforest, param_grid, cv = 5, n_jobs = -2)
# clf.fit(X_train,y_train)

# rforest = RandomForestRegressor(n_estimators=5, max_depth=5, min_samples_leaf=3, random_state=42)


# In[ ]:


# #fit
# model_rforest = rforest.fit(X_train, y_train)

# #predict value of sale price on the training set
# y6_pred = rforest.predict(X_train)

# #caculate root mean square error
# rmse(y6_pred,y_train)


# In[159]:


# actual_vs_pred_plot(y_valid, y6_pred)


# ### PRÉDICTION DES DONNÉES DE TEST

# In[160]:


csv_path = "sample_submission.csv"
df_sub = pd.read_csv(csv_path, sep = ',')  
df_sub.shape
df_sub.head()


# In[ ]:


#prédire la valeur du prix de vente sur l'ensemble d'entraînement
y_final_pred = reg.predict(X_valid)
y_final_pred


# In[ ]:


submit = pd.DataFrame()
submit['Id'] = test_ID[:437]  # on va prendre 437 lignes du test_ID qui correspond au nombre lignes dans y_final_pred
submit['SalePrice'] = y_final_pred.round(2)

submit.to_csv('Résultat.csv', index=False, sep=',')

