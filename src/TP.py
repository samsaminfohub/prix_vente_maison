#!/usr/bin/env python
# coding: utf-8

# ##  TP But : Prédire le prix de vente d'une maison 

# #### Données dans Kaggle  : https://www.kaggle.com/c/house-prices-advanced-regression-techniques

# In[96]:


# importation des bibliothèques

import pandas as pd
import numpy as np
import seaborn as sns
from math import sqrt
from pylab import rcParams
import os
import matplotlib.pyplot as plt


# ## 1. Chargement des données

# In[97]:

train_data_path = os.path.join('data', 'train.csv')
df_train = pd.read_csv(train_data_path, sep = ',')  


test_data_path = os.path.join('data', 'test.csv')
df_test = pd.read_csv(test_data_path, sep = ',')  


#csv_path = "data\\train.csv"

#csv_path = "data\\test.csv"


# In[98]:


print(df_train.shape)
print(df_test.shape)


# -L'ensemble de données sur le logement est disponible sur Kaggle sous « House Prices - Advanced Regression Techniques
#  ». Le fichier « train.csv » contient les données d'entraînement et « test.csv » contient les données de test. Les données d'entraînement contiennent 1460 lignes qui correspondent aux données de 1460 maisons 81 colonnes qui correspondent aux caractéristiques de ces maisons. De même, les données de test contiennent des données 1459 maisons et de leur 80 caractéristiques des maisons.

# In[99]:


# les 10 premières lignes de données d'entraînement 
df_train.head(10)


# In[100]:


# les 10 premières lignes de données de test 
df_test.head(10)


# In[101]:


# les colonnes d'entraînement 
df_train.columns


# In[102]:


df_train.info()


# In[103]:


# les colonnes de test 
df_test.columns


# In[104]:


df_test.info()


# #### Caractéristique 'SalePrice' à prédire

# In[105]:


df_train['SalePrice'].describe()


# - Le prix de vente moyen d'une maison est de 180 921
# - Le prix de vente maximum d'une maison est de 755 000 et le minimum de 34 900

# In[106]:


#correlation matrix
numeric_df = df_train.select_dtypes(include=['number'])
corr_mat = numeric_df.corr()
f, ax = plt.subplots(figsize=(12, 9))

sns.heatmap(corr_mat, vmax=.8,square=True)

plt.suptitle("Corrélatation HeatMap")
plt.xlabel("Caractéristiques")
plt.ylabel("Caractéristiques")


# In[ ]:


print("Valeurs de corrélation")
numeric_df = df_train.select_dtypes(include=['number'])
corr = numeric_df.corr().drop('SalePrice')
corr.sort_values(["SalePrice"], ascending = False, inplace = True)
print(corr.SalePrice)


# In[ ]:


import warnings
warnings.filterwarnings("ignore", "use_inf_as_na")

rcParams['figure.figsize'] = 5,5
cols = ['SalePrice', 'OverallQual', 'GrLivArea', 'GarageCars','GarageArea', 'TotalBsmtSF','1stFlrSF','FullBath','YearBuilt']
sns_plot = sns.pairplot(df_train[cols])

plt.suptitle('Diagrammes de dispersion entre les 9 caractéristiques les plus corrélées', y=1.04, size=25)
plt.tight_layout()
plt.show()


# ## 2.Traitement des données

# In[107]:


#on supprimer ID pas nécessaire pour l'entrainement du modèle 
train_ID = df_train['Id']
test_ID = df_test['Id']

df_train.drop(['Id'], axis=1, inplace=True)
df_test.drop(['Id'], axis=1, inplace=True)

df_train.shape, df_test.shape


# #### Vérification des valeurs aberrantes

# In[108]:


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

# In[109]:


#Suppresionn des valeurs aberrantes
df_train =  df_train.drop( df_train[( df_train['GrLivArea'] > 4000) & ( df_train['SalePrice']<300000)].index)

scatter_plot('GrLivArea')


# In[110]:


scatter_plot('TotalBsmtSF')


# * Il n'y a pas de valeurs aberrantes trop importantes, nous n'avons pas besoin de supprimer de points

# In[111]:


scatter_plot('EnclosedPorch')


# * Il y a quelques valeurs aberrantes qui devraient être supprimées afin qu'elles n'affectent pas trop nos prévisions

# In[112]:


#Suppresionn des valeurs aberrantes
df_train =  df_train.drop( df_train[( df_train['EnclosedPorch']>400)].index)

#Suppresionn des valeurs aberrantes
df_train =  df_train.drop( df_train[( df_train['SalePrice']>700000)].index)

scatter_plot('EnclosedPorch')


# ### Exploration des relations pour les caractéristiques catégorielles

# In[113]:


# tracer un diagramme en boîte pour une caractéristique catégorielle : OverallQual

fig = plt.figure(figsize=(7,7))
data = pd.concat([df_train['SalePrice'], df_train['OverallQual']], axis=1)
sns.boxplot(x = df_train['OverallQual'], y="SalePrice", data = data)


# In[114]:


# tracer un diagramme en boîte pour une caractéristique catégorielle : YearBuilt
fig = plt.figure(figsize=(18,8))

data = pd.concat([df_train['SalePrice'], df_train['YearBuilt']], axis=1)
sns.boxplot(x= df_train['YearBuilt'], y="SalePrice", data=data)
plt.xticks(rotation=90,fontsize= 9)


# ### Asymétrie et aplatissement

# In[115]:


sns.distplot(df_train['SalePrice'])

plt.suptitle( "Prix de vente")

print("Skewness: %f" % df_train['SalePrice'].skew())
print("Kurtosis: %f" % df_train['SalePrice'].kurt())


# In[116]:


df_train['SalePrice'].describe()


# In[117]:


df_train['SalePrice']


# In[118]:


df_train.shape


# #### Gestion des données manquantes

# In[119]:


#fonction permettant de voir les données manquantes dans un dataframe
def missing_data(df,n):    
    total = df.isnull().sum().sort_values(ascending=False)          
    percentage = (df.isnull().sum() / df.isnull().count()).sort_values(ascending=False)*100 
    No_unique_val = df.nunique()
    missing_data = pd.concat([total, percentage, No_unique_val], axis=1, 
                             keys=['Nombre total de valeurs manquantes', '% valeurs manquantes','Nombre de valeurs uniques'], sort = False)
    
    print(missing_data.head(n))

   
missing_data(df_train,20)


# In[120]:


df_train['PoolQC'].unique()


# * PoolQC, Alley n'ont que 2 valeurs uniques
# * PoolQC a 99,7 % de données manquantes, ce qui signifie que la plupart des valeurs sont NA : Pas de piscine, c'est-à-dire que la plupart des maisons n'ont pas de piscine
# * PoolQC, Alley, MiscFeature sera supprimé en raison du grand nombre de valeurs manquantes

# In[121]:


#données test
missing_data(df_test,34)


# In[122]:


df_test['Utilities'].unique()


# * PoolQC, Alley, MiscFeature seront supprimés en raison d'un grand nombre de valeurs manquantes
# * Utilities n'a qu'une seule valeur unique
# * Utilities sera également supprimé

# In[123]:


# calculer le nombre total de valeurs nulles dans les données d'entraînement
null_train = df_train.isnull().sum().sum()
print(null_train)

# calculer le nombre total de valeurs nulles dans les données de test
null_test = df_test.isnull().sum().sum()
print(null_test)


# In[124]:


# Enregistrez 'SalePrice'column comme train_label
train_label = df_train['SalePrice'].reset_index(drop=True)

# Supprimer 'SalePrice' dudf_train 
df_train = df_train.drop(['SalePrice'], axis=1)
# df_train contient toutes les colonnes d'entrainement


# In[125]:


# les colonnes d'entraînement 
df_train.columns


# In[ ]:




