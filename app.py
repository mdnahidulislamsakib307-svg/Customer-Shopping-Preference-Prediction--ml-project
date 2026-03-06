#!/usr/bin/env python
# coding: utf-8

# In[2]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split,GridSearchCV,cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.pipeline import Pipeline 
from sklearn.metrics import accuracy_score,classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import joblib as jb
import streamlit as st


# In[24]:


df = pd.read_csv("C:\\Users\\USER-11\\Downloads\\online vs store shopping dataset.csv")


# In[25]:


df.head()


# In[26]:


df.dtypes


# In[27]:


df.isnull().sum()


# In[28]:


df.duplicated().sum()


# In[73]:


plt.figure(figsize=(8,5))
sns.countplot(x='shopping_preference', data=df)
plt.title('Shopping Preference Distribution')
plt.xlabel('Shopping Preference')
plt.ylabel('Count')
plt.savefig('bar_shopping_preference.png')
plt.show()


# In[74]:


plt.figure(figsize=(8,5))
sns.countplot(x='gender', hue='shopping_preference', data=df)
plt.title('Shopping Preference by Gender')
plt.xlabel('Gender')
plt.ylabel('Count')
plt.savefig('bar_gender_preference.png')
plt.show()


# In[75]:


plt.figure(figsize=(8,5))
sns.scatterplot(
    x='monthly_income',
    y='avg_online_spend',
    hue='shopping_preference',
    data=df
)
plt.title('Income vs Online Spending')
plt.xlabel('Monthly Income')
plt.ylabel('Average Online Spend')
plt.savefig('scatter_income_spend.png')
plt.show()


# In[76]:


age_orders = df.groupby('age')['monthly_online_orders'].mean()
plt.figure(figsize=(8,5))
plt.plot(age_orders)
plt.title('Average Online Orders by Age')
plt.xlabel('Age')
plt.ylabel('Avg Online Orders')
plt.savefig('line_age_orders.png')
plt.show()


# In[77]:


plt.figure(figsize=(12,8))
corr = df.select_dtypes(include='number').corr()
sns.heatmap(
    corr,
    annot=True,
    cmap='coolwarm',
    fmt='.2f'
)
plt.title('Feature Correlation Heatmap')
plt.savefig('heatmap_correlation.png')
plt.show()


# In[92]:


x = df.drop(['shopping_preference','impulse_buying_score', 'discount_sensitivity', 'delivery_fee_sensitivity', 'online_payment_trust_score', 'tech_savvy_score', 'avg_online_spend', 'environmental_awareness', 'avg_delivery_days', 'monthly_online_orders', 'time_pressure_level', 'need_touch_feel_score', 'product_availability_online', 'return_frequency'],axis=1)
y = df['shopping_preference']


# In[93]:


numerical_cols = x.select_dtypes(include=['int64','float64']).columns.tolist()


# In[94]:


categorical_cols = x.select_dtypes(include=['object']).columns.tolist()


# In[95]:


numerical_transformer=Pipeline(steps=[
    ('imputer',SimpleImputer(strategy='mean')),
    ('scaler',StandardScaler())
])


# In[96]:


categorical_transformer = Pipeline(steps=[
    ('imputer',SimpleImputer(strategy='most_frequent')),
    ('onehot',OneHotEncoder(handle_unknown='ignore'))
     ])


# In[97]:


preprocessor = ColumnTransformer(transformers=[
    ('num',numerical_transformer,numerical_cols),
    ('cat',categorical_transformer,categorical_cols)
])


# In[98]:


X_train,X_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)


# In[99]:


model= Pipeline(steps=[
    ('pre',preprocessor),('reg',LogisticRegression(max_iter=1000))
])


# In[100]:


model.fit(X_train,y_train)


# In[104]:


y_pred = model.predict(X_test)

print(f'Accuracy{accuracy_score(y_pred,y_test)*100:.2f}')
print(f'{classification_report(y_pred,y_test,zero_division=0)}')


# In[105]:


jb.dump(model,'LogisticRegression.pkl')


# In[106]:


feature_names = model.named_steps['pre'].get_feature_names_out()
importances = model.named_steps['reg'].coef_[0]
feat_imp = pd.Series(importances, index=feature_names)
feat_imp.sort_values(ascending=False).plot(kind='barh')


# In[107]:


load = jb.load('LogisticRegression.pkl')
st.title('Customer Shopping Preference Prediction')
age =st.number_input('age')
gender=st.selectbox('Gender',['Male','Female','Other'])
city_tier=st.selectbox('city_tier',['Tier 1','Tier 3','Tier 2'])
monthly_income=st.number_input('monthly_income')
daily_internet_hours=st.number_input('daily_internet_hours')
smartphone_usage_years=st.number_input('smartphone_usage_years')
social_media_hours=st.number_input('social_media_hours')
avg_store_spend=st.number_input('avg_store_spend')
free_return_importance=st.number_input('free_return_importance')
monthly_store_visits=st.number_input('monthly_store_visits')
brand_loyalty_score= st.number_input('brand_loyalty_score')
if st.button('Predict'):
    data = pd.DataFrame({
        'age':[age],
        'gender':[gender],
        'city_tier':[city_tier],
        'monthly_income':[monthly_income],
        'daily_internet_hours':[daily_internet_hours],
        'smartphone_usage_years':[smartphone_usage_years],
        'social_media_hours':[social_media_hours],
        'avg_store_spend':[avg_store_spend],
        'free_return_importance':[free_return_importance],
        'monthly_store_visits':[monthly_store_visits],
        'brand_loyalty_score':[brand_loyalty_score]
    })
    prediction = load.predict(data)
    st.success(f'Customer Shopping Preference Prediction : {prediction[0]}')


# In[ ]:





# In[ ]:





# In[ ]:




