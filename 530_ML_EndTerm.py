#!/usr/bin/env python
# coding: utf-8

# <div align="center">
# 
# # LAL BAHADUR SHASTRI INSTITUTE OF MANAGEMENT, DELHI
# ### TWO YEAR FULL-TIME PGDM - RBA AND AI&DS
# ### (2026-2028) - Trimester – II
# ### END TERM EXAMINATION, DECEMBER 2026
# #### SET 2
# 
# </div>
# 
# | **Subject:** Machine Learning (Supervised) | **Paper Code:** 40111 |
# |---|---|
# | **Time:** 2 Hours | **Max. Marks:** 40 |
# 
# ---
# ### INSTRUCTIONS:
# 1. Download the ZIP file of the question paper from Moodle and unzip (extract) it. It contains this question paper (PDF) and the answer notebook ML_Supervised_EndTerm_Set02.ipynb.
# 2. Upload the notebook (.ipynb file) in Jupyter Notebook, type your name and roll number in the first cell and run it.
# 3. For every practical question the data is given as a small table. Type this data into a DataFrame in your own code, then solve the question. Write theory answers in the markdown cells and code in the code cells, and run each code cell so that the output is visible.
# 4. Your name and roll number must appear in every output: keep the print line given at the top of each code cell, and end every chart title with TAG (it holds your name and roll number).
# 5. When you finish, download the notebook (File > Download as .ipynb), rename it with your roll number, e.g. 2541_ML_EndTerm.ipynb, put it in a ZIP file named with your roll number (e.g. 2541.zip) and upload the ZIP file on Moodle before time ends.
# 6. There are six questions, one for each CO. All are compulsory. Q3 and Q6 have an internal choice: attempt either the question or its OR question.
# 7. Minor syntax errors will not be penalised if the logic is correct. Marks and CO are shown against each part.

# In[1]:


# ===================== STUDENT DETAILS (RUN THIS CELL FIRST) =====================
STUDENT_NAME = "Sujal Chaudhary"      # e.g. "Riya Sharma"
ROLL_NO = 530                         # e.g. 2541  (numbers only)

# ----------------------------- Do not modify below -----------------------------
assert STUDENT_NAME.strip() not in ("", "____") and int(ROLL_NO) > 0, "Enter your NAME and ROLL_NO above, then run this cell again."
TAG = f"{STUDENT_NAME.strip()} | Roll No: {ROLL_NO}"
from IPython import get_ipython
_ip = get_ipython()
if _ip is not None:
    for _f in list(_ip.events.callbacks["post_run_cell"]):
        if getattr(_f, "__name__", "") == "_exam_stamp":
            _ip.events.unregister("post_run_cell", _f)
    def _exam_stamp(result):
        print(f"\n[{TAG}]")
    _ip.events.register("post_run_cell", _exam_stamp)
print("Details saved for", TAG)


# In[2]:


# Common libraries – run this cell once. Import any scikit-learn tools you need inside your answers.
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
print("Libraries loaded for", TAG)


# ---
# ## ANSWER ALL SIX QUESTIONS (CO-WISE) – Total 40 Marks
# Q3 and Q6 have an internal choice. Attempt **either** the question **or** its OR question, and leave the other one blank.
# 
# **Every code cell already starts with a line that prints your name and roll number – do not delete it. End every chart title with `TAG`.**

# ## Q1. SafeRoute Motor Insurance – Which Type of Machine Learning?  *[5 Marks, CO1]*
# 
# SafeRoute sells car and bike insurance. Its innovation team has listed some ML ideas and wants you to identify the type of machine learning needed for each.

# **Q1 (a)** *[3 Marks, CO1] – Theory*
# 
# Read each situation and say which type of machine learning it is: supervised (regression or classification), unsupervised (clustering / association) or reinforcement learning. Give a one-line reason for each.
# 
# (i) Predict the claim amount (Rs) for an accident.
# 
# (ii) Decide whether a claim is genuine or fake, using past claims already checked by investigators.
# 
# (iii) Group policyholders by their driving behaviour when no labels exist.
# 
# (iv) A chatbot learns which reply solves a customer query fastest by getting a reward each time the chat ends happily.
# 
# (v) Predict the premium a new customer should pay.
# 
# (vi) Find add-on covers that are often bought together.

# **Your answer:
# (i)Supervised- Regression, Because it finds continous numerical value and relation .
# (ii)Supervised- Classification, Because result is to be classified in 2 result only.
# (iii)Unsupervised-Clustering, Because grouping is to be done by model itself as data is unlabelled
# (iv) Reinforcement Learning, Because model is trained with reward when performs well and penalty when performs wrong
# (v)Supervised- Regression, Because it determines on basis of given data the premium and it is numrical continous value
# (vi)Unsupervised- Association, Because it has to be determined the product that is brought together with one**
# 
# _Double-click here and type your answer._

# **Q1 (b)** *[2 Marks, CO1] – Theory*
# 
# Explain binary and multiclass classification with one insurance example of each. A model puts each customer in risk band A, B, C or D – which type is it, and how many classes does it have?

# **Your answer:Binary classification can be defined as the learning model in which the result has to be given in 2 options which can be either 1 or 0 or maybe pass or fail whereas Multiclass classification can be defined as where the result can have more than 2 result options. For example of Insurance- 
# BINARY CLASSIFICATION:- The model has to tell whether the insurance claim will be approved or rejected.Therefore result can have only 2 options therefore binary classification.
# MULTICLASS CLASSIFICATION:-The model has to tell on given the pictures of the car and determine whether the damage is a Dent, Scratch, Paint damage, Soil mark etc.
# 
# **
# 
# _Double-click here and type your answer._

# ## Q2. PowerSave Electricity – AC Hours and the Bill  *[10 Marks, CO2]*
# 
# PowerSave is an electricity distribution company. Its energy advisor wants to show households how the monthly bill (Rs) rises with the hours the air conditioner runs per day. Data of six homes is given.
# 
# **Data (type this into a DataFrame in your code):**
# 
# | Home | AC_Hours | Bill |
# |---|---|---|
# | H1 | 2 | 1250 |
# | H2 | 4 | 1700 |
# | H3 | 6 | 2250 |
# | H4 | 8 | 2650 |
# | H5 | 10 | 3200 |
# | H6 | 12 | 3600 |

# **Q2 (a)** *[3 Marks, CO2] – Theory*
# 
# (Numerical) Suppose the regression line is Bill = 700 + 250 × AC_Hours. (i) Calculate the bill for a home that runs the AC 5 hours a day and one that runs it 9 hours a day. (ii) A bill was Rs 3,700. For how many hours a day did the AC run? (iii) Home H4 runs the AC 8 hours and its bill was Rs 2,650. Find the error (actual − predicted).

# **Your answer:
# (i) 1950, 2950**
# (ii) 12 hours
# (iii)50
# _Double-click here and type your answer._

# **Q2 (b)** *[4 Marks, CO2] – Code*
# 
# (i) Create the DataFrame.  (ii) Train a LinearRegression model (from sklearn.linear_model) with AC_Hours as X and Bill as y.
# 
# (iii) Print the slope (coef_) and the intercept (intercept_), rounded to 2 decimals, and print the regression equation using them.

# In[5]:


# Q2 (b) – write your code here
print("Name:", STUDENT_NAME, "| Roll No:", ROLL_NO)
from sklearn.linear_model import LinearRegression
import pandas as pd
data = ({
'AC_hours' : [2,4,6,8,10,12],
'bill' : [1250,1700,2250,2650,3200,3600]
})
df= pd.DataFrame(data)
print(df)
x=df[['AC_hours']]
y=df['bill']

model = LinearRegression()
model.fit(x,y)

print("Slope=",round(model.coef_[0],2))
print("Intercept =", round(model.intercept_,2))
print("Total Bill =",round(model.intercept_,2),"+",round(model.coef_[0],2),"*AC_Hours")



# **Q2 (c)** *[3 Marks, CO2] – Code*
# 
# (i) Predict Bill for AC_Hours = 7 and 14.
# 
# (ii) Draw a scatter plot of the data with the regression line. Give axis labels and a title that ends with TAG.

# In[6]:


# Q2 (c) – write your code here
print("Name:", STUDENT_NAME, "| Roll No:", ROLL_NO)
new_data=({
'AC_hours' : [7,14]
})
df=pd.DataFrame(new_data)
predictions=model.predict(df)
print("Predications =",predictions)

import matplotlib.pyplot as plt
plt.scatter(x,y,label='actual data')
plt.plot(x,model.predict(x),color='red',label='regression line')
plt.xlabel("Number of AC hours")
plt.ylabel("Bill ")
plt.title(" AC hours vs Bill")
plt.legend()
plt.show()


# ## Q3. TeleFast Broadband – A Complaint Prediction Project  *[8 Marks, CO3]*
# 
# TeleFast provides home broadband. It wants an ML model to predict which customers are likely to raise a complaint next week, so that engineers can fix problems early. The team follows CRISP-DM.

# **Q3 (a)** *[4 Marks, CO3] – Theory*
# 
# Write the six phases of CRISP-DM in the correct order and state what is done in each phase in one line.

# **Your answer:**
# 
# _Double-click here and type your answer._

# **Q3 (b)** *[4 Marks, CO3] – Theory*
# 
# The team did the activities below. Name the CRISP-DM phase in which each activity is done.
# 
# (i) Agreeing with the service head that the goal is to cut complaints by 20%.
# 
# (ii) Pulling three months of speed-test and complaint data and checking its summary statistics.
# 
# (iii) Filling missing speed readings with the median speed.
# 
# (iv) Training a logistic regression model and a decision tree.
# 
# (v) Comparing the precision and recall of the two models on test data.
# 
# (vi) Sending the daily list of high-risk customers to the field engineers.
# 
# (vii) Up-sampling the customers who complained, because they are only 5% of the data.
# 
# (viii) Drawing a chart of complaints by area to understand the data.

# **Your answer:
# 3(a) 6 phases of CRISP-DM are-
#      1- Business Understanding - Understanding what problem is the organisation facing and the environment.
#      2- Data Understanding - Collecting the dataset which is required and exploring it.
#      3- Data Prepration - In this process the data is prepared for model training and validation, all the null values and                                 duplicated values are checked and data preprocessing is done. **
#      4- Modeling - In this stage the model is trained using various required algorithms according to the data and the required                    result.
#      5- Evaluation - In this step the model is tested for validation on differernt datasets and checked whether the model is                        performing accurately and with accuracy as well as precision and giving the required results.
#      6- Deployement - In this stage the model is integrated with the platforms and softwares of the organisation for which the                       model was being prepared and now the model works with the live data.
#      
# 3(b)(i) Business Understanding
#     (ii)Data Understanding
#     (iii)Data Prepration
#     (iv)Modelling
#     (v)Evaluation
#     (vi)Deployement
#     (vii)Data Prepration
#     (viii)Data Understanding 
# _Double-click here and type your answer._

# ## OR
# 
# ## OR – Q3. TandoorTales Restaurants – A Table Booking Project  *[8 Marks, CO3]*
# 
# TandoorTales runs restaurants in Delhi. Many customers book a table and do not turn up, so it wants an ML model to predict no-shows, following CRISP-DM.

# **Q3 (a)** *[4 Marks, CO3] – Theory*
# 
# What is CRISP-DM? Explain the Data Understanding and Data Preparation phases with one example each for TandoorTales, and write all six phases in order.

# **Your answer:**
# 
# _Double-click here and type your answer._

# **Q3 (b)** *[4 Marks, CO3] – Theory*
# 
# The team did the activities below. Name the CRISP-DM phase in which each activity is done.
# 
# (i) Finding out from the manager how much each empty table costs.
# 
# (ii) Removing bookings that were entered twice.
# 
# (iii) Checking the summary statistics of party size and booking lead time.
# 
# (iv) Training a decision tree to predict no-shows.
# 
# (v) Checking how many no-shows the model caught last month.
# 
# (vi) Showing a 'high no-show risk' tag on the reservation screen.
# 
# (vii) Filling the missing party size with the median.
# 
# (viii) Deciding that the model is useful only if it catches at least 60% of no-shows.

# **Your answer:**
# 
# _Double-click here and type your answer._

# ## Q4. TrustCard – Credit Card Default Model  *[8 Marks, CO4]*
# 
# TrustCard issues credit cards. Only about 1 in 5 customers fails to pay the bill (default = 1), so the training data has 800 non-defaulters and 200 defaulters. The results of the model on 10 test customers are given.
# 
# **Data (type this into a DataFrame in your code):**
# 
# | Customer | C1 | C2 | C3 | C4 | C5 | C6 | C7 | C8 | C9 | C10 |
# |---|---|---|---|---|---|---|---|---|---|---|
# | Actual | 0 | 1 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 |
# | Predicted | 0 | 1 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |

# **Q4 (a)** *[3 Marks, CO4] – Theory*
# 
# (i) What is an imbalanced dataset? (ii) While up-sampling, the analyst sets a sampling strategy (the target ratio of minority to majority). With 800 non-defaulters and 200 defaulters, how many defaulter rows will there be after up-sampling with sampling_strategy = 1.0 and with 0.5? (iii) Why is bootstrapping (sampling with replacement) needed for up-sampling?

# **Your answer:
# (i) Imbalanced Dataset can be defined as the dataset in which there are 2 groups of data one is extremely high and the other is extrtemely low which may lead to false prediction by the model.
# (ii) There will be 1600 defaulters row with this upsampling strategy and 800 rows of non defaulters because as it is given in ques that ratio is of 1:0.5 (i.e. 2:1) of Minority to Majority.**
# (iii)Bootstrapping sampling is the technique in which the values of a dataset are kept replacing with the values present in dataset only which also may lead to double counting of a single situation.It helps in upsampling with replacement and increasing the sample size.
# 
# _Double-click here and type your answer._

# **Q4 (b)** *[3 Marks, CO4] – Theory*
# 
# (Numerical) On 500 test cases the model gave: TP = 40, FN = 10, FP = 25, TN = 425 (positive = default). Draw the 2 × 2 confusion matrix and calculate the accuracy, precision and recall.

# **Your answer:
#                           Predicted Default               Predicted Non- Default**
# ACTUAL DEFAULT                 TP= 40                               FN= 10
# ACTUAL NON- DEFAULT            FP= 25                               TN= 425
# 
# 
# ACCURACY = 40.85
# PRECISION = 0.615
# RECALL = 0.8
# _Double-click here and type your answer._

# **Q4 (c)** *[2 Marks, CO4] – Code*
# 
# Store the Actual and Predicted rows of the table in two lists. Using sklearn.metrics, print the confusion matrix, TN, FP, FN, TP (use .ravel()) and the accuracy.

# In[9]:


# Q4 (c) – write your code here
print("Name:", STUDENT_NAME, "| Roll No:", ROLL_NO)
from sklearn.metrics import confusion_matrix,accuracy_
Actual :[0,1,0,0,0,0,1,0,0,0] 
Predicted : [0,1,0,1,0,0,0,0,0,0]
print(cm)
TP,TN,FP,FN=(cm.ravel())


# ## Q5. Machine Learning in Insurance  *[3 Marks, CO5]*
# 
# SafeRoute's board wants examples of how machine learning is used across the insurance industry.

# **Q5** *[3 Marks, CO5] – Theory*
# 
# Give three business applications of machine learning in insurance. For each, give a short example and name the type of ML used.

# **Your answer:
# Uses in businesses-
# (i)Risk Analysis- Insurance companies can analyse the risk that can occur with the use of past records and analyse it using regression analysis.
# (ii)Marketing Analysis- The company can analyse the market trends and on basis of which can design their producst of insurance that which requirement is market having.
# (iii)HR Management- The companies can observe the pattern of employee turnover ratio and accordingly plan that future upcoming hr requirements will occur.**
# 
# _Double-click here and type your answer._

# ## Q6. GymPro Fitness – Will the Member Renew?  *[6 Marks, CO6]*
# 
# GymPro runs gyms in Kolkata. It wants a decision tree that predicts whether a member will renew the membership (Renewed: 1 = Yes) from visits per week and months as a member. Data of 8 members is given.
# 
# **Data (type this into a DataFrame in your code):**
# 
# | Member | Visits_per_Week | Months_Member | Renewed |
# |---|---|---|---|
# | G1 | 4 | 10 | 1 |
# | G2 | 1 | 2 | 0 |
# | G3 | 3 | 8 | 1 |
# | G4 | 1 | 3 | 0 |
# | G5 | 5 | 12 | 1 |
# | G6 | 2 | 4 | 0 |
# | G7 | 3 | 6 | 1 |
# | G8 | 2 | 9 | 0 |

# **Q6 (a)** *[2 Marks, CO6] – Theory*
# 
# How does a decision tree decide which feature to split on first? What is entropy (in simple words)?

# **Your answer:**
# 
# _Double-click here and type your answer._

# **Q6 (b)** *[4 Marks, CO6] – Code*
# 
# (i) Create the DataFrame and train a DecisionTreeClassifier(max_depth=2, random_state=0) from sklearn.tree with Visits_per_Week and Months_Member as X and Renewed as y.
# 
# (ii) Print the accuracy on the same data and print the rules of the tree using export_text (from sklearn.tree).
# 
# (iii) Predict Renewed for the new case(s): (Visits_per_Week = 3, Months_Member = 7).

# In[ ]:


# Q6 (b) – write your code here
print("Name:", STUDENT_NAME, "| Roll No:", ROLL_NO)



# ## OR
# 
# ## OR – Q6. QuickLoan Finance – Will the EMI Be Paid on Time?  *[6 Marks, CO6]*
# 
# QuickLoan gives small personal loans. It wants a decision tree that predicts whether a borrower will pay the EMI on time (On_Time: 1 = Yes) from monthly income and EMI amount (both Rs thousand). Data of 8 borrowers is given.
# 
# **Data (type this into a DataFrame in your code):**
# 
# | Borrower | Income_k | EMI_k | On_Time |
# |---|---|---|---|
# | B1 | 60 | 10 | 1 |
# | B2 | 25 | 12 | 0 |
# | B3 | 45 | 8 | 1 |
# | B4 | 30 | 15 | 0 |
# | B5 | 80 | 20 | 1 |
# | B6 | 20 | 9 | 0 |
# | B7 | 50 | 12 | 1 |
# | B8 | 35 | 18 | 0 |

# **Q6 (a)** *[2 Marks, CO6] – Theory*
# 
# What is overfitting in a decision tree? Name two settings (hyper-parameters) used to control it.

# **Your answer:**
# Overfitting is the phenomenon in which the model has been trained too deeply due to which the model takes into consideration the noise of the environment as well as the model becomes too complex to interpret and understand.
# Two hyperparameters are:-
# 1 Max_depth
# 2 max_split_max
# _Double-click here and type your answer._

# **Q6 (b)** *[4 Marks, CO6] – Code*
# 
# (i) Create the DataFrame and train a DecisionTreeClassifier(max_depth=2, random_state=0) from sklearn.tree with Income_k and EMI_k as X and On_Time as y.
# 
# (ii) Predict On_Time for the new case(s): (Income_k = 55, EMI_k = 10) and (Income_k = 28, EMI_k = 14).
# 
# (iii) Draw the tree using plot_tree (from sklearn.tree) with feature names and filled=True, and a title that ends with TAG.

# In[ ]:


# Q6 OR (b) – write your code here
print("Name:", STUDENT_NAME, "| Roll No:", ROLL_NO)



# ---
# <div align="center"><b>*** END OF QUESTION PAPER ***</b></div>
# 
# **Before you leave:** save this notebook, download it (File > Download as .ipynb), rename it with your roll number (e.g. `2541_ML_EndTerm.ipynb`), put it in a ZIP file named with your roll number (e.g. `2541.zip`) and upload the ZIP on Moodle.
# 
# ### CO MATRIX
# | Q. No. | CO-1 | CO-2 | CO-3 | CO-4 | CO-5 | CO-6 | Total |
# |---|---|---|---|---|---|---|---|
# | | ML concepts | ML in Python | ML project & data prep | Model evaluation | Ethics | ML strategy | |
# | 1 | 5 |  |  |  |  |  | 5 |
# | 2 |  | 10 |  |  |  |  | 10 |
# | 3 (or OR) |  |  | 8 |  |  |  | 8 |
# | 4 |  |  |  | 8 |  |  | 8 |
# | 5 |  |  |  |  | 3 |  | 3 |
# | 6 (or OR) |  |  |  |  |  | 6 | 6 |
# | **Total** | **5** | **10** | **8** | **8** | **3** | **6** | **40** |
