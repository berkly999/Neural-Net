#importing libraries
import pandas as pd
import numpy as np


#reading dataset
data = pd.read_csv("HealthIndicatorsDataset.csv")

#Setting variables to starting states
max = False
length = len(data)
numOfColumns = int(input("How Many Columns Do You Want To Linearise?  "))
columns = []
maxvalues = []

#adding all columns and maxvalues to arrays
for x in range (0,numOfColumns):
    #asking user which column to use and what max value for that column is
    column = input("Enter Column Name to Linearise:  ")
    max = input("Enter Max Value for Column (u for unknown):  ")
    if max == 'u':
        findMax = True
    else:
        max = float(max)

    #Finding max value if it is not known
    if findMax == True:
        max = 0
        for i in range(0,length):
           if data.iloc[i][column] > max:
                max = data.iloc[i][column]
        print("Max Value Found: ", max)
    
    #appending max value and column name to arrays
    columns.append(column)
    maxvalues.append(max)
    findMax = False

#iterating through each column linearising the values

#iterating through each column
for i in range(0,numOfColumns):
    column = columns[i]
    max = maxvalues[i]
    for y in range(0,length):
        data.iloc[y][column] = data.iloc[y][column]/max


#replacing what is in csv file with my dataframe
data.to_csv('HealthIndicatorsDataset.csv')

#Letting user know program is complete
print("Linearisation Complete")

