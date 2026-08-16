#importing libraries
import pandas as pd
import numpy as np
import math
import random
import warnings

warnings.simplefilter(action='ignore', category = pd.errors.PerformanceWarning)

#defining activation functions and derivatives as functions
def relu(x):
    return max(0,x)

def hyptan(x):
    return (2/(1 + math.exp((-2*x))))-1

def sigmoid(x):
    return 1/(1+math.exp(-1*x))

def reluderiv(x):
    if x <= 0:
        return 0
    else:
        return 1

def hyptanderiv(x):
    return 1- (x*x)

def sigmoidderiv(x):
    return x*(1-x)

def linearise(value, maxValue):
    return value/maxValue

#Defining neurone as a class
class Neurone():
    #defining function to initialise the neurone
    def __init__(self, perameters, activationFunction, layer):
        self.layer = layer
        #input neurones do not need weights or bias so only setting them if needed
        if self.layer.lower() != 'input': 
            #setting its weights and bias as local variables
            #takes in 'perameters' as an array of weights where the final item is the bias
            self.bias = perameters[-1]
            self.weights = perameters
            self.weights.pop()
        self.activation = activationFunction

    
    #running calculations for a forward pass of the neurone
    def run(self, inputs):
        #inputs should be array in hidden and output neurones but should be a float in case of input
        self.inputs = inputs
        #running weighted sum - multiplying weights with inputs and adding them up
        if self.layer.lower() != 'input':
            self.total = 0
            for i in range (0,len(inputs)):
                self.total += (self.weights[i] * self.inputs[i])
        
            self.total += self.bias
        
        #if not, setting total to the input
        else:
            self.total = self.inputs

        #running total through activation function 
        #ReLU
        if self.activation.lower() == 'relu':
            self.output = relu(self.total)
        
        #Hyptan
        elif self.activation.lower() == 'hyptan':
            self.output = hyptan(self.total)

        #Sigmoid
        elif self.activation.lower() == 'sigmoid':
            self.output = sigmoid(self.total)
        
        #returning the output of the neurone function
        return self.output

    #function to return the perameters of the neurone so they can be saved
    def returnPerameters(self):
        self.tempPerameters = self.weights
        self.tempPerameters.append(self.bias)
        return self.tempPerameters


    #calculates delta value for output neurones
    def calculateDeltaOutput(self, expected):
        #calculating the delta variable for backpropogation
        #ReLU
        if self.activation.lower() == 'relu':
            self.delta = (self.output - expected) * reluderiv(self.output)
        
        #Hyptan
        elif self.activation.lower() == 'hyptan':
            self.delta = (self.output - expected) * hyptanderiv(self.output)

        #Sigmoid
        elif self.activation.lower() == 'sigmoid':
            self.delta = (self.output - expected) * sigmoidderiv(self.output)

        return self.delta


    #calculates delta value for hidden neurones
    #belowdeltas should be an array of deltas for the layer beneath
    #weights should be an array of weights that correspond with each delta
    def calculateDeltaHidden(self, belowDeltas, belowWeights):
        self.deltaCalcTotal = 0
        for i in range(0, len(belowDeltas)):
            self.deltaCalcTotal += (belowDeltas[i] * belowWeights[i])
        

        if self.activation.lower() == 'relu':
            self.delta = self.deltaCalcTotal * reluderiv(self.output)
        
        #Hyptan
        elif self.activation.lower() == 'hyptan':
            self.delta = self.deltaCalcTotal * hyptanderiv(self.output)

        #sigmoid
        elif self.activation.lower() == 'sigmoid':
            self.delta = self.deltaCalcTotal * sigmoidderiv(self.output)

        return self.delta
    
    #calculates changes of weights and bias for neurone
    def calculatePerameterChanges(self, learningRate):
        if self.layer.lower() != 'input':
            self.weightChanges = []
            for item in self.inputs:
                self.weightChanges.append(learningRate*self.delta*item)
        
            self.biasChange = learningRate*self.delta
    
    #changes values for weights and bias
    def updatePerameters(self):
        if self.layer.lower() != 'input':
            for i in range(0,len(self.weights)):
                self.weights[i] = self.weights[i] - self.weightChanges[i]
        
            self.bias = self.bias - self.biasChange






#Defining Neural Network class
class NeuralNet():
    #dimensions should be an array of each of the sizes of layers with first being input and last being output e.g. [3, 4, 4, 3]
    #new (bool) decides whether or not the weights are initially randomised or already saved, True randomises
    #name should be a string with a name for the csv file to save the neural net on
    def __init__(self, dimensions, new, name):
        self.neurones = []
        self.inputNames = []
        self.outputNames = []
        self.linearise = []
        self.maxValues = []
        self.name = name
        self.file = name + '.csv'
        self.dimensions = dimensions

        #if weights and biases need randomising
        if new == True:
            #Getting names for the inputs and information to linearise them if necessary
            for x in range(0,dimensions[0]):
                print("Please Enter Name For Input", str(x + 1) + ":  ")
                self.newInput = input('')
                self.inputNames.append(self.newInput)

                print("Does This Input Need Linearising (y/n):")
                self.needLinear = input('')
                if self.needLinear.lower() == 'y':
                    self.linearise.append(True)
                    print("Please Enter Max Value For This Input:")
                    self.maxValues.append(float(input('')))
                else:
                    self.linearise.append(False)
                    self.maxValues.append('None')


            
            #Getting names for the outputs
            for x in range(0,dimensions[-1]):
                print("Please Enter Name For Output", str(x + 1) + ":  ")
                self.newOutput = input('')
                self.outputNames.append(self.newOutput)


            #appends a set of arrays to the neurones array
            for i in range (0, len(dimensions)):
                self.neurones.append([])
                #appends the correct number of neurones to the array
                for x in range(0, int(dimensions[i])):
                    perameters = []
                    #if it is an input neurone
                    if i == 0:
                        self.neurones[i].append(Neurone(perameters, 'ReLU', 'input'))
                        
                    
                    #if it is an output neurone
                    elif i == (len(dimensions) - 1):
                        #randomising weights and bias for neurone
                        for y in range (0,(int(dimensions[i-1]))+1):
                            perameters.append(random.uniform(-1, 1))
                        self.neurones[i].append(Neurone(perameters, 'Sigmoid', 'output'))
                        

                    #if it is a hidden neurone
                    else:
                        #randomising weights and bias for neurone
                        for y in range (0,(int(dimensions[i-1]))+1):
                            perameters.append(random.uniform(-1, 1))
                        self.neurones[i].append(Neurone(perameters, 'Hyptan', 'hidden'))
        

        #if weights and bias already exist
        else:
            self.peramFrame = pd.read_csv(self.file)

            #getting names for inputs and outputs
            #working out total number of neurones
            self.totalneurones = 0
            for number in dimensions:
                self.totalneurones += number
            self.framerows = self.totalneurones - self.dimensions[0]

            #getting names for inputs
            for i in range(0,dimensions[0]):
                self.inputNames.append(self.peramFrame.iloc[self.framerows][str(i)])

            #getting names for outputs
            for i in range(0, dimensions[-1]):
                self.outputNames.append(self.peramFrame.iloc[self.framerows + 1][str(i)])

            #getting max values
            for i in range(0,dimensions[0]):
                self.maxValues.append(float(self.peramFrame.iloc[self.framerows + 2][str(i)]))
            
            #Finding out which inputs need linearising
            for i in range(0,dimensions[0]):
                self.linearise.append((self.peramFrame.iloc[self.framerows + 3][str(i)]))
            

            

            #appends a set of arrays to the neurones array
            self.count = 0
            for i in range (0, len(dimensions)):
                self.neurones.append([])
                #appends the correct number of neurones to the array
                for x in range(0, int(dimensions[i])):
                    perameters = []
                    #if it is an input neurone
                    if i == 0:
                        self.neurones[i].append(Neurone(perameters, 'ReLU', 'input'))
                        
                    
                    #if it is an output neurone
                    elif i == (len(dimensions) - 1):
                        #getting weights and bias for the neurone
                        for y in range(0, (int(dimensions[i-1])+1)):
                            perameters.append(float(self.peramFrame.iloc[self.count][str(y)]))
                        #adding neurone to neural net
                        self.neurones[i].append(Neurone(perameters, 'Sigmoid', 'output'))
                        self.count += 1
                        

                    #if it is a hidden neurone
                    else:
                        #getting weights and bias for the neurone
                        for y in range (0,(int(dimensions[i-1]))+1):
                            perameters.append(float(self.peramFrame.iloc[self.count][str(y)]))
                        #adding neurone to neural net
                        self.neurones[i].append(Neurone(perameters, 'Hyptan', 'hidden'))
                        self.count += 1
                    
   
   
    def forwardPass(self, inputs, write):
        #write should be a true or false value to determine whether or not to print or return outputs
        #inputs should be an array of the inputs to the neural net in order
        #Setting outputs as a 2d array of outputs from each layer (first array is inputs for the network)
        self.inputs = []
        self.inputs.append(inputs)
        self.firstLayer = True
        self.write = write

        #iterating through each layer in neural network
        for layer in self.neurones:
            self.inputs.append([])
            
            
            #if not working on first layer
            if self.firstLayer == False:
                for neurone in layer:
                    self.inputs[-1].append(neurone.run(self.inputs[-2]))
            
            
            #if working on first layer each neurone only gets one input so the following code runs.
            #This feeds the neurone it's input as a float rather than array
            else:
                #iterates through each neurone in input layer and runs it with only one input
                for i in range(0, len(layer)):
                    self.inputs[-1].append(layer[i].run(self.inputs[0][i]))

                #telling it that it is no longer on the first layer
                self.firstLayer = False
            

        if self.write == True:
            for x in range(0,len(self.inputs[-1])):
                print(self.outputNames[x] + ':  ', self.inputs[-1][x])
        else:
            return self.inputs[-1]
    

    def saveWeights(self, finish):
        #creating dataframe for weights
        self.weightsFrame = pd.DataFrame()

        #Finding largest set of weights
        self.maxperams = 0
        for a in range(1, len(self.dimensions)):
            if self.dimensions[a] > self.maxperams:
                self.maxperams = self.dimensions[a]
        
        self.maxperams += 1

        #adding the correct number of columns to the dataframe
        for b in range(0,self.maxperams):
            self.weightsFrame.insert(b, str(b), [], True)

        #iterating through each neurone in each layer skipping the input neurones
        for level in self.neurones:
            for neurone in level:
                if neurone.layer != 'input':
                    self.tempPerameters = neurone.returnPerameters()
                    
                    #filling enpty items in list
                    while len(self.tempPerameters) < self.maxperams:
                        self.tempPerameters.append('None')
                    

                    #appending the values to the dataframe
                    self.newRow = {}
                    for c in range(0, self.maxperams):
                        self.newRow[str(c)] = self.tempPerameters[c]
                    self.weightsFrame = self.weightsFrame._append(self.newRow, ignore_index=True)
        
        self.tempinputNames = self.inputNames
        self.tempoutputNames = self.outputNames
        self.tempLinearise = self.linearise
        self.tempMaxValues = self.maxValues
        #filling empty items in list
        while len(self.tempinputNames) < self.maxperams:
            self.tempinputNames.append('None')
        while len(self.tempoutputNames) < self.maxperams:
            self.tempoutputNames.append('None')
        while len(self.tempLinearise) < self.maxperams:
            self.tempLinearise.append('None')
        while len(self.tempMaxValues) < self.maxperams:
            self.tempMaxValues.append('None')

        #adding input names, output names and linearisation data to save file
        self.newRow = {}
        for d in range(0,len(self.tempinputNames)):
            self.newRow[str(d)] = self.tempinputNames[d]
        self.weightsFrame = self.weightsFrame._append(self.newRow, ignore_index = True)

        self.newRow = {}
        for d in range(0, len(self.tempoutputNames)):
            self.newRow[str(d)] = self.tempoutputNames[d]
        self.weightsFrame = self.weightsFrame._append(self.newRow, ignore_index = True)

        self.newRow = {}
        for d in range(0, len(self.tempMaxValues)):
            self.newRow[str(d)] = self.tempMaxValues[d]
        self.weightsFrame = self.weightsFrame._append(self.newRow, ignore_index = True)

        self.newRow = {}
        for d in range(0, len(self.tempLinearise)):
            self.newRow[str(d)] = self.tempLinearise[d]
        self.weightsFrame = self.weightsFrame._append(self.newRow, ignore_index = True)
        
        

        self.weightsFrame.to_csv(self.file)

        if finish == False:
            self.__init__(self.dimensions, False, self.name)
    


    #Function to train the AI
    #trainingData should be the name of the csv file to train from
    #columns should be an array of strings with the names of the columns
    #trainingExamples should be an integer with the number of training examples to use
    #learning rate should be a float of the learning rate
    #convergence should be the goal for the convergence
    #labelled should be name of labelled column
    #resultsDict should be a dictionary with what is in labelled column and what the output neurones should show
    #autoSave should be a boolean variable saying if it should autosave
    #saveTime should be an int saying after how many epoch it should save
    def train(self, trainingData, columns, trainingExamples, learningRate, convergence, labelled, resultsDict, autoSave, saveTime):
        #setting up dataframe and other variables
        self.learningRate = learningRate
        self.convergence = convergence
        self.columns = columns
        self.readColumns = self.columns
        self.readColumns.append(labelled)
        self.trainingData = pd.read_csv(trainingData, usecols = self.readColumns)
        self.trainingExamples = int(trainingExamples)
        self.trainingData = self.trainingData.head(self.trainingExamples)
        self.loss = 1
        self.resultsDict = resultsDict
        self.epoch = 0
        self.autoSave = autoSave

        
        
        #training loop
        #will run every value over and over until reaches convergence
        while self.loss > self.convergence:
            self.totalLoss = 0
            #for each training example
            for x in range(0, self.trainingExamples):
                #gets data from dataframe to feed into forward pass
                self.forwardinputs = []
                for col in self.columns:
                    self.forwardinputs.append(self.trainingData.iloc[x][col])
                
                #runs a forward pass
                self.results = self.forwardPass(self.forwardinputs, False)

                self.predictedOutputs=(resultsDict[self.trainingData.iloc[x][labelled]])

                #calculating loss for this example
                self.individualTotalLoss = 0
                for z in range (0, len(self.results)):
                    self.individualTotalLoss += (self.results[z] - self.predictedOutputs[z])**2
                self.individualLoss = self.individualTotalLoss/len(self.results)
                self.totalLoss += self.individualLoss
                
                #running backwards pass
                self.count = 0
                self.feedExpected = 0
                self.deltaValues = []
                for i in range(len(self.neurones)-1, -1, -1):
                    self.deltaValues.append([])
                    self.neuronePos = 0
                    for neurone in self.neurones[i]:
                        if neurone.layer.lower() == 'output':
                            self.deltaValues[self.count].append(neurone.calculateDeltaOutput(self.predictedOutputs[self.feedExpected]))
                            self.feedExpected+=1
                        else:
                            self.feedingWeights = []
                            for node in self.neurones[i+1]:
                                self.feedingWeights.append(node.weights[self.neuronePos])
                            neurone.calculateDeltaHidden(self.deltaValues[-2], self.feedingWeights)
                        self.neuronePos+=1
                    self.count += 1

                    #calculating weight changes
                    for neurone in self.neurones[i]:
                        neurone.calculatePerameterChanges(self.learningRate)
                
                #updating all weights
                for layer in self.neurones:
                    for neurone in layer:
                        neurone.updatePerameters()
            
            self.loss = self.totalLoss/self.trainingExamples
            self.epoch += 1
            print(self.epoch, '      ', self.loss)

            #autosave
            if self.epoch % saveTime == 0 and self.autoSave == True:
                self.saveWeights(False)
                print('Autosave Complete!')

                

        print("Training Complete!")


    def test(self, testingData, columns, testingExamples, labelled, resultsDict):
        self.columns = columns
        self.readColumns = self.columns
        self.readColumns.append(labelled)
        self.testingData = pd.read_csv(testingData, usecols = self.readColumns)
        self.testingExamples = int(testingExamples)
        self.testingData = self.testingData.tail(self.testingExamples)
        self.resultsDict = resultsDict

        self.successful = 0

        for x in range(0, testingExamples):
            self.forwardinputs = []
            for col in self.columns:
                self.forwardinputs.append(self.testingData.iloc[x][col])
            
            self.results = self.forwardPass(self.forwardinputs, False)
            self.answerIndex = np.array(self.results).argmax()
            self.checkAnswer = []
            for i in range(0, len(self.results)):
                if i == self.answerIndex:
                    self.checkAnswer.append(1)
        
                else:
                    self.checkAnswer.append(0)
            
            if self.testingData.iloc[x][labelled] == list(self.resultsDict.keys())[list(self.resultsDict.values()).index(self.checkAnswer)]:
                self.successful += 1
        
        return (self.successful/self.testingExamples)*100
    

    def manual(self):
        self.manualInputs = []
        print("Please Enter The Following:")
        for x in range(0,len(self.inputNames)):
            print('\n' + self.inputNames[x] + ':')
            if self.linearise[x] == 'True':
                self.manualInputs.append(linearise(float(input("")), self.maxValues[x]))
            else:
                self.manualInputs.append(float(input("")))
        print("")
        self.forwardPass(self.manualInputs, True)

    

#initialises network      
diNet = NeuralNet([6, 10, 10, 10, 3], False, 'diNet')
#Runs test
resultsDict = {0: [1, 0, 0], 1: [0, 1, 0], 2: [0, 0, 1]}
inputList = ['HighBP', 'HighChol', 'BMI', 'PhysActivity', 'Sex', 'Age']
#print(diNet.test('HealthIndicatorsDataset.csv', inputList, 50000, 'Diabetes_012', resultsDict))  
#Runs single forward pass
diNet.manual()

#procedure for training diNet:
#diNet = NeuralNet([6, 10, 10, 10, 3], False, 'diNet')
#resultsDict = {0: [1, 0, 0], 1: [0, 1, 0], 2: [0, 0, 1]}
#inputList = ['HighBP', 'HighChol', 'BMI', 'PhysActivity', 'Sex', 'Age']
#print(diNet.test('HealthIndicatorsDataset.csv', inputList, 50000, 'Diabetes_012', resultsDict))
#diNet.train('HealthIndicatorsDataset.csv', inputList, 50000, 0.01, 0.078, 'Diabetes_012', resultsDict, True, 25)
#print(diNet.test('HealthIndicatorsDataset.csv', inputList, 50000, 'Diabetes_012', resultsDict))
#diNet.saveWeights()

