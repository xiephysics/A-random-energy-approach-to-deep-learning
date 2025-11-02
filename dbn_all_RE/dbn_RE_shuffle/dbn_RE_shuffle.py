'''

Deep Belief Networks Learning and Generate samples of the models.

Ones number : idx_nEpoches(0: no learning, 9: 200 Epoches, 1~8: 2^(n-1))
Tens number : idx_structure
First two digit : Random Seed

'''
#

import sys
import numpy as np
import dbn_functions_RE_shuffle as rbm
from scipy.special import expit
import argparse

parser = argparse.ArgumentParser(description='Python MNIST Example')
parser.add_argument('--idx-structure', type=int, default=1, metavar='N',
                    help='hidden units (default: 1)')
parser.add_argument('--epochs', type=int, default=64, metavar='N',
                    help='number of epochs to train (default: 10)')
parser.add_argument('--seed', type=int, default=0, metavar='S',
                    help='seed (default: 0)')


args = parser.parse_args()


##########################################################
x_train, t_train, x_test, t_test = rbm.loadMNIST()
#rbm.img_merge(x_train*255,'train.png',10,10)
#rbm.img_merge(x_test*255,'test.png',10,10)

for i in range(len(x_train)):
    np.random.shuffle(x_train[i]) 


for j in range(len(x_test)):
    np.random.shuffle(x_test[j]) 

##########################################################
# index=117, nEpoches=64, idx_structure=1

seed = args.seed

if args.idx_structure==1:
    structure = np.array([500, 250, 120, 60, 30, 25, 20, 15, 10, 5])
elif args.idx_structure==2:
    structure = np.array([500, 1000, 500, 250, 120, 60, 30, 25, 20, 15, 10, 5, 3, 2])
else :
    structure = np.array([500, 10])

nLayers = structure.shape[0]


nEpoches = args.epochs

CDtype = 'PCD'
np.random.seed(seed)

##########################################################
Hs = np.zeros(nLayers)
#Hk = np.zeros(nLayers)
Hs_Test = np.zeros(nLayers)
#Hk_Test = np.zeros(nLayers)

##########################################################
data = x_train ##### set the data set as training set
test = x_test  ##### set the validation set as test set
startLayer = 0

print('Starting Data is Loaded')

for layer in range(startLayer, nLayers):
    filename = '%sL%02d'%(CDtype,layer)
    ######## Initialize the Params #######
    nVis = data.shape[1]
    nHid = structure[layer]
    print('layer, nVis, nHid')
    print(layer, nVis, nHid)
    ######### Learning of each RBM #########
    weight, visBias, hidBias = rbm.trainRBM(data, test, nHid, CDtype=CDtype,nEpoches=nEpoches,seed=seed)
    rbm.saveParams('params/params%s.pkl'%(filename),weight,visBias,hidBias)
    ######### update the data for the next layer #########
    data = expit(np.dot(data,weight) + hidBias)
    test = expit(np.dot(test,weight) + hidBias)
    ######### Clustering Analysis with H[s] and H[k] #########
    Hs[layer] = rbm.CalHS(data,'result/traink%s.txt'%(filename))
    Hs_Test[layer] = rbm.CalHS(test,'result/testk%s.txt'%(filename))

print(Hs)
#print(Hk)

filehs = 'result/HStrain%s.txt'%(filename)
np.savetxt(filehs, Hs, fmt = '%1.3f')

filehs = 'result/HStest%s.txt'%(filename)
np.savetxt(filehs, Hs_Test, fmt = '%1.3f')

############## Generation from the random initial conditions #############

#nGeneration = 100
#nCD = 2000

#for layer in range(nLayers):
#    filename = '%04d%sL%02d'%(index,CDtype,layer)
#    params_path = 'params/params%s.pkl'%(filename)
#    weight, visBias, hidBias = rbm.loadParams(params_path)
#    sample = np.random.rand(nGeneration, weight.shape[1])
#    tmpSample = rbm.generation(sample, weight, visBias, hidBias, nCD = nCD)
#    images = rbm.imageReconstruction(tmpSample,index,CDtype,layer)
#    rbm.img_merge(images*255,'images/generatedImages%s.png'%(filename),10,10)






