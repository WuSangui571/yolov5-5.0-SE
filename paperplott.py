import numpy as np
from matplotlib import pyplot as plt
from sympy import *

plt.rcParams['font.family'] = ['sans-serif']
plt.rcParams['font.sans-serif'] = ['SimHei']

def sigmoid(x):
    return 1/(1+np.exp(-x))
def dsigmoid(x):
    return sigmoid(x)*(1-sigmoid(x))

def swish(x,b):
    return x * (np.exp(b * x) / (np.exp(b * x) + 1)) #sigmoid(bx) * x
def dx_swish(x,b):
    return  np.exp(b*x)/(1+np.exp(b*x)) + x * (b*np.exp(b*x) / ((1+np.exp(b*x))*(1+np.exp(b*x))))#sigmoid(bx)+sigmoid(bx)*b*x

x = np.linspace(-10,10,num=100)
y = x*sigmoid(x)
dy= dsigmoid(x)


# plt.figure(figsize=(10,10))
# plt.plot(x,y,label='Sigmiod',linewidth=2)
# plt.plot(x,dy,label='Sigmoid导数',linewidth=2)
# # plt.xlabel('xvalue', fontsize = 16)
# # plt.ylabel('yvalue', fontsize = 16)
# plt.xticks(fontproperties = 'Times New Roman', size = 20)
# plt.yticks(fontproperties = 'Times New Roman', size = 20)
# plt.legend(prop = {'size':20})
# plt.savefig(r'C:\Users\Dell\Desktop\图片与表格', bbox_inches ='tight',pad_inches = 0,dpi =350)
# plt.close()

g = np.arange(-10, 10, 0.01)
fz = swish(g,b=0.01)
d_fz = dx_swish(g,b=0.01)
fy = swish(g,b=1)
d_fy = dx_swish(g,b=1)
# plt.xlabel('X')
# plt.ylabel('Y')
plt.figure(figsize=(10,10))
plt.plot(g, fz, color='grey',label=r"Swish,$\beta={0}$".format(0.01),linewidth=2)
plt.plot(g, d_fz,color='sienna',label=r"Swish导数,$\beta={0}$".format(0.01),linewidth=2)
plt.plot(g, fy, color='grey',label=r"Swish,$\beta={0}$".format(1),linewidth=2)
plt.plot(g, d_fy, color='sienna',label=r"Swish导数,$\beta={0}$".format(1),linewidth=2)
plt.xticks(fontproperties = 'Times New Roman', size = 20)
plt.yticks(fontproperties = 'Times New Roman', size = 20)
plt.legend(prop = {'size':20})
plt.savefig(r'C:\Users\Dell\Desktop\图片与表格', bbox_inches ='tight',pad_inches = 0,dpi =350)
plt.close()