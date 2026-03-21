import torch
from pyspark.ml.connect.feature import StandardScaler
from torch.utils.data import TensorDataset,DataLoader
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
import numpy as np
from sklearn.preprocessing import StandardScaler

def create_dataset():
    x,y=make_classification(n_samples=2000,n_features=20,n_classes=4,n_informative=15,n_redundant=5,random_state=0)

    x=x.astype(np.float32)
    y=y.astype(np.int64)

    x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=3,stratify=y)

    transfer=StandardScaler()
    x_train=transfer.fit_transform(x_train)
    x_test=transfer.transform(x_test)

    train_dataset=TensorDataset(torch.tensor(x_train,dtype=torch.float32),torch.tensor(y_train,dtype=torch.long))
    test_dataset=TensorDataset(torch.tensor(x_test,dtype=torch.float32),torch.tensor(y_test,dtype=torch.long))

    return train_dataset,test_dataset,x_train.shape[1],len(np.unique(y))

class PhonePriceMode(nn.Module):
    def __init__(self, input_size, output_dim):
        super().__init__()
        self.linear1=nn.Linear(input_size,128)
        self.linear2=nn.Linear(128,256)
        self.output=nn.Linear(256,output_dim)

    def forward(self,x):
        x=torch.relu(self.linear1(x))
        x=torch.relu(self.linear2(x))
        x=self.output(x)
        return x

def train(train_dataset,input_size,output_dim):
    torch.manual_seed(615)

    dataloader=DataLoader(train_dataset,shuffle=True,batch_size=8)
    model = PhonePriceMode(input_size, output_dim)
    criterion=nn.CrossEntropyLoss()
    optimizer=optim.Adam(model.parameters(),lr=1e-3)

    num_epoch=50
    for epoch in range(num_epoch):
        total_loss=0.0
        total_num=0

        for x,y in dataloader:
            prey_y=model(x)
            loss=criterion(prey_y,y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_num+=1
            total_loss+=loss.item()
    torch.save(model.state_dict(),'model.phone.pth')

def test(test_dataset,input_size,output_dim):
    model=PhonePriceMode(input_size,output_dim)
    model.load_state_dict(torch.load('model.phone.pth'))
    
    dataloader=DataLoader(test_dataset,shuffle=False,batch_size=8)
    
    correct=0
    for x,y in dataloader:
        output=model(x)
        y_pred=torch.argmax(output,dim=1)
        correct+=(y_pred==y).sum()   
    print('Acc:%.5f'%(correct.item()/len(test_dataset)))


train_dataset,test_dataset,input_size,output_dim=create_dataset()
train(train_dataset,input_size,output_dim)
test(test_dataset,input_size,output_dim)