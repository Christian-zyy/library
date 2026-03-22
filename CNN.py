import torch
import torch.nn as nn
from torchvision.datasets import CIFAR10
from torchvision.transforms import ToTensor
import torch.optim as optim
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use('Qt5Agg')


BATCH_SIZE=8

def create_dataset():
    train=CIFAR10(root='data',train=True,transform=ToTensor())
    test=CIFAR10(root='data',train=False,transform=ToTensor())
    return train,test

class ImageClassification(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1=nn.Conv2d(3,32,3,1,1)
        self.bn1=nn.BatchNorm2d(32)
        self.conv2=nn.Conv2d(32,64,3,1,1)
        self.bn2=nn.BatchNorm2d(64)
        self.conv3=nn.Conv2d(64,128,3,1,1)
        self.bn3=nn.BatchNorm2d(128)
        self.pool=nn.MaxPool2d(2,2)
        self.dropout=nn.Dropout(0.5)
        self.linear1=nn.Linear(2048,576)
        self.linear2=nn.Linear(576,120)
        self.linear3=nn.Linear(120,84)
        self.out=nn.Linear(84,10)

    def forward(self,x):
        x=self.pool(torch.relu(self.bn1(self.conv1(x))))
        x=self.pool(torch.relu(self.bn2(self.conv2(x))))
        x=self.pool(torch.relu(self.bn3(self.conv3(x))))
        x=x.reshape(x.size(0),-1)
        x=self.dropout(torch.relu(self.linear1(x)))
        x=self.dropout(torch.relu(self.linear2(x)))
        x=self.dropout(torch.relu(self.linear3(x)))
        x=self.out(x)
        return x

def train(model,train_dataset):
    criterion=nn.CrossEntropyLoss()
    optimizer=optim.Adam(model.parameters(),lr=1e-3)
    epoch=10
    #epoch=10,acc=0.74,可适当调整
    for i in range(epoch):
        dataloader=DataLoader(train_dataset,shuffle=True,batch_size=BATCH_SIZE)
        for x,y in dataloader:
            output=model(x)
            loss=criterion(output,y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    torch.save(model.state_dict(),'model/image_classification.pth')

def test(test_dataset):
    dataloader=DataLoader(test_dataset,shuffle=False,batch_size=BATCH_SIZE)
    model=ImageClassification()
    model.load_state_dict(torch.load('model/image_classification.pth'))
    model.eval()

    correct=0
    for x,y in dataloader:
        output=model(x)
        y_pred=torch.argmax(output,dim=1)
        correct+=(y_pred==y).sum()
    print('Acc:%.2f'%(correct/len(test_dataset)))

train_dataset,test_dataset=create_dataset()
train(ImageClassification(),train_dataset)
test(test_dataset)
