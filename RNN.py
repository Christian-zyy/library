import torch
import jieba
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim

def build_vocab():
    #文件名称
    file_name='jay.txt'
    #构建去重词典
    unique_word=[]
    #构建所有单词
    all_words=[]
    for line in open(file_name,'r',encoding='utf-8'):
        words=jieba.lcut(line)
        all_words.append(words)
        for word in words:
            if word not in unique_word:
                unique_word.append(word)
    word_count=len(unique_word)
    #构建单词索引映照表
    word_to_index={word:idx for idx,word in enumerate(unique_word)}
    #构建索引表，一维
    corpus_idx=[]
    for words in all_words:
        temp=[]
        for word in words:
            temp.append(word_to_index[word])
        temp.append(word_to_index[' '])
        corpus_idx.extend(temp)
    return unique_word,word_count,word_to_index,corpus_idx

class LyricsDataset(torch.utils.data.Dataset):
    def __init__(self,corpus_idx,num_chars):
        self.corpus_idx=corpus_idx
        #一句歌词长度
        self.num_chars=num_chars
        self.word_count=len(self.corpus_idx)
        #样本数量，滑动窗口
        self.number=self.word_count-self.num_chars-1

    def __len__(self):
        return self.number

    def __getitem__(self, idx):
        #数据张量
        x=self.corpus_idx[idx:idx+self.num_chars]
        y=self.corpus_idx[idx+1:idx+1+self.num_chars]
        return torch.tensor(x),torch.tensor(y)

class TextGenerator(nn.Module):
    def __init__(self,word_count):
        super(TextGenerator,self).__init__()
        #词嵌入层，每个词输出128维向量
        self.ebd=nn.Embedding(word_count,128)
        #RNN层，每个词输出256维向量，为记忆特征
        self.rnn=nn.RNN(128,256,1)
        #输出层，记忆特征转为词表中每个词概率
        self.out=nn.Linear(256,word_count)

    def forward(self,inputs,hidden):
        #词嵌入，输出128维向量
        embed=self.ebd(inputs)
        #RNN层，输出256维向量，还有隐藏层
        output,hidden=self.rnn(embed.transpose(0,1),hidden)
        #输出层，256维向量转为词表中每个词概率
        output=self.out(output.reshape((-1,output.shape[-1])))
        return output,hidden

    def init_hidden(self,bs):
        #隐藏层初始化，第一个数为隐藏层数量，数量越多，思考越深，第二个数为批量大小，跟数据加载器有关，第三个为输出维度
        return torch.zeros(1,bs,256)

def train():
    #构建词典
    unique_words, word_count, word_to_index, corpus_idx = build_vocab()
    #构建数据集
    lyrics=LyricsDataset(corpus_idx,32)
    #构建数据加载器
    model=TextGenerator(word_count)
    #损失函数
    criterion=nn.CrossEntropyLoss()
    #优化器
    optimizer=optim.Adam(model.parameters(),lr=0.01)
    #训练轮数
    epoch=10
    for epoch_idx in range(epoch):
        #数据加载器
        lyrics_dataloader=DataLoader(lyrics,batch_size=1,shuffle=True)
        for x,y in lyrics_dataloader:
            #隐藏层初始化
            hidden=model.init_hidden(bs=1)
            #模型前向传播
            output,hidden=model(x,hidden)
            #y值转换为1维张量，词数*批量大小
            y=torch.transpose(y,0,1).contiguous().view(-1)
            #损失计算
            loss=criterion(output,y)
            #梯度置零
            optimizer.zero_grad()
            #反向传播
            loss.backward()
            #参数优化
            optimizer.step()
    #参数模型保存
    torch.save(model.state_dict(),'lyrics_model.pth')

def predict(start_word,sentence_length):
    #构建词典
    unique_words, word_count, word_to_index, corpus_idx = build_vocab()
    #构建模型
    model=TextGenerator(word_count)
    #加载模型参数
    model.load_state_dict(torch.load('lyrics_model.pth'))
    #隐藏层初始化
    hidden=model.init_hidden(bs=1)
    #词索引
    word_idx=word_to_index[start_word]
    #输出索引表
    generate_sentence=[word_idx]
    for _ in range(sentence_length):
        #模型前向传播
        output,hidden=model(torch.tensor([[word_idx]]),hidden)
        #预测索引值
        word_idx=torch.argmax(output)
        #添加预测结果
        generate_sentence.append(word_idx)
    #输出
    for idx in generate_sentence:
        print(unique_words[idx],end='')

build_vocab()
train()
predict('分手',50)