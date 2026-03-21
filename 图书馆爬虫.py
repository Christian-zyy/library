from urllib.parse import urljoin
import requests
from bs4 import BeautifulSoup
import time
import pymysql


def connection(password,data):
    conn=pymysql.connect(host='localhost',port=3306,user='root',password=password,charset='utf8mb4')
    cur=conn.cursor()
    cur.execute('create database if not exists test')
    conn.select_db('test')
    cur.execute('create table if not exists book(title varchar(225),price varchar(20),rating varchar(20),link varchar(500))')
    for datas in data:
        cur.execute('insert into book values(%s,%s,%s,%s)',(datas[0],datas[1],datas[2],datas[3]))
    conn.commit()
    conn.close()

def get_page(url):
    headers={'User-Agent':'Mozilla/5.0'}
    try:
        response=requests.get(url,headers=headers,timeout=10)
        soup=BeautifulSoup(response.content,"lxml")
        return soup
    except Exception as e:
        print("请求失败")
        return None

def get_data(soup,data):
    books=soup.find_all('article',class_='product_pod')
    for book in books:
        title=book.h3.a['title']
        temp=book.find('div',class_='product_price')
        price=temp.find('p',class_='price_color').text
        rating=book.find('p',class_='star-rating')['class'][1]
        link=book.h3.a['href']
        data.append([title,price,rating,link])


base_url='http://books.toscrape.com/catalogue/page-1.html'
data=[]
flag=True
url=base_url

while flag:
    soup=get_page(url)
    if soup is None:
        break
    get_data(soup,data)
    code=soup.find('li',class_='next')
    if code:
        next_link=code.a['href']
        url=urljoin(url,next_link)
        time.sleep(5)
    else:
        flag=False

password=input('请输入你的密码')
connection(password,data)

