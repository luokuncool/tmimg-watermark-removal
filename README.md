## 一个去除商标图样水印的模型
### 安装
``
pip install -r requirements.txt
``
### 运行
```
cat tmimg_watermark_model.tar.gz.aa tmimg_watermark_model.tar.gz.ab > tmimg_watermark_model.tar.gz
tar zxvf tmimg_watermark_model.tar.gz
python app.py
```
效果展示如图
![](example.jpg)

### 训练

数据集准备，数据集结构如下。
```
├── train
│   ├── clean
│   │   └── 10001.jpg
│   └── watermark
│       └── 10001.jpg
└── val
    ├── clean
    │   └── 10001.jpg
    └── watermark
        └── 10001.jpg
```
放到下面目录中train下放置训练集、val放置验证集。   
clean目录放置无水印的图，watermark目录放带水印的图，名字保持一致即可。  

```
python train.py
```
