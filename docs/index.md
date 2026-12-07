# learnMNIST

collaborative package for MNIST data analysis

## Basic arabic numeral identification

Building from digitized numerals, we use PCA and K-means and other
exploratory methods in a collaborative vignette.

![](reference/figures/digpca.png)

## “Chinese MNIST”

Version 0.0.3 of this package includes a script `run_chm` that will
unpack the images of a [kaggle
project](https://www.kaggle.com/datasets/gpreda/chinese-mnist) and use
torch within R to build a classifier. We will unpack the data and the
script in class.

At the end of the script …

    > print(table(truth = labs[truth], pred = labs[preds]))
         pred
    truth  一  七  万  三  九  二  五  亿  八  六  十  千  四  百  零
       一  37   0   0   1   0 107   0   0   0   0   0   5   0   0   0
       七   0 126   0   0   0   0   0  11   0   0   0  13   0   0   0
       万   0   0 115   0   0   0   0   1   0   0   0  30   0   4   0
       三   0   0   0 147   0   0   0   0   0   1   0   2   0   0   0
       九   0   3   0   0  33   0   0 102   1   0   0   9   2   0   0
       二   0   0   0 146   0   4   0   0   0   0   0   0   0   0   0
       五   0   0   0  27   0   0  99   1   0   0   0   5   0  13   5
       亿   0   0   0   0   0   0   0 146   0   0   0   4   0   0   0
       八   0   0   0   0   0   0   0   1 128  17   0   3   0   1   0
       六   0   0   0   2   0   0   0   0   0 142   0   6   0   0   0
       十   0   0   0   0   0   0   0   0   0   0  19 131   0   0   0
       千   0   0   0   0   0   0   0   0   0   0   0 150   0   0   0
       四   0   0   0   0   0   0   0   4   0   7   0   0 109  29   1
       百   0   0   0   0   0   0   0   2   1   1   0   3   0 143   0
       零   0   0   0   0   0   0   0   0   0   0   0   0   0   0 150
    > str(labs)
     chr [1:15] "零" "一" "二" "三" "四" "五" "六" "七" "八" "九" "十" "百" ...
