# learnMNIST
collaborative package for MNIST data analysis

## Basic arabic numeral identification

Building from digitized numerals, we use PCA and K-means and other exploratory
methods in a collaborative vignette.

![](man/figures/digpca.png)

## "Chinese MNIST"

Version 0.0.3 of this package includes a script `run_chm` that will
unpack the images of a [kaggle project](https://www.kaggle.com/datasets/gpreda/chinese-mnist)
and use torch within R to build a classifier.  We will unpack the data and the script
in class.

`inst/scripts/best_cnn.pt`, a 4-block network tuned with
`inst/scripts/caret_demo.R`, has accuracy 95.1% on the 2250 images from
held-out writers 86-100.

`run_chm` trains a smaller 3-block network, keeps the weights from the epoch
with the lowest validation loss, and prints the confusion matrix for the same
held-out writers.  Result of run_chm:

```
> print(table(truth = factor(labs[truth], levels = labs),
+             pred  = factor(labs[preds], levels = labs)))
     pred
truth  零  一  二  三  四  五  六  七  八  九  十  百  千  万  亿
   零 147   0   0   0   0   0   0   0   0   0   0   0   0   3   0
   一   0 150   0   0   0   0   0   0   0   0   0   0   0   0   0
   二   0  10 138   2   0   0   0   0   0   0   0   0   0   0   0
   三   0   1  18 129   0   0   0   0   0   0   0   0   2   0   0
   四   0   0   0   0 149   0   1   0   0   0   0   0   0   0   0
   五   0   0   0   0   0 147   0   1   0   2   0   0   0   0   0
   六   0   0   0   0   1   0 145   0   1   0   3   0   0   0   0
   七   0   0   0   0   0   0   0 133   0  10   5   0   0   0   2
   八   0   0   0   0   0   0   0   0 146   0   3   1   0   0   0
   九   0   0   0   0   0   0   1   0   0 147   2   0   0   0   0
   十   0   0   0   0   0   0   0   0   0   0 150   0   0   0   0
   百   0   0   0   0   4   5   1   0   2   1   0 132   0   3   2
   千   0   0   0   0   0   0   0   1   0   0  11   0 137   1   0
   万   0   0   0   0   0   0   0   0   0   0   0   0   0 150   0
   亿   0   0   0   0   0   0   0   0   0  13   0   0   0   1 136
```
