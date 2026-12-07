# learnMNIST vignette 1

Today is Dec 2. We are learning a few things at once.

- how to operate with PRs
- how the MNIST data are organized
- how to use various multivariate computations to explore structure

``` r

library(caret)
```

    3/47 packages newly attached/loaded, see sessionInfo() for details.

``` r

library(dslabs)
```

    1/0 packages newly attached/loaded, see sessionInfo() for details.

``` r

if (!exists("allm")) allm = read_mnist()
str(allm)
```

    List of 2
     $ train:List of 2
      ..$ images: int [1:60000, 1:784] 0 0 0 0 0 0 0 0 0 0 ...
      ..$ labels: int [1:60000] 5 0 4 1 9 2 1 3 1 4 ...
     $ test :List of 2
      ..$ images: int [1:10000, 1:784] 0 0 0 0 0 0 0 0 0 0 ...
      ..$ labels: int [1:10000] 7 2 1 0 4 1 4 9 5 9 ...

``` r

library(irlba)
```

    2/0 packages newly attached/loaded, see sessionInfo() for details.

``` r

pca = prcomp_irlba(allm$train$images*1.0, 5)
pairs(pca$x[,1:5], pch=".", col=factor(allm$train$labels))
```

![](learnMNIST_files/figure-html/oldcode-1.png)

``` r

library(cluster)
```

    1/0 packages newly attached/loaded, see sessionInfo() for details.

``` r

cl1 = kmeans(pca$x, 10)
table(cl1$cluster-1, allm$train$labels)
```


           0    1    2    3    4    5    6    7    8    9
      0 2529    0   54   26    3   27   28    7   19    9
      1  388   41  139 1071   24 1359  101   69 2653  128
      2  142    1  162   12 1429   67 1730   98   58  602
      3  122    0 2260   71  117   36 1893   11   83   15
      4   15 6383  270  450  185  765  189  536  461  309
      5 2534    0   67   95    1  271   36   44   42   23
      6   23   31   97  309 1846  374    3 2249  346 2344
      7   22    6   23   43 1774  589    3 3126  202 2414
      8   92   18  624 3889    0 1629   42    1 1546   81
      9   56  262 2262  165  463  304 1893  124  441   24

``` r

mydf = data.frame(y = ifelse(allm$train$labels==4, 1, 0), pca$x)
m1 = glm(y~., data=mydf, family="binomial")
summary(m1)
```


    Call:
    glm(formula = y ~ ., family = "binomial", data = mydf)

    Coefficients:
                 Estimate Std. Error z value Pr(>|z|)
    (Intercept) -4.55e+00   4.88e-02   -93.2   <2e-16 ***
    PC1         -2.56e-03   6.46e-05   -39.6   <2e-16 ***
    PC2          4.91e-03   6.65e-05    73.9   <2e-16 ***
    PC3          1.04e-03   4.56e-05    22.9   <2e-16 ***
    PC4         -3.00e-03   5.49e-05   -54.7   <2e-16 ***
    PC5          1.61e-03   5.37e-05    29.9   <2e-16 ***
    ---
    Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1

    (Dispersion parameter for binomial family taken to be 1)

        Null deviance: 38311  on 59999  degrees of freedom
    Residual deviance: 23856  on 59994  degrees of freedom
    AIC: 23868

    Number of Fisher Scoring iterations: 8

``` r

boxplot(split(predict(m1, type="response"), mydf$y))
```

![](learnMNIST_files/figure-html/oldcode-2.png)

``` r

par(mfrow=c(4,4), mar=c(3,2,2,2))
tail(order(predict(m1, type="response")), 16) -> inds
for (i in 1:16)image(im1 <- matrix(allm$train$images[inds[i],], 28)[,28:1])
```

![](learnMNIST_files/figure-html/olddig-1.png)

## Ethan Chen’s changes (codex?)

### Checking predictions of digit 4

These are the same 16 training images, with their true labels and fitted
probabilities of being a 4.

``` r

saved_par = par(mfrow=c(4,4), mar=c(3,2,2,2))
prob4 = predict(m1, type="response")
for (j in inds) {
  digit = matrix(allm$train$images[j,], 28)[,28:1]
  image(digit, col=gray.colors(256, start=0, end=1), zlim=c(0,255),
        axes=FALSE, asp=1, main=paste("Label:", allm$train$labels[j]))
  mtext(paste("P(4):", round(prob4[j], 3)), side=1, line=1)
}
```

![](learnMNIST_files/figure-html/labeled-digits-1.png)

``` r

par(saved_par)
```

For the threshold comparison, I apply the existing PCA and model to the
test images. A false positive is a non-4 classified as 4; a false
negative is a 4 classified as non-4.

``` r

test_pc = predict(pca, newdata=allm$test$images * 1.0)
test_prob = predict(m1, newdata=as.data.frame(test_pc), type="response")
test_four = allm$test$labels == 4

thresholds = c(0.3, 0.5, 0.7)
comparison = data.frame(threshold=thresholds, false_positives=0, false_negatives=0)

for (j in 1:3) {
  predicted_four = test_prob >= thresholds[j]
  comparison$false_positives[j] = sum(predicted_four & !test_four)
  comparison$false_negatives[j] = sum(!predicted_four & test_four)
}
comparison
```

      threshold false_positives false_negatives
    1       0.3             702             407
    2       0.5             248             680
    3       0.7              48             906

Raising the threshold reduces false positives but misses more 4s.

## From AnquioCai

``` r

#increase pca here 
pca = prcomp_irlba(allm$train$images*1.0, 20)
# Highlight digit 8 in pink and show all other digits in grey
# I do this because I want to seperate one digit from the others and check whether digit 8 has a distinct pattern
colors = ifelse(allm$train$labels == 8, "deeppink", "grey80")
all8 = order(allm$train$labels == 8)
pairs(pca$x[all8, 1:5], pch = ".", col = colors[all8], main = "Pink digit 8 is here")
```

![](learnMNIST_files/figure-html/ericacode-1.png)

## From Monicaa718

The PCs are the predictors in `m1`, so it helps to see what they are.
Each PC is a vector of 784 pixel weights (`pca$rotation`), so it can be
drawn as a 28 x 28 image, the same way as a digit. Ink on a red pixel
raises the PC score and ink on a blue pixel lowers it (the sign of a PC
is arbitrary).

``` r

# pca keeps only a few PCs, so divide by the variance of all 784 pixels,
# not by sum(pca$sdev^2)
pve = pca$sdev^2/pca$totalvar
par(mfrow=c(1,5), mar=c(1,1,2,1))
for (j in 1:5) {
  w = matrix(pca$rotation[,j], 28)[,28:1]
  image(w, zlim=c(-1,1)*max(abs(w)), col=hcl.colors(64, "Blue-Red 3"),
        axes=FALSE, asp=1, main=paste0("PC", j, ": ", round(100*pve[j], 1), "%"))
}
```

![](learnMNIST_files/figure-html/pcimg-1.png)

``` r

# mean PC1 score for each digit
round(tapply(pca$x[,1], allm$train$labels, mean))
```

        0     1     2     3     4     5     6     7     8     9
    -1002   842   -94   -74    59  -108  -171   256     3   152 

PC1 contrasts a ring (the shape of a 0) with a stroke through the centre
(the shape of a 1), and 0 and 1 have the most extreme mean scores on
PC1. Together the first 5 PCs explain 33% of the total pixel variance,
so `m1` uses only part of the information in the images.

## From Qinyu: New Section for my exploration:

``` r

pca = prcomp_irlba(allm$train$images*1.0, 5)  # needed to restore
cl1 = kmeans(pca$x, 10)
show_digit = function(v, main = "")
  image(1:28, 1:28, matrix(v, 28, 28)[, 28:1], col = gray.colors(256, 1, 0),
        axes = FALSE, xlab = "", ylab = "", main = main)
centers = cl1$centers %*% t(pca$rotation) + matrix(pca$center, 10, 784, byrow = TRUE)
par(mfrow = c(1, 10), mar = c(.5, .5, 1.5, .5))
for (j in 1:10) show_digit(centers[j, ], paste0("cl", j - 1))
```

![](learnMNIST_files/figure-html/unnamed-chunk-1-1.png)

``` r

sum(apply(table(cl1$cluster, allm$train$labels), 1, max)) / 60000
```

    [1] 0.4928

## From Isleta

``` r

par(mfrow=c(4,4), mar=c(3,2,2,2))
tail(order(predict(m1, type="response")), 16) -> inds
for (i in 1:16)
  image(im1 <- matrix(allm$train$images[inds[i],], 28)[,28:1])
```

![](learnMNIST_files/figure-html/unnamed-chunk-2-1.png)

I added a visualization of digits that the logistic regression model
incorrectly classifies as digit 4.

``` r

probs = predict(m1, type="response")
wrong = which(allm$train$labels != 4 & probs >= 0.5)
tail(wrong[order(probs[wrong])], 16) -> inds_wrong

par(mfrow=c(4,4), mar=c(3,2,2,2))
for (i in inds_wrong)
  image(matrix(allm$train$images[i,], 28)[,28:1],
        main=paste("Actual:", allm$train$labels[i],
                   "Prob:", round(probs[i], 2)),
        asp=1, axes=FALSE)
```

![](learnMNIST_files/figure-html/unnamed-chunk-3-1.png)

## Here is material from Jialing Yuan

``` r

prob <- predict(m1, type = "response")

boxplot(
  prob ~ allm$train$labels,
  xlab = "Actual digit",
  ylab = "Predicted probability of being 4"
)
```

![](learnMNIST_files/figure-html/lkprobs-1.png)

Digits 6, 7, and 9 tend to receive higher predicted probabilities of
being 4, especially digit 9. This suggests that the model has more
difficulty distinguishing these digits from 4.

``` r

par(mfrow=c(4,4), mar=c(0.5,0.5,0.5,0.5))

tail(order(predict(m1, type="response")), 16) -> inds

for (i in 1:16)
  image(matrix(allm$train$images[inds[i],], 28)[,28:1],
        col=gray.colors(256),
        axes=FALSE,
        asp=1)
```

![](learnMNIST_files/figure-html/dig-1.png)

``` r

par(mfrow=c(1,1))
```

PCA with 20 principal components

``` r

pca20 = prcomp_irlba(allm$train$images * 1.0, 20)
cl20 = kmeans(pca20$x, 10)
table(cl20$cluster-1, allm$train$labels)
```


           0    1    2    3    4    5    6    7    8    9
      0  219    8  369 3856    0 1765   29    3 1273   87
      1   18   12   53  178 1577  321    3 2362  197 2481
      2   37    9 4140  199   22   14  129   39   50    9
      3   38    5   60   38 1527  383    1 2714  266 1647
      4   90    1  220   67 2261  192  484  679  139 1435
      5  530    6  140 1185    8 1711  122    2 3135   36
      6 4709    0   61   31    4   70   71   11   28   27
      7    3 3724  366  426  109  161  292  235  334  144
      8  251   11  182   66  125  149 4606    4   57    7
      9   28 2966  367   85  209  655  181  216  372   76

``` r

mydf20 = data.frame(
  y = ifelse(allm$train$labels == 4, 1, 0),
  pca20$x
)

m20 = glm(y~., data=mydf20, family="binomial")
summary(m20)
```


    Call:
    glm(formula = y ~ ., family = "binomial", data = mydf20)

    Coefficients:
                 Estimate Std. Error z value Pr(>|z|)
    (Intercept) -7.11e+00   9.37e-02  -75.91  < 2e-16 ***
    PC1          3.71e-03   1.08e-04   34.36  < 2e-16 ***
    PC2         -5.84e-03   1.08e-04  -54.10  < 2e-16 ***
    PC3          2.99e-04   7.16e-05    4.17  3.1e-05 ***
    PC4         -2.69e-03   8.80e-05  -30.52  < 2e-16 ***
    PC5         -1.80e-03   9.63e-05  -18.74  < 2e-16 ***
    PC6          1.59e-03   9.81e-05   16.22  < 2e-16 ***
    PC7          8.18e-03   1.37e-04   59.76  < 2e-16 ***
    PC8         -8.66e-06   1.13e-04   -0.08    0.939
    PC9         -5.23e-04   9.23e-05   -5.66  1.5e-08 ***
    PC10         3.64e-03   1.00e-04   36.31  < 2e-16 ***
    PC11         1.78e-03   1.15e-04   15.41  < 2e-16 ***
    PC12         3.50e-03   1.16e-04   30.08  < 2e-16 ***
    PC13        -1.38e-03   1.11e-04  -12.38  < 2e-16 ***
    PC14        -9.59e-04   1.37e-04   -7.01  2.4e-12 ***
    PC15        -2.55e-04   1.46e-04   -1.75    0.081 .
    PC16         1.83e-03   1.34e-04   13.70  < 2e-16 ***
    PC17        -5.43e-03   1.67e-04  -32.47  < 2e-16 ***
    PC18        -2.16e-03   1.60e-04  -13.50  < 2e-16 ***
    PC19        -7.29e-04   1.46e-04   -5.01  5.5e-07 ***
    PC20         3.49e-03   1.49e-04   23.34  < 2e-16 ***
    ---
    Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1

    (Dispersion parameter for binomial family taken to be 1)

        Null deviance: 38311  on 59999  degrees of freedom
    Residual deviance: 10606  on 59979  degrees of freedom
    AIC: 10648

    Number of Fisher Scoring iterations: 9

Compare predicted probabilities (5 PCs vs. 20 PCs)

``` r

par(mfrow=c(1,2))

boxplot(split(predict(m1, type="response"), mydf$y),
        main="5 PCs", ylim=c(0,1))

boxplot(split(predict(m20, type="response"), mydf20$y),
        main="20 PCs", ylim=c(0,1))
```

![](learnMNIST_files/figure-html/unnamed-chunk-5-1.png)

``` r

par(mfrow=c(1,1))
```

``` r

par(mfrow=c(4,4), mar=c(0.5,0.5,0.5,0.5))

inds20 = tail(order(predict(m20, type="response")), 16)

for (i in 1:16)
  image(matrix(allm$train$images[inds20[i],], 28)[,28:1],
        col=gray.colors(256),
        axes=FALSE,
        asp=1)
```

![](learnMNIST_files/figure-html/unnamed-chunk-6-1.png)

``` r

par(mfrow=c(1,1))
```

## From Yi Wang

``` r

test5 = predict(pca, newdata=allm$test$images * 1.0)
test20 = predict(pca20, newdata=allm$test$images * 1.0)

test_y = ifelse(allm$test$labels == 4, 1, 0)

pred5 = predict(m1, newdata=as.data.frame(test5),
                type="response")

pred20 = predict(m20, newdata=as.data.frame(test20),
                 type="response")

mean((pred5 > 0.5) == test_y)
```

    [1] 0.8638

``` r

mean((pred20 > 0.5) == test_y)
```

    [1] 0.9669

In conclusion, the model with 20 PCs shows a clearer separation between
digit 4 and other digits than the model with 5 PCs. The test accuracy
also increases from 90.72% to 96.69%, suggesting that retaining more
principal components helps the model better distinguish digit 4 and
generalize to unseen data.

Explore misclassified digits

``` r

probs = predict(m20, type="response")
non4 = which(mydf20$y == 0)
inds_wrong = tail(non4[order(probs[non4])], 16)

par(mfrow=c(4,4), mar=c(1,1,2,1))

for (i in 1:16)
  image(matrix(allm$train$images[inds_wrong[i],], 28)[,28:1],
        col=gray.colors(256),
        axes=FALSE,
        asp=1,
        main=allm$train$labels[inds_wrong[i]])
```

![](learnMNIST_files/figure-html/unnamed-chunk-8-1.png)

``` r

par(mfrow=c(1,1))
```

## PR From Lynn Bi

``` r

# look at how the number of PCs (k) affect the Rand Index and AUC

ks = c(2, 5, 10, 20, 30, 50)
res = data.frame(k = ks, ARI = NA, AUC = NA)

pca = prcomp_irlba(allm$train$images*1.0, max(ks))

for (j in seq_along(ks)) {
  pcs = pca$x[, 1:ks[j], drop=FALSE]

  set.seed(1234)
  cl = kmeans(pcs, 10, nstart=10, iter.max=50)
  res$ARI[j] = mclust::adjustedRandIndex(cl$cluster, allm$train$labels)

  mydf = data.frame(y = ifelse(allm$train$labels==4, 1, 0), pcs)
  m = glm(y~., data=mydf, family="binomial")
  p = predict(m, type="response")
  # AUC: rank-based (Mann-Whitney) formula (note this code was suggested by GPTLuna)
  r = rank(p); n1 = sum(mydf$y==1); n0 = sum(mydf$y==0)
  res$AUC[j] = (sum(r[mydf$y==1]) - n1*(n1+1)/2) / (n1*n0)
}
```

    Warning: Quick-TRANSfer stage steps exceeded maximum (= 3000000)
    Warning: Quick-TRANSfer stage steps exceeded maximum (= 3000000)
    Warning: Quick-TRANSfer stage steps exceeded maximum (= 3000000)
    Warning: Quick-TRANSfer stage steps exceeded maximum (= 3000000)

    Warning: glm.fit: fitted probabilities numerically 0 or 1 occurred

``` r

res
```

       k    ARI    AUC
    1  2 0.2298 0.8628
    2  5 0.2998 0.9148
    3 10 0.3360 0.9663
    4 20 0.3540 0.9828
    5 30 0.3585 0.9875
    6 50 0.3604 0.9892

``` r

par(mfrow=c(1,2))
plot(res$k, res$ARI, type="b", xlab="# PCs (k)", ylab="Adjusted Rand Index")
plot(res$k, res$AUC, type="b", xlab="# PCs (k)", ylab="AUC")
```

![](learnMNIST_files/figure-html/newinds-1.png)

``` r

par(mfrow=c(1,1))
```

## Visualizing the average image of each digit - AiiiiDannnn

``` r

par(mfrow=c(2,5), mar=c(1,1,2,1))

for (d in 0:9) {
  avg = colMeans(allm$train$images[allm$train$labels == d,])
  image(matrix(avg, 28)[,28:1],
        main=d, col=gray.colors(256),
        axes=FALSE, asp=1, zlim=c(0,255))
}
```

![](learnMNIST_files/figure-html/average-digits-1.png)

``` r

par(mfrow=c(1,1))
```

## Here is material from Leo’s PR

``` r

#library(caret) - a number of steps are not necessary
#library(dslabs)
if (!exists("allm")) allm = read_mnist()
#str(allm)
#library(irlba)
#pca = prcomp_irlba(allm$train$images*1.0, 5)
#pairs(pca$x[,1:5], pch=".", col=factor(allm$train$labels))
pca1 = prcomp_irlba(allm$train$images*1.0, 10)
plot(pca)
```

![](learnMNIST_files/figure-html/chk2-1.png)

``` r

plot(pca1)  # shows variance captured is substantial
```

![](learnMNIST_files/figure-html/chk2-2.png)

``` r

#library(cluster) - do not repeat
#cl1 = kmeans(pca$x, 10)
#table(cl1$cluster-1, allm$train$labels)

#mydf = data.frame(y = ifelse(allm$train$labels==4, 1, 0), pca$x)
mydf1 = data.frame(y = ifelse(allm$train$labels==4, 1, 0), pca1$x)
#m1 = glm(y~., data=mydf, family="binomial")
m2 = glm(y~., data=mydf1, family="binomial")
#summary(m1)
summary(m2)
```


    Call:
    glm(formula = y ~ ., family = "binomial", data = mydf1)

    Coefficients:
                 Estimate Std. Error z value Pr(>|z|)
    (Intercept) -5.95e+00   7.04e-02  -84.52  < 2e-16 ***
    PC1         -2.64e-03   8.27e-05  -31.91  < 2e-16 ***
    PC2         -5.58e-03   8.52e-05  -65.55  < 2e-16 ***
    PC3         -9.49e-04   6.21e-05  -15.28  < 2e-16 ***
    PC4         -2.74e-03   6.99e-05  -39.12  < 2e-16 ***
    PC5          1.86e-03   7.64e-05   24.35  < 2e-16 ***
    PC6         -1.06e-03   6.92e-05  -15.40  < 2e-16 ***
    PC7          6.37e-03   1.01e-04   62.79  < 2e-16 ***
    PC8          2.71e-04   9.27e-05    2.92   0.0035 **
    PC9         -5.90e-04   7.87e-05   -7.50  6.4e-14 ***
    PC10        -2.99e-03   8.15e-05  -36.68  < 2e-16 ***
    ---
    Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1

    (Dispersion parameter for binomial family taken to be 1)

        Null deviance: 38311  on 59999  degrees of freedom
    Residual deviance: 14879  on 59989  degrees of freedom
    AIC: 14901

    Number of Fisher Scoring iterations: 8

``` r

boxplot(split(predict(m1, type="response"), mydf$y))  # can a more concise comparison be made?
```

![](learnMNIST_files/figure-html/chk2-3.png)

``` r

boxplot(split(predict(m2, type="response"), mydf1$y))
```

![](learnMNIST_files/figure-html/chk2-4.png)

``` r

par(mfrow=c(4,4), mar=c(3,2,2,2))
tail(order(predict(m1, type="response")), 16) -> inds
tail(order(predict(m2, type="response")), 16) -> inds1
for (i in 1:16)image(im2 <- matrix(allm$train$images[inds[i],], 28)[,28:1])
```

![](learnMNIST_files/figure-html/chk2-5.png)

``` r

for (i in 1:16)image(im2 <- matrix(allm$train$images[inds1[i],], 28)[,28:1]) # nice!
```

![](learnMNIST_files/figure-html/chk2-6.png)

## Here is material from Kaijie Zhang

``` r

# rebuild one image of each digit from its first k PCs, to see how much of the image k PCs keep
ks = c(2, 5, 10, 20, 50)
pcaR = prcomp_irlba(allm$train$images*1.0, max(ks))   # own PCA object, so other sections are not affected
ex = sapply(0:9, function(d) which(allm$train$labels == d)[1])   # first image of each digit
recon = function(i, k)   # image = center + rotation[, 1:k] %*% scores[1:k], clipped to 0-255
  pmin(pmax(pcaR$center + pcaR$rotation[, 1:k, drop=FALSE] %*% pcaR$x[i, 1:k], 0), 255)

par(mfrow=c(length(ks)+1, 10), mar=c(0.2,0.2,0.2,0.2), oma=c(0,4,0,0))
for (r in 0:length(ks)) for (i in ex) {
  img = if (r == 0) allm$train$images[i,] else recon(i, ks[r])
  image(matrix(img, 28)[,28:1], col=gray.colors(256), axes=FALSE, asp=1, zlim=c(0,255))
  if (i == ex[1]) mtext(if (r == 0) "orig" else paste0("k=", ks[r]), side=2, line=1, las=1)
}
```

![](learnMNIST_files/figure-html/pcrecon-1.png)

``` r

par(mfrow=c(1,1))
round(100*cumsum(pcaR$sdev^2)[ks]/pcaR$totalvar, 1)   # % of pixel variance kept by k PCs
```

    [1] 16.8 33.2 48.8 64.4 82.5

With k = 5 (the number used by `m1`) only about a third of the pixel
variance is kept, and the 4 is rebuilt as a blurry loop that looks like
a 9. By k = 20 most digits are readable, and by k = 50 the
reconstructions are close to the originals. \# Effect of the Number of
Clusters - Yizhi Zhang \#In the original code, we used 10 clusters
because there are 10 different digits in the MNIST dataset. However, I
want to see how changing the number of clusters affects the clustering
results. I will compare 5, 10, 15, and 20 clusters using the first 5
PCs.

``` r

x <- pca$x[, 1:5]
y <- allm$train$labels

set.seed(260)
cl5 <- kmeans(x, 5, nstart = 10, iter.max = 50)
```

    Warning: Quick-TRANSfer stage steps exceeded maximum (= 3000000)

``` r

cl10 <- kmeans(x, 10, nstart = 10, iter.max = 50)
```

    Warning: Quick-TRANSfer stage steps exceeded maximum (= 3000000)
    Warning: Quick-TRANSfer stage steps exceeded maximum (= 3000000)

``` r

cl15 <- kmeans(x, 15, nstart = 10, iter.max = 50)
```

    Warning: Quick-TRANSfer stage steps exceeded maximum (= 3000000)

``` r

cl20 <- kmeans(x, 20, nstart = 10, iter.max = 50)
```

    Warning: Quick-TRANSfer stage steps exceeded maximum (= 3000000)
    Warning: Quick-TRANSfer stage steps exceeded maximum (= 3000000)

``` r

library(mclust)
```

    1/0 packages newly attached/loaded, see sessionInfo() for details.

``` r

a5 <- adjustedRandIndex(cl5$cluster, y)
a10 <- adjustedRandIndex(cl10$cluster, y)
a15 <- adjustedRandIndex(cl15$cluster, y)
a20 <- adjustedRandIndex(cl20$cluster, y)

k <- c(5, 10, 15, 20)
ari <- c(a5, a10, a15, a20)
data.frame(k, ari)
```

       k    ari
    1  5 0.3108
    2 10 0.2996
    3 15 0.3066
    4 20 0.2441

``` r

par(mfrow = c(1,1))
plot(k, ari, type = "b",
     xlab = "Number of Clusters", ylab = "Adjusted Rand Index")
```

![](learnMNIST_files/figure-html/unnamed-chunk-9-1.png)
