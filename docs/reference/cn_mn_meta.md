# metadata about 15000 CN MNIST images

metadata about 15000 CN MNIST images

## Usage

``` r
data(cn_mn_meta)
```

## Format

data.frame

## Examples

``` r
data(cn_mn_meta)
head(cn_mn_meta)
#>   suite_id sample_id code value character
#> 1        1         1   10     9        九
#> 2        1        10   10     9        九
#> 3        1         2   10     9        九
#> 4        1         3   10     9        九
#> 5        1         4   10     9        九
#> 6        1         5   10     9        九
tags = paste(cn_mn_meta[,1], cn_mn_meta[,2], cn_mn_meta[,3], sep="_")
ind = which(tags == "1_1_15")
cn_mn_meta[ind,]
#>      suite_id sample_id code     value character
#> 5001        1         1   15 100000000        亿
jpg = grep("1_1_15", dir(system.file("extdata", 
     package="learnMNIST"), full=TRUE), value=TRUE)
image(t(readJPEG(jpg)[64:1,]))
```
