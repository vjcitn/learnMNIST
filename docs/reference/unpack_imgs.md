# unpack all 15000 images, returning path

unpack all 15000 images, returning path

## Usage

``` r
unpack_imgs(target = tempdir())
```

## Arguments

- target:

  path to folder, defaults to tempdir()

## Value

path to folder with all images

## Examples

``` r
thep = unpack_imgs()
head(thep)
#> [1] "/var/folders/yw/gfhgh7k565v9w83x_k764wbc0000gp/T//RtmpPWlme8/bslib-4f2f41f6f4874b4e61d323398f83acd6/7/data/data"
#> [2] "/var/folders/yw/gfhgh7k565v9w83x_k764wbc0000gp/T//RtmpPWlme8/downlit/7/data/data"                               
#> [3] "/var/folders/yw/gfhgh7k565v9w83x_k764wbc0000gp/T//RtmpPWlme8/versions/7/data/data"                              
lk = dir(thep, full=TRUE)[10000]
lk
#> [1] "/var/folders/yw/gfhgh7k565v9w83x_k764wbc0000gp/T//RtmpPWlme8/versions/7/data/data/input_6_6_4.jpg"
```
