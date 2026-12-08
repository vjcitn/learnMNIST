#' metadata about 15000 CN MNIST images
#' @docType data
#' @format data.frame
#' @examples
#' data(cn_mn_meta)
#' head(cn_mn_meta)
#' tags = paste(cn_mn_meta[,1], cn_mn_meta[,2], cn_mn_meta[,3], sep="_")
#' ind = which(tags == "1_1_15")
#' cn_mn_meta[ind,]
#' jpg = grep("1_1_15", dir(system.file("extdata", 
#'      package="learnMNIST"), full=TRUE), value=TRUE)
#' image(t(readJPEG(jpg)[64:1,]))
"cn_mn_meta"
