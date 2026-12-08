#' give a vector of paths to images from chinese MNIST
#' @examples
#' ims = demo_images()
#' opar = par(mfrow=c(3,3),mar=c(3,2,2,2))
#' for (i in 1:9) image(t(jpeg::readJPEG(ims[i])[64:1,]))
#' par(opar)
#' @export
demo_images = function() {
  dir(system.file("extdata", package = "learnMNIST"), patt="jpg$", full=TRUE)
}
