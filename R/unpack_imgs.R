#' unpack all 15000 images, returning path
#' @param target path to folder, defaults to tempdir()
#' @return path to folder with all images
#' @examples
#' thep = unpack_imgs()
#' head(thep)
#' lk = dir(thep, full=TRUE)[10000]
#' lk
#' @export
unpack_imgs = function(target = tempdir() ) {
 stopifnot(dir.exists(target))
 td = target
 thed = dir(system.file("CN_MNIST", package="learnMNIST"), full=TRUE)
 unzip(thed, exdir=td)
 data_dir =  file.path(dir(td, full=TRUE), "7")
 file.path(data_dir, "data", "data")
}
