#' unpack all 15000 images, returning path
#' @description Each call unzips into a new, uniquely named subfolder of
#' `target`, so existing content of `target` cannot affect the returned path.
#' @param target path to folder, defaults to tempdir()
#' @return path to folder with all images; the metadata file
#' chinese_mnist.csv is two levels above it
#' @examples
#' thep = unpack_imgs()
#' head(thep)
#' lk = dir(thep, full=TRUE)[10000]
#' lk
#' @export
unpack_imgs = function(target = tempdir()) {
  stopifnot(dir.exists(target))
  td = file.path(target, uuid::UUIDgenerate())
  stopifnot(dir.create(td))
  zipfile = system.file("CN_MNIST", "cmkag.zip", package = "learnMNIST",
      mustWork = TRUE)
  unzip(zipfile, exdir = td)
  file.path(td, "versions", "7", "data", "data")
}
