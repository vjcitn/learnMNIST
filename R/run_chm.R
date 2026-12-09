#' helper for simple claude-generated script
#' @export
run_chm = function() {
source(dir(system.file("scripts", package="learnMNIST"), patt="chinese_mnist_torch.R$", full=TRUE), echo=TRUE)
}
