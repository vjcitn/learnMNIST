# Baseline CNN for Chinese MNIST (Kaggle: gokhang/chinese-mnist) using R torch
#
# Expected layout after unzipping the Kaggle download:
#   <data_dir>/chinese_mnist.csv          (suite_id, sample_id, code, value, character)
#   <data_dir>/data/data/input_<suite>_<sample>_<code>.jpg   (64x64 grayscale)
#
# install.packages(c("torch", "jpeg")); torch::install_torch()

library(torch)
library(jpeg)

set.seed(1); torch_manual_seed(1)

img_dir  <- learnMNIST::unpack_imgs()
data_dir <- dirname(dirname(img_dir))
epochs   <- 15
batch_sz <- 64

# ---- metadata and split ----------------------------------------------------
meta <- read.csv(file.path(data_dir, "chinese_mnist.csv"))
# suite_id identifies the writer (100 writers). Split by writer so the test
# set contains handwriting the model has never seen.
split <- ifelse(meta$suite_id <= 70, "train",
         ifelse(meta$suite_id <= 85, "valid", "test"))

# ---- load images into one tensor -------------------------------------------
files <- sprintf("input_%d_%d_%d.jpg", meta$suite_id, meta$sample_id, meta$code)
pix <- vapply(files, function(f) as.vector(readJPEG(file.path(img_dir, f))),
              numeric(64 * 64), USE.NAMES = FALSE)           # 4096 x n

x <- torch_tensor(t(pix), dtype = torch_float())$view(c(-1, 64, 64))
x <- x$transpose(2, 3)$unsqueeze(2)                          # n x 1 x 64 x 64
x <- 1 - x                                                   # strokes -> high values
x <- (x - x$mean()) / x$std()
y <- torch_tensor(meta$code, dtype = torch_long())           # 1..15 (R torch is 1-based)

# keep the channel dim by indexing with drop = FALSE
subset_ds <- function(s) {
  idx <- which(split == s)
  tensor_dataset(x[idx, .., drop = FALSE], y[idx])
}
train_dl <- dataloader(subset_ds("train"), batch_size = batch_sz, shuffle = TRUE)
valid_dl <- dataloader(subset_ds("valid"), batch_size = 256)
test_dl  <- dataloader(subset_ds("test"),  batch_size = 256)

# ---- model -----------------------------------------------------------------
conv_block <- function(cin, cout) {
  nn_sequential(
    nn_conv2d(cin, cout, 3, padding = 1),
    nn_batch_norm2d(cout),
    nn_relu(),
    nn_max_pool2d(2)
  )
}

Net <- nn_module(
  initialize = function(n_classes = 15) {
    self$features <- nn_sequential(
      conv_block(1, 32), conv_block(32, 64), conv_block(64, 128),
      nn_adaptive_avg_pool2d(1)
    )
    self$classifier <- nn_sequential(
      nn_flatten(), nn_dropout(0.3), nn_linear(128, n_classes)
    )
  },
  forward = function(x) self$classifier(self$features(x))
)


device <- if (cuda_is_available()) {
  "cuda"
} else if (backends_mps_is_available()) {
  "mps"
} else {
  "cpu"
}

cat("Using device:", device, "\n")
net <- Net()$to(device = device)
opt <- optim_adam(net$parameters, lr = 1e-3)

# ---- evaluation helper -----------------------------------------------------
evaluate <- function(dl) {
  net$eval()  # enter evaluation mode
  correct <- 0; total <- 0; loss_sum <- 0
  with_no_grad({
    coro::loop(for (b in dl) {
      xb <- b[[1]]$to(device = device); yb <- b[[2]]$to(device = device)
      out <- net(xb)
      loss_sum <- loss_sum + nnf_cross_entropy(out, yb, reduction = "sum")$item()
      correct  <- correct + (out$argmax(dim = 2) == yb)$sum()$item()
      total    <- total + yb$size(1)
    })
  })
  c(loss = loss_sum / total, acc = correct / total)
}

# ---- training loop ---------------------------------------------------------
# keep the weights from the epoch with the lowest validation loss
valid_loss <- numeric(epochs)
for (ep in seq_len(epochs)) {
  net$train()   # enter training mode
  coro::loop(for (b in train_dl) {
    xb <- b[[1]]$to(device = device); yb <- b[[2]]$to(device = device)
    opt$zero_grad()
    loss <- nnf_cross_entropy(net(xb), yb)
    loss$backward()
    opt$step()
  })
  v <- evaluate(valid_dl)
  valid_loss[ep] <- v["loss"]
  if (which.min(valid_loss[seq_len(ep)]) == ep)
    best_state <- lapply(net$state_dict(), function(p) p$detach()$clone())
  cat(sprintf("epoch %2d  valid loss %.4f  valid acc %.4f\n", ep, v["loss"], v["acc"]))
}
net$load_state_dict(best_state)
cat(sprintf("Using weights from epoch %d\n", which.min(valid_loss)))

t <- evaluate(test_dl)
cat(sprintf("\nTest accuracy (held-out writers): %.4f\n", t["acc"]))

# ---- confusion matrix on the test set --------------------------------------
net$eval()
truth <- meta$code[split == "test"]   # test_dl is not shuffled
preds <- integer(length(truth))
last <- 0
with_no_grad({
  coro::loop(for (b in test_dl) {
    out <- net(b[[1]]$to(device = device))
    p <- as.integer(out$argmax(dim = 2)$cpu())
    preds[last + seq_along(p)] <- p
    last <- last + length(p)
  })
})
labs <- meta$character[match(1:15, meta$code)]
print(table(truth = factor(labs[truth], levels = labs),
            pred  = factor(labs[preds], levels = labs)))
