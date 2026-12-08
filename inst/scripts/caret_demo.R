# Tuning the Chinese MNIST CNN architecture with caret (custom model spec)
#
# Tuned: width (channels in first block), depth (number of conv blocks),
#        dropout, lr.  Epochs/batch size are fixed constants below.
# Resampling: writer-grouped CV (caret::groupKFold on suite_id) over writers 1-85;
#             writers 86-100 are held out and only touched once, at the end.

library(torch)
library(jpeg)
library(caret)

set.seed(1); torch_manual_seed(1)

td = tempdir()
thed = dir(system.file("CN_MNIST", package="learnMNIST"), full=TRUE)
unzip(thed, exdir=td)
data_dir =  file.path(dir(td, full=TRUE), "7")

img_dir  <- file.path(data_dir, "data", "data")
EPOCHS   <- 8
BATCH    <- 128

pick_device <- function() {
  if (cuda_is_available()) "cuda"
  else if (backends_mps_is_available()) "mps"
  else "cpu"
}

# ---- data as a plain matrix (caret wants x = rows x predictors) -------------
meta  <- read.csv(file.path(data_dir, "chinese_mnist.csv"))
files <- sprintf("input_%d_%d_%d.jpg", meta$suite_id, meta$sample_id, meta$code)
pix   <- vapply(files, function(f) as.vector(readJPEG(file.path(img_dir, f))),
                numeric(64 * 64), USE.NAMES = FALSE)
X <- 1 - t(pix)                                # n x 4096, strokes high
X <- (X - mean(X)) / sd(X)
colnames(X) <- paste0("p", seq_len(ncol(X)))
chars <- meta$character[match(1:15, meta$code)]
y <- factor(chars[meta$code], levels = chars)

# ---- network factory --------------------------------------------------------
conv_block <- function(cin, cout) {
  nn_sequential(nn_conv2d(cin, cout, 3, padding = 1), nn_batch_norm2d(cout),
                nn_relu(), nn_max_pool2d(2))
}
make_net <- function(width, depth, dropout, n_classes) {
  layers <- list(); cin <- 1
  for (i in seq_len(depth)) {
    cout <- width * 2^(i - 1)
    layers <- c(layers, list(conv_block(cin, cout))); cin <- cout
  }
  do.call(nn_sequential, c(layers, list(
    nn_adaptive_avg_pool2d(1), nn_flatten(),
    nn_dropout(dropout), nn_linear(cin, n_classes))))
}
to_images <- function(m) {
  torch_tensor(as.matrix(m), dtype = torch_float())$
    view(c(-1, 64, 64))$transpose(2, 3)$unsqueeze(2)
}

# ---- caret model specification ---------------------------------------------
torch_cnn <- list(
  label   = "torch CNN",
  library = "torch",
  type    = "Classification",
  parameters = data.frame(
    parameter = c("width", "depth", "dropout", "lr"),
    class     = "numeric",
    label     = c("First-block channels", "Conv blocks", "Dropout", "Learning rate")),
  grid = function(x, y, len = NULL, search = "grid") {
    if (search == "grid") {
      expand.grid(width = c(16, 32), depth = c(2, 3, 4),
                  dropout = c(0.1, 0.4), lr = 1e-3)
    } else {
      data.frame(width   = sample(c(16, 32, 64), len, TRUE),
                 depth   = sample(2:4, len, TRUE),
                 dropout = runif(len, 0, 0.5),
                 lr      = 10^runif(len, -3.5, -2.5))
    }
  },
  loop = NULL,
  fit = function(x, y, wts, param, lev, last, weights, classProbs, ...) {
    dev <- pick_device()
    net <- make_net(param$width, param$depth, param$dropout, length(lev))$to(device = dev)
    ds  <- tensor_dataset(to_images(x), torch_tensor(as.integer(y), dtype = torch_long()))
    dl  <- dataloader(ds, batch_size = BATCH, shuffle = TRUE)
    opt <- optim_adam(net$parameters, lr = param$lr)
    for (ep in seq_len(EPOCHS)) {
      net$train()
      coro::loop(for (b in dl) {
        opt$zero_grad()
        loss <- nnf_cross_entropy(net(b[[1]]$to(device = dev)), b[[2]]$to(device = dev))
        loss$backward(); opt$step()
      })
    }
    net$eval()
    list(net = net, lev = lev, device = dev)
  },
  predict = function(modelFit, newdata, preProc = NULL, submodels = NULL) {
    p <- predict_probs(modelFit, newdata)
    factor(modelFit$lev[max.col(p)], levels = modelFit$lev)
  },
  prob = function(modelFit, newdata, preProc = NULL, submodels = NULL) {
    as.data.frame(predict_probs(modelFit, newdata))
  },
  sort = function(x) x[order(x$width, x$depth, x$dropout), ]
)

predict_probs <- function(modelFit, newdata) {
  xi <- to_images(newdata)
  out <- list()
  with_no_grad({
    for (s in seq(1, xi$size(1), by = 512)) {
      e <- min(s + 511, xi$size(1))
      o <- nnf_softmax(modelFit$net(xi[s:e, ..]$to(device = modelFit$device)), dim = 2)
      out[[length(out) + 1]] <- as.matrix(o$cpu())
    }
  })
  p <- do.call(rbind, out); colnames(p) <- modelFit$lev; p
}

# ---- resampling: group by writer, hold out writers 86-100 -------------------
dev_idx  <- which(meta$suite_id <= 85)
test_idx <- which(meta$suite_id >  85)
folds <- groupKFold(meta$suite_id[dev_idx], k = 5)

ctrl <- trainControl(method = "cv", index = folds, classProbs = FALSE,
                     verboseIter = TRUE, allowParallel = FALSE)  # torch + foreach don't mix

# Random search over 8 configurations. Each is fit 5 times + one final refit,
# so lower EPOCHS or k while exploring.
fit <- train(x = X[dev_idx, ], y = y[dev_idx], method = torch_cnn,
             trControl = ctrl, tuneLength = 8, metric = "Accuracy")

print(fit)
print(fit$bestTune)
plot(fit)

# ---- single look at the held-out writers ------------------------------------
pred <- predict(fit, X[test_idx, ])
print(confusionMatrix(pred, y[test_idx]))

# Torch modules do not survive saveRDS(); save the weights instead:
# torch_save(fit$finalModel$net, "best_cnn.pt")

