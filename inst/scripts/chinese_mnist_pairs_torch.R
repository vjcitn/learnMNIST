# CNN for two-character Chinese numerals (64 x 128 images) using R torch
#
# Companion to chinese_mnist_torch.R. Training images come from
# learnMNIST::write_train_pairs() (writers 1-70, align = "center"):
#   <train_dir>/pairs.csv
#   <train_dir>/input_<suite>_<sample>_<code>.jpg     (64 x 128 grayscale)
# Validation pairs (writers 71-85, no reuse of drawings) are built here, once
# with align = "center" like training and once with align = "none".
#
# Two choices of output, after the same convolutional layers:
#   outputs = "two"   : left and right characters separately (15 classes each);
#                       a numeral is scored as log P(left = a) + log P(right = b),
#                       over the 60 numerals in numeral_pairs()
#   outputs = "sixty" : one output per numeral, trained on the numeral alone;
#                       nothing tells the network the image holds two characters
# and two choices of pooling after the last block:
#   pooling = "rows"   : average over rows only, keeping 8 column positions
#   pooling = "global" : average over the whole image, as for single characters;
#                        tests whether the network can still tell 十二 from 二十
# Composed pairs always sit in the middle of the image, so each character's
# position is a cue to its side. shift = TRUE moves every training pair
# sideways to a random place where it fits, new each epoch, to remove that cue.
#
# install.packages(c("torch", "jpeg")); torch::install_torch()

library(torch)
library(jpeg)
library(learnMNIST)

set.seed(1); torch_manual_seed(1)

outputs   <- "two"    # or "sixty"
pooling   <- "rows"   # or "global"
shift     <- FALSE    # or TRUE: random horizontal placement of training pairs
train_dir <- path.expand("~/HSPH_2026/pairs_train")
weights   <- path.expand(sprintf("~/HSPH_2026/pair_cnn_%s_%s%s.pt", outputs, pooling,
                                   if (shift) "_shift" else ""))
epochs    <- 15
batch_sz  <- 64
run_test  <- FALSE   # test writers 86-100: leave FALSE while making design choices

img_dir <- unpack_imgs()
if (!dir.exists(train_dir))
  write_train_pairs(img_dir, train_dir, n_per_pair = 500, seed = 1)

# ---- pair tables -------------------------------------------------------------
# validation and test allow at most 7 pairs per numeral without reusing drawings;
# the same seed gives the same pairs for both alignments
aligns <- c("center", "none")
eval_dirs <- setNames(character(length(aligns)), paste0("valid_", aligns))
for (k in seq_along(aligns)) {
  eval_dirs[k] <- tempfile(paste0("valid_", aligns[k], "_"))
  set.seed(2)
  write_pairs(sample_pairs("valid", n_per_pair = 7), img_dir, eval_dirs[k],
              align = aligns[k])
}
read_tab <- function(d) read.csv(file.path(d, "pairs.csv"), fileEncoding = "UTF-8")

# move a pair sideways to a random place where all its ink fits. Ink is near 1
# in the files; JPEG noise in blank columns stays below 0.1
place_randomly <- function(img) {
  ink <- which(apply(img, 2, max) > 0.15)
  cols <- ink[1]:ink[length(ink)]
  lo <- 1 - ink[1]
  hi <- ncol(img) - ink[length(ink)]
  s <- lo + sample.int(hi - lo + 1, 1) - 1
  out <- matrix(0, nrow(img), ncol(img))
  out[, cols + s] <- img[, cols]
  out
}

# third validation set: the centred pairs, each moved once to a random place.
# The split_col column of its pairs.csv no longer matches the images.
eval_dirs <- c(eval_dirs, valid_shift = tempfile("valid_shift_"))
dir.create(eval_dirs["valid_shift"])
set.seed(4)
for (f in read_tab(eval_dirs["valid_center"])$file)
  writeJPEG(place_randomly(readJPEG(file.path(eval_dirs["valid_center"], f))),
            file.path(eval_dirs["valid_shift"], f), quality = 0.95)
invisible(file.copy(file.path(eval_dirs["valid_center"], "pairs.csv"),
                    eval_dirs["valid_shift"]))
# validation set for choosing the best epoch: the one like the training data
select_on <- if (shift) "valid_shift" else "valid_center"

numerals <- numeral_pairs()

# ---- images are read from disk one batch at a time -----------------------------
# 30,000 images of 64 x 128 would take about 2 GB in R if loaded at once.
# Ink is near 1 in the files; 1 - x makes strokes low values and the background
# high, as in chinese_mnist_torch.R. Standardise with training mean and sd.
read_batch <- function(files, move = FALSE) {
  first <- readJPEG(files[1])
  arr <- array(0, c(length(files), dim(first)))
  for (k in seq_along(files)) {
    img <- readJPEG(files[k])
    arr[k, , ] <- if (move) place_randomly(img) else img
  }
  1 - torch_tensor(arr, dtype = torch_float())$unsqueeze(2)    # n x 1 x 64 x 128
}

train_tab <- read_tab(train_dir)
x0  <- read_batch(file.path(train_dir, sample(train_tab$file, 1000)))
mu  <- x0$mean()$item()
sdv <- x0$std()$item()

pair_ds <- dataset(
  initialize = function(dir, move = FALSE) {
    self$move <- move
    tab <- read_tab(dir)
    self$files <- file.path(dir, tab$file)
    self$yl <- tab$code_left
    self$yr <- tab$code_right
    self$yn <- tab$code
  },
  .getbatch = function(i) {
    list(x  = (read_batch(self$files[i], self$move) - mu) / sdv,
         yl = torch_tensor(self$yl[i], dtype = torch_long()),
         yr = torch_tensor(self$yr[i], dtype = torch_long()),
         yn = torch_tensor(self$yn[i], dtype = torch_long()))
  },
  .length = function() length(self$files)
)

train_dl <- dataloader(pair_ds(train_dir, move = shift), batch_size = batch_sz, shuffle = TRUE)
valid_dl <- lapply(eval_dirs, function(d) dataloader(pair_ds(d), batch_size = 256))

# ---- model -------------------------------------------------------------------
conv_block <- function(cin, cout) {
  nn_sequential(
    nn_conv2d(cin, cout, 3, padding = 1),
    nn_batch_norm2d(cout),
    nn_relu(),
    nn_max_pool2d(2)
  )
}

# 1 x 64 x 128 -> 4 blocks -> 256 x 4 x 8, then
#   "rows":   average over rows -> 256 x 1 x 8, keeps left-to-right position
#   "global": average over everything -> 256 x 1 x 1
PairNet <- nn_module(
  initialize = function(outputs = c("two", "sixty"), pooling = c("rows", "global")) {
    self$outputs <- match.arg(outputs)
    pooling <- match.arg(pooling)
    n_cols <- if (pooling == "rows") 8L else 1L
    self$features <- nn_sequential(
      conv_block(1, 32), conv_block(32, 64), conv_block(64, 128),
      conv_block(128, 256),
      nn_adaptive_avg_pool2d(c(1L, n_cols)),
      nn_flatten(), nn_dropout(0.3)
    )
    if (self$outputs == "two") {
      self$left  <- nn_linear(256 * n_cols, 15)
      self$right <- nn_linear(256 * n_cols, 15)
    } else {
      self$numeral <- nn_linear(256 * n_cols, nrow(numerals))
    }
  },
  forward = function(x) {
    h <- self$features(x)
    if (self$outputs == "two") list(left = self$left(h), right = self$right(h))
    else list(numeral = self$numeral(h))
  }
)

device <- if (cuda_is_available()) {
  "cuda"
} else if (backends_mps_is_available()) {
  "mps"
} else {
  "cpu"
}

cat("Using device:", device, " outputs:", outputs, " pooling:", pooling,
    " shift:", shift, "\n")
net <- PairNet(outputs, pooling)$to(device = device)
opt <- optim_adam(net$parameters, lr = 1e-3)

# b is a batch from pair_ds; the losses of the two output choices are on
# different scales, so compare the choices by accuracy, not loss
pair_loss <- function(out, b, reduction = "mean") {
  on <- function(y) y$to(device = device)
  if (outputs == "two")
    nnf_cross_entropy(out$left, on(b$yl), reduction = reduction) +
      nnf_cross_entropy(out$right, on(b$yr), reduction = reduction)
  else nnf_cross_entropy(out$numeral, on(b$yn), reduction = reduction)
}

# n x 60 matrix of log-probabilities of the numerals
numeral_scores <- function(out) {
  if (outputs == "sixty") return(nnf_log_softmax(out$numeral, dim = 2))
  nnf_log_softmax(out$left, dim = 2)[, numerals$code_left] +
    nnf_log_softmax(out$right, dim = 2)[, numerals$code_right]
}

# ---- evaluation helper -------------------------------------------------------
evaluate <- function(dl, keep = FALSE) {
  net$eval()
  n <- length(dl$dataset)
  pred <- integer(n); last <- 0
  loss_sum <- 0; left_ok <- 0; right_ok <- 0; num_ok <- 0
  with_no_grad({
    coro::loop(for (b in dl) {
      out <- net(b$x$to(device = device))
      loss_sum <- loss_sum + pair_loss(out, b, "sum")$item()
      p <- as.integer(numeral_scores(out)$argmax(dim = 2)$cpu())
      # characters: from each output for "two", from the numeral for "sixty"
      if (outputs == "two") {
        pl <- as.integer(out$left$argmax(dim = 2)$cpu())
        pr <- as.integer(out$right$argmax(dim = 2)$cpu())
      } else {
        pl <- numerals$code_left[p]
        pr <- numerals$code_right[p]
      }
      left_ok  <- left_ok  + sum(pl == as.integer(b$yl))
      right_ok <- right_ok + sum(pr == as.integer(b$yr))
      num_ok   <- num_ok   + sum(p == as.integer(b$yn))
      pred[last + seq_along(p)] <- p
      last <- last + length(p)
    })
  })
  res <- c(loss = loss_sum / n, left = left_ok / n, right = right_ok / n,
           numeral = num_ok / n)
  if (keep) attr(res, "pred") <- pred
  res
}

# ---- training loop -----------------------------------------------------------
# keep the weights from the epoch with the lowest loss on the select_on set
valid_loss <- numeric(epochs)
for (ep in seq_len(epochs)) {
  t0 <- Sys.time()
  net$train()
  coro::loop(for (b in train_dl) {
    opt$zero_grad()
    loss <- pair_loss(net(b$x$to(device = device)), b)
    loss$backward()
    opt$step()
  })
  v <- evaluate(valid_dl[[select_on]])
  valid_loss[ep] <- v["loss"]
  if (which.min(valid_loss[seq_len(ep)]) == ep)
    best_state <- lapply(net$state_dict(), function(p) p$detach()$clone())
  cat(sprintf("epoch %2d  %3.0fs  valid loss %.4f  left %.4f  right %.4f  numeral %.4f\n",
              ep, as.numeric(Sys.time() - t0, units = "secs"),
              v["loss"], v["left"], v["right"], v["numeral"]))
}
net$load_state_dict(best_state)
cat(sprintf("Using weights from epoch %d\n", which.min(valid_loss)))

# ---- validation: centred, unaligned and moved sideways ------------------------
# 16 numerals have a partner with the same characters in the other order,
# 十二 and 二十 for example; count how often they are read backwards
partner <- match(paste(numerals$code_right, numerals$code_left),
                 paste(numerals$code_left, numerals$code_right))
for (nm in names(valid_dl)) {
  v <- evaluate(valid_dl[[nm]], keep = TRUE)
  cat(sprintf("%-13s left %.4f  right %.4f  numeral %.4f\n",
              nm, v["left"], v["right"], v["numeral"]))
  truth <- read_tab(eval_dirs[nm])$code       # valid_dl is not shuffled
  pred <- attr(v, "pred")
  sw <- !is.na(partner[truth])
  cat(sprintf("%-13s order pairs: %d of %d right, %d read backwards\n", "",
              sum(pred[sw] == truth[sw]), sum(sw),
              sum(pred[sw] == partner[truth[sw]])))
}

# most frequent numeral confusions on validation (align = "none")
v <- evaluate(valid_dl$valid_none, keep = TRUE)
truth <- read_tab(eval_dirs["valid_none"])$code   # valid_dl is not shuffled
wrong <- attr(v, "pred") != truth
conf <- table(truth = numerals$character[truth[wrong]],
              pred  = numerals$character[attr(v, "pred")[wrong]])
conf <- as.data.frame(conf, stringsAsFactors = FALSE)
conf <- conf[conf$Freq > 0, ]
print(head(conf[order(-conf$Freq), ], 10), row.names = FALSE)

# ---- test set: run once, after all design decisions are made -----------------
if (run_test) {
  for (al in aligns) {
    d <- tempfile(paste0("test_", al, "_"))
    set.seed(3)
    write_pairs(sample_pairs("test", n_per_pair = 7), img_dir, d, align = al)
    t <- evaluate(dataloader(pair_ds(d), batch_size = 256))
    cat(sprintf("test_%-8s left %.4f  right %.4f  numeral %.4f\n",
                al, t["left"], t["right"], t["numeral"]))
  }
}

# ---- save weights ------------------------------------------------------------
# on the CPU, so the file loads on machines without a GPU:
#   net <- torch_load(weights); net$eval()
# inputs need the same preprocessing, 1 - x then (x - mu) / sdv; mu and sdv
# are saved next to the weights
net$to(device = "cpu")
torch_save(net, weights)
saveRDS(list(mu = mu, sdv = sdv), sub("\\.pt$", "_prep.rds", weights))
cat("Saved", weights, "\n")
