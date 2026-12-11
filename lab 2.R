# 1 Assignment 1 
# 1.1 Question 1
# 1.1.1. Load data
data <- read.csv("C:\\Users\\rce01\\OneDrive - Mälardalens universitet\\Desktop\\lab 2\\tecator.csv")

# 1.1.2. Split data (50% training, 50% testing)
n <- dim(data)[1]

set.seed(12345)
id <- sample(1:n, floor(n * 0.5))

train <- data[id, ]
test <- data[-id, ]

# 1.1.3. Select the 100 channels as features
channels <- paste0("Channel", 1:100)

# 1.1.4. Fit linear regression
formula <- reformulate(channels, response = "Fat")

model_lm <- lm(formula, data = train)

# 1.1.5. Make predictions
pred_train <- predict(model_lm, newdata = train)
pred_test <- predict(model_lm, newdata = test)

# 1.1.6. Calculate Mean Squared Error
train_mse <- mean((train$Fat - pred_train)^2)
test_mse <- mean((test$Fat - pred_test)^2)

# 1.1.7. Display results
cat("Training MSE:", train_mse, "\n")
cat("Test MSE:", test_mse, "\n")

# 1.1.8. Check model summary
summary(model_lm)

# 1.2 Question 3

# 1.2.1. Load package
library(glmnet)

# 1.2.2. Prepare training data
channels <- paste0("Channel", 1:100)

x_train <- as.matrix(train[, channels])
y_train <- train$Fat

# 1.2.3. Fit LASSO regression
# alpha = 1 means LASSO
lasso_model <- glmnet(
  x = x_train,
  y = y_train,
  alpha = 1
)

# 1.2.4. Plot coefficient paths
matplot(
  log(lasso_model$lambda),
  t(as.matrix(lasso_model$beta)),
  type = "l",
  lty = 1,
  xlab = "log(lambda)",
  ylab = "Regression coefficients",
  main = "LASSO Coefficient Paths"
)
# Save and close the file
dev.off()

# 1.2.5. Count selected features for each lambda
result <- data.frame(
  lambda = lasso_model$lambda,
  log_lambda = log(lasso_model$lambda),
  n_features = lasso_model$df
)

# 1.2.6. Find lambda values selecting exactly 3 features
three_features <- subset(result, n_features == 3)

print(three_features)

# 1.2.7. Choose one lambda with exactly 3 features
if (nrow(three_features) > 0) {

  lambda_3 <- three_features$lambda[1]

  cat("Chosen lambda:", lambda_3, "\n")
  cat("log(lambda):", log(lambda_3), "\n")

  # 1.2.8. Show selected features and coefficients
  coef_3 <- coef(lasso_model, s = lambda_3)

  selected <- which(as.vector(coef_3)[-1] != 0)

  selected_features <- data.frame(
    Feature = rownames(coef_3)[-1][selected],
    Coefficient = as.vector(coef_3)[-1][selected]
  )

  print(selected_features)

} else {

  cat("No fitted lambda has exactly 3 features.\n")
}

# 1.3 Question 4 - Ridge Regression

# 1.3.1. Load package
library(glmnet)

# 1.3.2. Prepare training data
channels <- paste0("Channel", 1:100)

x_train <- as.matrix(train[, channels])
y_train <- train$Fat

# 1.3.3. Fit Ridge regression
# alpha = 0 means Ridge
ridge_model <- glmnet(
  x = x_train,
  y = y_train,
  alpha = 0
)

# 1.3.4. Plot Ridge coefficient paths
matplot(
  log(ridge_model$lambda),
  t(as.matrix(ridge_model$beta)),
  type = "l",
  lty = 1,
  xlab = "log(lambda)",
  ylab = "Regression coefficients",
  main = "Ridge Coefficient Paths"
)

# 1.3.5. Examine Ridge coefficients
ridge_coef <- coef(ridge_model, s = 1)

# Count nonzero coefficients
n_ridge <- sum(as.vector(ridge_coef)[-1] != 0)

cat("Number of nonzero Ridge coefficients:",
    n_ridge, "\n")


# 1.4 Question 5 - LASSO Cross-validation
# 1.4.1. Load package
library(glmnet)

# 1.4.2. Prepare training and test data
channels <- paste0("Channel", 1:100)

x_train <- as.matrix(train[, channels])
y_train <- train$Fat

x_test <- as.matrix(test[, channels])
y_test <- test$Fat

# 1.4.3. Perform 10-fold cross-validation
# alpha = 1 means LASSO
set.seed(12345)

cv_lasso <- cv.glmnet(
  x = x_train,
  y = y_train,
  alpha = 1
)

# 1.4.4. Find optimal lambda
lambda_opt <- cv_lasso$lambda.min

cat("Optimal lambda:", lambda_opt, "\n")
cat("log(lambda):", log(lambda_opt), "\n")

# 1.4.5. Count selected features
coef_opt <- coef(cv_lasso, s = "lambda.min")

selected_opt <- which(
  as.vector(coef_opt)[-1] != 0
)

cat("Number of selected features:",
    length(selected_opt), "\n")

cat("Selected channels:\n")
print(rownames(coef_opt)[-1][selected_opt])

# 1.4.6. Plot CV score against log(lambda)
plot(
  log(cv_lasso$lambda),
  cv_lasso$cvm,
  type = "b",
  pch = 16,
  col = "blue",
  xlab = "log(lambda)",
  ylab = "Cross-validation MSE",
  main = "LASSO Cross-validation"
)

# Add CV error bars (+/- 1 standard error)
arrows(
  x0 = log(cv_lasso$lambda),
  y0 = cv_lasso$cvlo,
  x1 = log(cv_lasso$lambda),
  y1 = cv_lasso$cvup,
  angle = 90,
  code = 3,
  length = 0.025,
  col = "grey65"
)

# Mark optimal lambda
abline(
  v = log(lambda_opt),
  col = "red",
  lty = 2,
  lwd = 2
)

# Mark log(lambda) = -4
abline(
  v = -4,
  col = "darkgreen",
  lty = 3,
  lwd = 2
)

legend(
  "topright",
  legend = c("Optimal lambda", "log(lambda) = -4"),
  col = c("red", "darkgreen"),
  lty = c(2, 3),
  bty = "n"
)

# 1.4.7. Compare CV scores
# lambda corresponding to log(lambda) = -4
lambda_4 <- exp(-4)

# Find nearest lambda in the CV grid
idx_4 <- which.min(
  abs(log(cv_lasso$lambda) - (-4))
)

cat("CV MSE at optimal lambda:",
    min(cv_lasso$cvm), "\n")

cat("CV MSE near log(lambda) = -4:",
    cv_lasso$cvm[idx_4], "\n")

cat("Standard error at optimal lambda:",
    cv_lasso$cvsd[which.min(cv_lasso$cvm)], "\n")

cat("Standard error near log(lambda) = -4:",
    cv_lasso$cvsd[idx_4], "\n")

# 1.4.8. Predict test data
pred_test_lasso <- as.vector(
  predict(
    cv_lasso,
    newx = x_test,
    s = "lambda.min"
  )
)

# 1.4.9. Calculate test MSE
test_mse_lasso <- mean(
  (y_test - pred_test_lasso)^2
)

cat("LASSO Test MSE:", test_mse_lasso, "\n")

# 1.4.10. Scatter plot: actual vs predicted
plot(
  y_test,
  pred_test_lasso,
  pch = 19,
  col = rgb(0.2, 0.4, 0.8, 0.5),
  xlab = "Actual Fat",
  ylab = "Predicted Fat",
  main = "LASSO: Actual vs Predicted Fat"
)

# Add perfect prediction line
abline(
  a = 0,
  b = 1,
  col = "red",
  lty = 2,
  lwd = 2
)

# 1.4.11. Compare with linear regression
cat("Linear Regression Test MSE:",
    test_mse, "\n")

cat("LASSO Test MSE:",
    test_mse_lasso, "\n")

# 2. Assignment 2 
# 2.1 Question 1 Data Preparation and Partitioning
# 2.1.1. Import dataset
data_bank <- read.csv(
  "C:\\Users\\rce01\\OneDrive - Mälardalens universitet\\Desktop\\lab 2\\bank-full.csv",
  sep = ";"
)

# 2.1.2. Remove duration
data_bank$duration <- NULL

# Convert categorical variables to factors
# Convert character variables to factors
categorical <- sapply(data_bank, is.character)

data_bank[categorical] <- lapply(
  data_bank[categorical],
  factor
)

# Set target variable levels
data_bank$y <- factor(
  data_bank$y,
  levels = c("no", "yes")
)
# 2.1.4. Split data (40/30/30)
n <- dim(data_bank)[1]

# 40% training
set.seed(12345)
id <- sample(1:n, floor(n * 0.4))

train_bank <- data_bank[id, ]

# 30% validation
id1 <- setdiff(1:n, id)

set.seed(12345)
id2 <- sample(id1, floor(n * 0.3))

valid_bank <- data_bank[id2, ]

# Remaining 30% testing
id3 <- setdiff(id1, id2)

test_bank <- data_bank[id3, ]

# 2.2 Question 2
# 2.2.1. Load package
library(tree)

# Make sure y is a factor
train_bank$y <- factor(train_bank$y, levels = c("no", "yes"))
valid_bank$y <- factor(valid_bank$y, levels = c("no", "yes"))

# 2.2.2. Model a: Default Decision Tree
tree_default <- tree(
  y ~ .,
  data = train_bank
)

# 2.2.3. Model b: Minimum node size = 7000
tree_7000 <- tree(
  y ~ .,
  data = train_bank,
  control = tree.control(
    nobs = nrow(train_bank),
    minsize = 7000
  )
)

# 2.2.4. Model c: Minimum deviance = 0.0005
tree_dev <- tree(
  y ~ .,
  data = train_bank,
  control = tree.control(
    nobs = nrow(train_bank),
    mindev = 0.0005
  )
)

# 2.2.5. Predict training data
pred_train_default <- predict(tree_default,
                              newdata = train_bank,
                              type = "class")

pred_train_7000 <- predict(tree_7000,
                           newdata = train_bank,
                           type = "class")

pred_train_dev <- predict(tree_dev,
                          newdata = train_bank,
                          type = "class")

# 2.2.6. Predict validation data
pred_valid_default <- predict(tree_default,
                              newdata = valid_bank,
                              type = "class")

pred_valid_7000 <- predict(tree_7000,
                           newdata = valid_bank,
                           type = "class")

pred_valid_dev <- predict(tree_dev,
                          newdata = valid_bank,
                          type = "class")

# 2.2.7. Calculate misclassification rates
train_error_default <- mean(pred_train_default != train_bank$y)
valid_error_default <- mean(pred_valid_default != valid_bank$y)

train_error_7000 <- mean(pred_train_7000 != train_bank$y)
valid_error_7000 <- mean(pred_valid_7000 != valid_bank$y)

train_error_dev <- mean(pred_train_dev != train_bank$y)
valid_error_dev <- mean(pred_valid_dev != valid_bank$y)

# 2.2.8. Count terminal nodes (tree size)
size_default <- sum(tree_default$frame$var == "<leaf>")
size_7000 <- sum(tree_7000$frame$var == "<leaf>")
size_dev <- sum(tree_dev$frame$var == "<leaf>")

# 2.2.9. Compare all models
results <- data.frame(
  Model = c("Default", "Node size 7000", "Deviance 0.0005"),
  Train_Error = c(train_error_default,
                  train_error_7000,
                  train_error_dev),
  Validation_Error = c(valid_error_default,
                       valid_error_7000,
                       valid_error_dev),
  Terminal_Nodes = c(size_default,
                     size_7000,
                     size_dev)
)
print(results)

# 2.2.10. Find best model
best_model <- results$Model[
  which.min(results$Validation_Error)
]

cat("Best model:", best_model, "\n")

# 2.3. Question 3
library(tree)

# 2.3.1. Prune Model 2c
prune_train <- prune.tree(tree_dev)

prune_valid <- prune.tree(
  tree_dev,
  newdata = valid_bank
)

# 2.3.2. Combine training and validation deviances
results_q3 <- data.frame(
  Leaves = prune_train$size,
  Train_Deviance = prune_train$dev,
  Validation_Deviance =
    prune_valid$dev[
      match(prune_train$size, prune_valid$size)
    ]
)

# Keep only trees with up to 50 leaves
results_q3 <- subset(results_q3, Leaves <= 50)

# Sort by number of leaves
results_q3 <- results_q3[
  order(results_q3$Leaves), 
]

# Calculate average deviance per observation
results_q3$Train_Mean_Dev <- 
  results_q3$Train_Deviance / nrow(train_bank)

results_q3$Valid_Mean_Dev <- 
  results_q3$Validation_Deviance / nrow(valid_bank)

print(results_q3)

# 2.3.3. Find optimal number of leaves
best_index <- which.min(results_q3$Validation_Deviance)

optimal_leaves <- results_q3$Leaves[best_index]

cat("Optimal number of leaves:", optimal_leaves, "\n")
cat("Minimum validation deviance:",
    results_q3$Validation_Deviance[best_index], "\n")

# 2.3.4. Plot deviance vs number of leaves
plot(
  results_q3$Leaves,
  results_q3$Train_Mean_Dev,
  type = "b",
  pch = 16,
  col = "blue",
  xlab = "Number of Leaves",
  ylab = "Mean Deviance per Observation",
  main = "Training and Validation Deviance",
  ylim = range(
    results_q3$Train_Mean_Dev,
    results_q3$Valid_Mean_Dev
  )
)

lines(
  results_q3$Leaves,
  results_q3$Valid_Mean_Dev,
  type = "b",
  pch = 17,
  col = "red"
)

abline(
  v = optimal_leaves,
  col = "darkgreen",
  lty = 2,
  lwd = 2
)

legend(
  "topright",
  legend = c("Training", "Validation", "Optimal leaves"),
  col = c("blue", "red", "darkgreen"),
  lty = c(1, 1, 2),
  pch = c(16, 17, NA),
  bty = "n"
)

# 2.3.5. Create the optimal pruned tree
optimal_tree <- prune.tree(
  tree_dev,
  best = optimal_leaves
)

# Verify its size
cat("Leaves in optimal tree:",
    sum(optimal_tree$frame$var == "<leaf>"), "\n")

# 2.3.6. Plot the optimal tree
# Plot optimal decision tree
plot(
  optimal_tree,
  type = "uniform",
  col = "steelblue",
  lwd = 1.5
)

text(
  optimal_tree,
  pretty = 0,
  cex = 0.55,
  col = "darkblue"
)

title(
  main = "Optimal Decision Tree for Bank Marketing",
  cex.main = 1.2
)

# 2.3.7. Interpret the optimal tree
# Show the root split variable
cat("Root split variable:",
    as.character(optimal_tree$frame$var[1]), "\n")

# Show the tree structure and rules
print(optimal_tree)

# 2.4 Question 4: Confusion Matrix, Accuracy and F1 Score
# 2.4.1. Predict test data using the optimal tree
pred_test_tree <- predict(
  optimal_tree,
  newdata = test_bank,
  type = "class"
)

# 2.4.2. Create confusion matrix
conf_matrix <- table(
  Actual = test_bank$y,
  Predicted = pred_test_tree
)
print(conf_matrix)

# 2.4.3. Extract TP, TN, FP and FN
TN <- conf_matrix["no", "no"]
FP <- conf_matrix["no", "yes"]
FN <- conf_matrix["yes", "no"]
TP <- conf_matrix["yes", "yes"]

# 2.4.4. Calculate accuracy
accuracy <- (TP + TN) / (TP + TN + FP + FN)

# 2.4.5. Calculate precision and recall
precision <- TP / (TP + FP)
recall <- TP / (TP + FN)

# 2.4.6. Calculate F1 score
f1_score <- 2 * precision * recall / (precision + recall)

# 2.4.7. Print results
cat("Accuracy:", accuracy, "\n")
cat("Precision:", precision, "\n")
cat("Recall:", recall, "\n")
cat("F1 Score:", f1_score, "\n")

# 2.5 Question 5
# 2.5.1. Get predicted probabilities
prob_test <- predict(
  optimal_tree,
  newdata = test_bank,
  type = "vector"
)

# Probability that customer subscribes (yes)
prob_yes <- prob_test[, "yes"]

# 2.5.2. Classification threshold from loss matrix
threshold <- 1 / 6

# 2.5.3. Predict classes using the new threshold
pred_test_loss <- ifelse(
  prob_yes > threshold,
  "yes",
  "no"
)

pred_test_loss <- factor(
  pred_test_loss,
  levels = c("no", "yes")
)

# 2.5.4. Confusion matrix
actual_test <- factor(
  test_bank$y,
  levels = c("no", "yes")
)

conf_matrix_loss <- table(
  Actual = actual_test,
  Predicted = pred_test_loss
)
print(conf_matrix_loss)

# 2.5.5. Extract classification results
TN_loss <- conf_matrix_loss["no", "no"]
FP_loss <- conf_matrix_loss["no", "yes"]
FN_loss <- conf_matrix_loss["yes", "no"]
TP_loss <- conf_matrix_loss["yes", "yes"]

# 2.5.6. Calculate accuracy and F1 score
accuracy_loss <- (TP_loss + TN_loss) /
  sum(conf_matrix_loss)

f1_loss <- if ((2 * TP_loss + FP_loss + FN_loss) == 0) {
  0
} else {
  2 * TP_loss / (2 * TP_loss + FP_loss + FN_loss)
}

# 2.5.7. Calculate total loss
total_loss <- 5 * FN_loss + 1 * FP_loss

cat("Accuracy with loss matrix:", accuracy_loss, "\n")
cat("F1 score with loss matrix:", f1_loss, "\n")
cat("Total loss:", total_loss, "\n")

# 2.5.8. Compare Question 4 and Question 5
comparison_q5 <- data.frame(
  Model = c("Question 4: Default", "Question 5: Loss Matrix"),
  Accuracy = c(accuracy, accuracy_loss),
  F1_Score = c(f1_score, f1_loss),
  False_Positive = c(FP, FP_loss),
  False_Negative = c(FN, FN_loss),
  Total_Loss = c(5 * FN + FP, total_loss)
)
print(comparison_q5)

# 2.6 Question 6
# 2.6.1. Fit Logistic Regression on training data
logistic_model <- glm(
  y ~ .,
  data = train_bank,
  family = binomial
)

# 2.6.2. Predict probabilities on test data
# Optimal Decision Tree
prob_tree <- predict(
  optimal_tree,
  newdata = test_bank,
  type = "vector"
)[, "yes"]

# Logistic Regression
prob_logistic <- predict(
  logistic_model,
  newdata = test_bank,
  type = "response"
)

# 2.6.3. Define thresholds
thresholds <- seq(0.05, 0.95, by = 0.05)

# 2.6.4. Function to calculate TPR and FPR
calculate_rates <- function(probabilities, actual, thresholds) {

  TPR <- numeric(length(thresholds))
  FPR <- numeric(length(thresholds))

  for (i in seq_along(thresholds)) {

    predicted <- ifelse(
      probabilities > thresholds[i],
      "yes",
      "no"
    )

    TP <- sum(predicted == "yes" & actual == "yes")
    FN <- sum(predicted == "no"  & actual == "yes")
    FP <- sum(predicted == "yes" & actual == "no")
    TN <- sum(predicted == "no"  & actual == "no")

    TPR[i] <- TP / (TP + FN)
    FPR[i] <- FP / (FP + TN)
  }

  data.frame(
    Threshold = thresholds,
    TPR = TPR,
    FPR = FPR
  )
}

# 2.6.5. Calculate rates for both models
roc_tree <- calculate_rates(
  prob_tree,
  test_bank$y,
  thresholds
)

roc_logistic <- calculate_rates(
  prob_logistic,
  test_bank$y,
  thresholds
)

# Print results
cat("Decision Tree ROC values:\n")
print(roc_tree)

cat("Logistic Regression ROC values:\n")
print(roc_logistic)

# 2.6.6. Plot ROC curves
plot(
  roc_tree$FPR,
  roc_tree$TPR,
  type = "b",
  pch = 16,
  col = "blue",
  lwd = 2,
  xlim = c(0, 1),
  ylim = c(0, 1),
  xlab = "False Positive Rate (FPR)",
  ylab = "True Positive Rate (TPR)",
  main = "ROC Curves: Decision Tree vs Logistic Regression"
)

lines(
  roc_logistic$FPR,
  roc_logistic$TPR,
  type = "b",
  pch = 17,
  col = "red",
  lwd = 2
)

legend(
  "bottomright",
  legend = c(
    "Optimal Decision Tree",
    "Logistic Regression"
  ),
  col = c("blue", "red"),
  lty = c(1, 1),
  pch = c(16, 17),
  lwd = c(2, 2),
  bty = "n"
)


# 3. Assignment 3 
# 3.1 Question 1
# 3.1.1. Import dataset
data_communities <- read.csv(
  "C:\\Users\\rce01\\OneDrive - Mälardalens universitet\\Desktop\\lab 2\\communities.csv",
  na.strings = c("?", "")
)

# 3.1.2. Remove the target variable from PCA
x <- data_communities[
  , names(data_communities) != "ViolentCrimesPerPop"
]

# Check the predictors
str(x)

# 3.1.3. Check for missing values
cat("Missing values:", sum(is.na(x)), "\n")

# Keep numeric predictors
x <- x[, sapply(x, is.numeric), drop = FALSE]

# If missing values exist, replace them with column medians
for (j in seq_len(ncol(x))) {
  if (all(is.na(x[, j]))) {
    next
  }

  x[is.na(x[, j]), j] <- median(x[, j], na.rm = TRUE)
}

# Remove columns with no usable values or zero variation
keep <- sapply(x, function(z) {
  all(!is.na(z)) && sd(z) > 0
})

x <- x[, keep, drop = FALSE]

# 3.1.4. Standardize predictor variables
x_scaled <- scale(x)

# 3.1.5. Calculate covariance matrix
cov_matrix <- cov(x_scaled)

# 3.1.6. PCA using eigen()
pca_result <- eigen(cov_matrix)

# Get eigenvalues
eigenvalues <- pca_result$values

# 3.1.7. Calculate explained variance
explained_variance <- eigenvalues / sum(eigenvalues)

# Cumulative explained variance
cumulative_variance <- cumsum(explained_variance)

# 3.1.8. Find number of components for 95% variance
n_components_95 <- which(cumulative_variance >= 0.95)[1]

# 3.1.9. Print results
cat("Components needed for 95% variance:",
    n_components_95, "\n")

cat("Variance explained by PC1:",
    explained_variance[1] * 100, "%\n")

cat("Variance explained by PC2:",
    explained_variance[2] * 100, "%\n")

cat("Cumulative variance at selected components:",
    cumulative_variance[n_components_95] * 100,
    "%\n")

# 3.2 Question 2
# 3.2.1. Perform PCA using princomp()
pca_model <- princomp(
  x,
  cor = TRUE,
  scores = TRUE
)

# Check PCA results
summary(pca_model)

# 3.2.2. Extract PC1 loadings
pc1_loadings <- unclass(pca_model$loadings)[, 1]

# 3.2.3. Trace plot of PC1 loadings
plot(
  seq_along(pc1_loadings),
  pc1_loadings,
  type = "h",
  lwd = 2,
  col = "steelblue",
  xlab = "Feature Index",
  ylab = "PC1 Loading",
  main = "Trace Plot of First Principal Component"
)

abline(h = 0, col = "red", lty = 2)

# 3.2.4. Identify the top 5 features
top5_index <- order(
  abs(pc1_loadings),
  decreasing = TRUE
)[1:5]

top5_features <- data.frame(
  Feature = names(pc1_loadings)[top5_index],
  Loading = pc1_loadings[top5_index],
  Absolute_Loading = abs(pc1_loadings[top5_index])
)
print(top5_features)

# 3.2.5. Count features with relatively large loadings
loading_cutoff <- 0.10

n_notable <- sum(abs(pc1_loadings) >= loading_cutoff)

cat("Number of features with |loading| >= 0.10:",
    n_notable, "\n")

# 3.2.6. Extract PC scores
pc_scores <- as.data.frame(pca_model$scores[, 1:2])

names(pc_scores) <- c("PC1", "PC2")

# Add violent crime level as the color variable
pc_scores$ViolentCrimesPerPop <-
  data_communities$ViolentCrimesPerPop

# 3.2.7. Install ggplot2 once if needed
library(ggplot2)

# 3.2.8. PC1 vs PC2 scatter plot
sca_plot <- ggplot(
  pc_scores,
  aes(
    x = PC1,
    y = PC2,
    color = ViolentCrimesPerPop
  )
) +
  geom_point(
    size = 2,
    alpha = 0.75
  ) +
  scale_color_gradient(
    low = "blue",
    high = "red"
  ) +
  labs(
    title = "PCA Scores Colored by Violent Crime Level",
    x = "PC1",
    y = "PC2",
    color = "Violent Crime"
  ) +
  theme_minimal()
  print(sca_plot)

# 3.3 Question 3
# 3.3.1. Use original data
data_lr <- data_communities

# 3.3.2. Split data into 50% training and 50% test
n <- nrow(data_lr)

set.seed(12345)
id <- sample(1:n, floor(n * 0.5))

train_lr <- data_lr[id, ]
test_lr <- data_lr[-id, ]

# 3.3.3. Define response and features
target <- "ViolentCrimesPerPop"
features <- setdiff(names(data_lr), target)

# 3.3.4. Calculate training means and standard deviations
x_mean <- sapply(train_lr[, features, drop = FALSE], mean)
x_sd <- sapply(train_lr[, features, drop = FALSE], sd)

# Remove predictors with zero standard deviation
features <- features[is.finite(x_sd) & x_sd > 0]

x_mean <- x_mean[features]
x_sd <- x_sd[features]

# 3.3.5. Scale training features
x_train_scaled <- scale(
  train_lr[, features, drop = FALSE],
  center = x_mean,
  scale = x_sd
)

# 3.3.6. Scale test features using training statistics
x_test_scaled <- scale(
  test_lr[, features, drop = FALSE],
  center = x_mean,
  scale = x_sd
)

# 3.3.7. Scale response using training statistics
y_mean <- mean(train_lr[[target]])
y_sd <- sd(train_lr[[target]])

y_train_scaled <- (train_lr[[target]] - y_mean) / y_sd
y_test_scaled <- (test_lr[[target]] - y_mean) / y_sd

# 3.3.8. Create scaled datasets
train_scaled <- as.data.frame(x_train_scaled)
train_scaled$ViolentCrimesPerPop <- y_train_scaled

test_scaled <- as.data.frame(x_test_scaled)
test_scaled$ViolentCrimesPerPop <- y_test_scaled

# 3.3.9. Fit linear regression
model_lr <- lm(
  ViolentCrimesPerPop ~ .,
  data = train_scaled
)

# 3.3.10. Predict training and test data
pred_train_lr <- predict(
  model_lr,
  newdata = train_scaled
)

pred_test_lr <- predict(
  model_lr,
  newdata = test_scaled
)

# 3.3.11. Calculate MSE on scaled data
train_mse_lr <- mean(
  (y_train_scaled - pred_train_lr)^2
)

test_mse_lr <- mean(
  (y_test_scaled - pred_test_lr)^2
)

# 3.3.12. Print results
cat("Training MSE:", train_mse_lr, "\n")
cat("Test MSE:", test_mse_lr, "\n")

# 3.4 Question 4
# 3.4.1. Prepare matrices and vectors
X_train <- as.matrix(x_train_scaled)
X_test <- as.matrix(x_test_scaled)

y_train <- as.vector(y_train_scaled)
y_test <- as.vector(y_test_scaled)

# 3.4.2. Define cost function without intercept
cost_function <- function(theta) {

  predictions <- as.vector(X_train %*% theta)

  mse <- mean((y_train - predictions)^2)

  return(mse)
}

# 3.4.3. Set initial parameters to zero
theta0 <- rep(0, ncol(X_train))

# 3.4.4. Set number of iterations
max_iter <- 40

train_errors <- numeric(max_iter)
test_errors <- numeric(max_iter)

# 3.4.5. Run BFGS with different iteration limits
for (i in 1:max_iter) {

  result <- optim(
    par = theta0,
    fn = cost_function,
    method = "BFGS",
    control = list(
      maxit = i,
      reltol = 1e-12
    )
  )

  theta <- result$par

  # Predict training and test data
  pred_train <- as.vector(X_train %*% theta)
  pred_test <- as.vector(X_test %*% theta)

  # Store errors directly
  train_errors[i] <- mean((y_train - pred_train)^2)
  test_errors[i] <- mean((y_test - pred_test)^2)
}

# 3.4.6. Find optimal iteration by early stopping
optimal_iteration <- which.min(test_errors)

cat("Optimal iteration:", optimal_iteration, "\n")

cat("Training MSE at optimal iteration:",
    train_errors[optimal_iteration], "\n")

cat("Test MSE at optimal iteration:",
    test_errors[optimal_iteration], "\n")

# 3.4.7. Plot training and test errors
plot(
  1:max_iter,
  train_errors,
  type = "l",
  col = "blue",
  lwd = 2,
  xlab = "Iteration Number",
  ylab = "Mean Squared Error",
  main = "BFGS: Training and Test Errors",
  ylim = range(c(train_errors, test_errors))
)

lines(
  1:max_iter,
  test_errors,
  col = "red",
  lwd = 2
)

abline(
  v = optimal_iteration,
  col = "darkgreen",
  lty = 2,
  lwd = 2
)

legend(
  "topright",
  legend = c("Training MSE", "Test MSE", "Optimal Iteration"),
  col = c("blue", "red", "darkgreen"),
  lty = c(1, 1, 2),
  lwd = 2,
  bty = "n"
)

# 3.4.8. Compare with Question 3
comparison_q4 <- data.frame(
  Model = c("Question 3: lm()", "Question 4: BFGS"),
  Train_MSE = c(
    train_mse_lr,
    train_errors[optimal_iteration]
  ),
  Test_MSE = c(
    test_mse_lr,
    test_errors[optimal_iteration]
  )
)

print(comparison_q4)